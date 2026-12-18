"""GUI safe-restore verification for M4.2 (Gate 1).

Run via ./tests/run_restore_gui_tests.sh — this script MUST run in a real
GUI Blender (the runner launches one with an isolated user configuration).

The previous implementation called ``bpy.ops.wm.open_mainfile`` synchronously
inside the backend's timer pump; in a live GUI process that silently killed
Blender (the session — and the Python frame running the timer — is discarded
from inside the event loop). The M4.2 architecture replaces it with an
in-process append restore (``bpy.data.libraries.load``) plus a durable
transaction record, so the backend session survives the transition and the
terminal outcome is published in-band.

This test proves, inside a real GUI process:
  1. hello/capabilities negotiate, including the backend generation id;
  2. an approved checkpoint restore completes over the protocol
     (awaiting_approval -> auth.decide approve -> completed);
  3. the scene rolled back exactly (mutant object gone, moved object back);
  4. the durable transaction record reached 'verified' with an emergency
     pre-restore checkpoint, and project history gained the restore op;
  5. the main thread stayed responsive across the transition (UI heartbeat);
  6. no duplicate timers/listeners: one server thread, pump registered,
     queue drained, generation stable;
  7. a rejected restore leaves the scene untouched;
  8. restore_status reports the durable states;
  9. backend shutdown is clean and the process exits without hanging.
"""

import json
import os
import sys
import threading
import time
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

import blender_artisan  # noqa: E402

RESULTS = []
PROBE_DIR = os.environ.get("ARTISAN_RESTORE_GUI_PROBE",
                           "/tmp/artisan_restore_gui_probe")


def check(name, ok, error=""):
    RESULTS.append({"name": name, "ok": bool(ok), "error": str(error)})
    print(f"{'PASS' if ok else 'FAIL'}  {name}"
          + (f"\n{error}" if not ok else ""), flush=True)


def object_state():
    return {o.name: [round(float(c), 4) for c in o.location]
            for o in bpy.data.objects}


# ---------------------------------------------------------------------------
# main-thread dispatch: scene mutation requires a bpy context, which only
# exists on the main thread. The client thread submits jobs and polls.
# ---------------------------------------------------------------------------

_MAIN_QUEUE = []


def _run_job():
    """Main-thread timer: run one queued scene job. Must return a numeric
    delay on EVERY tick — returning None unregisters the timer (Blender
    5.3.1), which is what made dispatch time out."""
    if _MAIN_QUEUE:
        job = _MAIN_QUEUE.pop(0)
        try:
            job["result"] = {"ok": True, "value": job["fn"]()}
        except Exception as exc:  # noqa: BLE001
            job["result"] = {"ok": False,
                             "error": f"{type(exc).__name__}: {exc}"}
        job["done"].set()
    return 0.02


def dispatch_on_main(fn, timeout=10):
    """Run fn on the main thread; block the caller until it finishes."""
    job = {"fn": fn, "done": threading.Event(), "result": None}
    _MAIN_QUEUE.append(job)
    if not job["done"].wait(timeout):
        return {"ok": False, "error": "main-thread dispatch timed out"}
    return job["result"]


def build_and_checkpoint():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))
    bpy.context.active_object.name = "ChestBody"
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 1.5))
    bpy.context.active_object.name = "Lid"
    from blender_artisan.backend import transport as backend_transport
    svc = backend_transport.get_transport().service
    cp = svc.ctx.checkpoints.save("gui_base")
    return {"checkpoint_id": cp["id"]}


def mutate_scene():
    bpy.ops.mesh.primitive_cube_add(size=3, location=(9, 9, 9))
    bpy.context.active_object.name = "Mutant"
    bpy.data.objects["ChestBody"].location = (5, 0, 0)
    return object_state()


def mutate_again():
    bpy.ops.mesh.primitive_cube_add(size=2, location=(7, 7, 7))
    bpy.context.active_object.name = "Mutant2"
    return object_state()


def main():
    try:
        bpy.ops.preferences.addon_enable(module="blender_artisan")
    except Exception:  # noqa: BLE001
        blender_artisan.register()

    hb = {"count": 0}

    def heartbeat():
        hb["count"] += 1
        return 0.05

    bpy.app.timers.register(heartbeat, first_interval=0.05)
    bpy.app.timers.register(_run_job, first_interval=0.02)

    from blender_artisan.backend import transport
    from blender_artisan.core.restore import RestoreStore

    tp = transport.start(port=0)
    port = tp["port"]
    token = open(tp["token_path"], encoding="utf-8").read().strip()
    tr = transport.get_transport()
    project_dir = tr.service.ctx.project_dir
    store = RestoreStore(project_dir)

    def client_thread():
        try:
            from blender_artisan.backend.client import ArtisanBackendClient
            c = ArtisanBackendClient(f"http://127.0.0.1:{port}", token)

            # 1. negotiation + generation
            hello = c.hello()
            check("hello_negotiates_with_generation",
                  hello["protocol"] == "artisan-agent-protocol"
                  and hello.get("generation") == tr.generation,
                  hello)

            # build the base scene and checkpoint it (scene mutation happens
            # on the MAIN thread via the dispatch timer — the client thread
            # has no bpy context)
            dispatched = dispatch_on_main(build_and_checkpoint, timeout=10)
            assert dispatched["ok"], dispatched
            ck_id = dispatched["value"]["checkpoint_id"]

            # mutate the scene after the checkpoint
            dispatched = dispatch_on_main(
                mutate_scene, timeout=10)
            assert dispatched["ok"], dispatched

            # 2. approved restore over the protocol
            handle = transport.invoke_now({
                "id": "gui_restore_1", "client": "gui-test",
                "params": {"tool": "checkpoint",
                           "arguments": {"action": "restore",
                                         "checkpoint_id": ck_id}}})
            assert handle["state"] == "awaiting_approval", handle
            c.decide(handle["approval_id"], "approve", reason="gui-test")
            final = c.wait_for(handle["request_id"], timeout=30)
            assert final["state"] == "completed", final
            data = final["result"]["data"]
            check("approved_restore_completes_in_gui",
                  data["state"] == "verified"
                  and data.get("transaction_id"), data)

            # 3. exact rollback, verified from scene state
            state = object_state()
            check("scene_rolled_back_exactly",
                  "Mutant" not in state
                  and state.get("ChestBody") == [0.0, 0.0, 0.0]
                  and state.get("Lid") == [0.0, 0.0, 1.5], state)

            # 4. durable transaction + emergency checkpoint + history
            txn = store.load(data["transaction_id"])
            hist_ops = [h.operation for h in tr.service.ctx.project.history]
            check("durable_transaction_verified",
                  txn is not None and txn.state == "verified"
                  and txn.emergency_checkpoint_id
                  and "checkpoint.restore" in hist_ops,
                  {"txn": txn.state if txn else None,
                   "history": hist_ops[-4:]})

            # 5. main thread responsive across the transition
            hb_after = hb["count"]
            time.sleep(0.3)
            check("main_thread_responsive_after_restore",
                  hb["count"] > hb_after,
                  f"heartbeat {hb_after} -> {hb['count']}")

            # 6. no duplicate timers/listeners
            alive = [t for t in threading.enumerate()
                     if t.name == "artisan-backend" and t.is_alive()]
            status = c.status()
            check("no_duplicate_timers_or_listeners",
                  len(alive) == 1 and tr._timer_registered
                  and tr._queue.empty()
                  and status.get("generation") == tr.generation
                  and status.get("running") is True,
                  {"threads": len(alive),
                   "timer": tr._timer_registered,
                   "queue": tr._queue.qsize(),
                   "gen": status.get("generation")})

            # 7. rejection leaves the scene untouched
            dispatched = dispatch_on_main(mutate_again, timeout=10)
            assert dispatched["ok"], dispatched
            before_reject = dispatched["value"]
            handle2 = transport.invoke_now({
                "id": "gui_restore_2", "client": "gui-test",
                "params": {"tool": "checkpoint",
                           "arguments": {"action": "restore",
                                         "checkpoint_id": ck_id}}})
            assert handle2["state"] == "awaiting_approval", handle2
            c.decide(handle2["approval_id"], "reject", reason="gui-test")
            final2 = c.wait_for(handle2["request_id"], timeout=15)
            after_reject = dispatch_on_main(object_state, timeout=10)
            check("rejected_restore_does_not_mutate",
                  final2["state"] == "rejected"
                  and after_reject.get("ok")
                  and after_reject["value"] == before_reject,
                  {"state": final2["state"], "before": before_reject,
                   "after": after_reject})

            # 8. restore_status durable query
            st = c.call_tool("checkpoint", {"action": "restore_status"})
            states = st["result"]["data"].get("states", {})
            txns = st["result"]["data"].get("transactions", [])
            verified = [t for t in txns if t["state"] == "verified"]
            check("restore_status_reports_transactions",
                  st["state"] == "completed"
                  and "verified" in states.get("terminal", [])
                  and len(verified) >= 1,
                  {"count": len(txns)})

            # 9. clean shutdown
            c.shutdown()
            check("clean_shutdown", True)
        except Exception:
            check("client_thread", False, traceback.format_exc())

    t = threading.Thread(target=client_thread, daemon=True)
    deadline = time.monotonic() + 60
    started = {"v": False}

    def kickoff():
        """Start the client thread from the MAIN thread after the first
        collector tick, so the GUI event loop is fully up."""
        if not started["v"]:
            started["v"] = True
            t.start()
        return None

    bpy.app.timers.register(kickoff, first_interval=0.1)

    def collector():
        """Main-thread collector: finishes once the client thread is done."""
        if t.is_alive() and time.monotonic() < deadline:
            return 0.1
        if t.is_alive():
            check("client_thread", False, "client thread hung")
        check("heartbeat_ran_during_test", hb["count"] > 10,
              f"heartbeat fired {hb['count']} times")
        try:
            transport.shutdown()
        except Exception:
            pass
        os.makedirs(PROBE_DIR, exist_ok=True)
        with open(os.path.join(PROBE_DIR, "result.json"), "w") as fh:
            json.dump({"checks": RESULTS,
                       "all_ok": all(c["ok"] for c in RESULTS)}, fh, indent=1)
        if state["registered"]:
            state["registered"] = False
            bpy.app.timers.unregister(collector)
        return None

    state = {"registered": True}
    bpy.app.timers.register(collector, first_interval=0.2)


if __name__ == "__main__":
    try:
        main()
    finally:
        try:
            bpy.app.timers.unregister(heartbeat)  # noqa: F821
        except Exception:
            pass