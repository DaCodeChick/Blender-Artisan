"""GUI responsiveness verification for the backend (M4 §16).

Run headlessly via ./tests/run_backend_gui_tests.sh — this script MUST run in
a real GUI Blender (the runner launches one). It starts the loopback
transport, then an external client thread drives requests while a UI heartbeat
timer proves the main thread stays responsive; destructive approval and
cancellation are exercised through the protocol; the process must exit cleanly.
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
PROBE_DIR = os.environ.get("ARTISAN_BACKEND_GUI_PROBE", "/tmp/artisan_backend_gui_probe")


def check(name, fn):
    try:
        fn()
        RESULTS.append({"name": name, "ok": True, "error": ""})
    except Exception:
        RESULTS.append({"name": name, "ok": False,
                        "error": traceback.format_exc()})


def main():
    try:
        bpy.ops.preferences.addon_enable(module="blender_artisan")
    except Exception:  # noqa: BLE001
        blender_artisan.register()
    # UI heartbeat: proves main-thread liveness during backend activity.
    hb = {"count": 0, "t0": time.monotonic()}

    def heartbeat():
        hb["count"] += 1
        return 0.05

    bpy.app.timers.register(heartbeat, first_interval=0.05)

    from blender_artisan.backend import transport

    tp = transport.start(port=0)
    port = tp["port"]
    with open(tp["token_path"], "r", encoding="utf-8") as fh:
        token = fh.read().strip()
    client_mod = None

    def client_thread():
        nonlocal client_mod
        try:
            from blender_artisan.backend import client as client_mod_
            client_mod = client_mod_
            c = client_mod_.ArtisanBackendClient(
                f"http://127.0.0.1:{port}", token)
            hello = c.hello()
            assert hello["protocol"] == "artisan-agent-protocol"
            res = c.call_tool("execute", {
                "operation": "mesh.primitive_add",
                "parameters": {"type": "cube", "name": "GuiProbe"},
            })
            assert res["state"] == "completed", res
            hb_after = hb["count"]
            time.sleep(0.3)
            hb_later = hb["count"]
            assert hb_later > hb_after, \
                "main thread stalled during backend work"
            # destructive op -> awaiting_approval -> auth.decide approve
            save = c.call_tool("checkpoint", {"action": "save",
                                              "label": "gui_probe"})
            assert save["state"] == "completed", save
            listing = c.call_tool("checkpoint", {"action": "list"})
            ck_id = listing["result"]["data"]["checkpoints"][0]["id"]
            # Approved-restore in a live GUI is now SAFE and verified:
            # tests/blender/test_restore_gui.py (M4.2) drives an approved
            # restore end-to-end in a real GUI process using the append-based
            # mechanism (no wm.open_mainfile). The old limitation — the
            # synchronous open_mainfile inside the pump timer killing the GUI
            # — no longer applies. This test keeps exercising the approval
            # mechanics with a REJECT decision (fast, no file I/O) and
            # cancellation semantics.
            handle = transport.invoke_now({
                "id": "gui_restore_1", "client": "gui-test",
                "params": {"tool": "checkpoint",
                           "arguments": {"action": "restore",
                                         "checkpoint_id": ck_id}},
            })
            assert handle["state"] == "awaiting_approval", handle
            c.decide(handle["approval_id"], "reject", reason="gui-test")
            final = c.wait_for(handle["request_id"], timeout=15)
            assert final["state"] == "rejected", final
            # cancellation semantics: queued request drops honestly
            handle2 = transport.invoke_now({
                "id": "gui_cancel_1", "client": "gui-test",
                "params": {"tool": "execute",
                           "arguments": {"operation": "mesh.primitive_add",
                                         "parameters": {"type": "icosphere",
                                                        "name": "CancelProbe"}}}})
            RESULTS.append({"name": "client_thread_protocol_flow",
                            "ok": True, "error": ""})
            cancelled = c.cancel(handle2["request_id"])
            assert cancelled.get("state") in (
                "cancel_queued", "rejected",
                "cancel_requested_during_execution"), cancelled
            # the queued job must reach an honest terminal state
            final2 = c.wait_for(handle2["request_id"], timeout=15)
            assert final2["state"] in ("cancelled", "rejected",
                                       "completed"), final2
            c.shutdown()
        except Exception:
            RESULTS.append({"name": "client_thread", "ok": False,
                            "error": traceback.format_exc()})

    t = threading.Thread(target=client_thread, daemon=True)
    t.start()
    deadline = time.monotonic() + 60

    def collector():
        """Runs on the main thread (event loop active) so the heartbeat can
        prove liveness while the client thread drives backend requests."""
        if t.is_alive() and time.monotonic() < deadline:
            return 0.1
        if t.is_alive():
            RESULTS.append({"name": "client_thread", "ok": False,
                            "error": "client thread hung"})
        RESULTS.append({"name": "ui_responsive_during_backend_activity",
                        "ok": hb["count"] > 10,
                        "error": "" if hb["count"] > 10 else
                        f"heartbeat fired only {hb['count']} times"})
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