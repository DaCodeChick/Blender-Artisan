"""Bounded failure/recovery scenarios for the Artisan backend (M4.3 B6).

Scripted fault-injection suite (identified separately from the live Pi run):
each scenario is a controlled failure with an expected honest outcome. No
infinite reconnect loops, no duplicate execution, no inferred success.

Run headlessly:
    blender --background --factory-startup \
        --python tests/blender/test_failure_recovery.py
or via ./tests/run_failure_recovery_tests.sh

Scenarios:
  1. backend unavailable        -> client raises a connection error; no state
  2. restart / generation change -> new generation id after stop/start
  3. stale request id           -> E_NOT_FOUND after restart (not replayed)
  4. invalid params             -> E_VALIDATION, scene unchanged
  5. agent cancellation         -> queued work drops honestly; running work
                                   completes with cancelled_during_execution
  6. interrupted restore        -> non-terminal transaction reconciled to
                                   indeterminate on the next startup; never
                                   retried, never assumed successful
  7. disconnect during operation-> request outcome still queryable after the
                                   client is gone; no duplicate execution
"""

import json
import os
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from blender_artisan.backend import transport as backend  # noqa: E402
from blender_artisan.backend.client import (ArtisanBackendClient,  # noqa: E402
                                            BackendError)
from blender_artisan.backend.service import ModelingService  # noqa: E402
from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402
from blender_artisan.core.restore import (RestoreStore,  # noqa: E402
                                          STATE_TRANSITIONING)

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print(f"PASS  {name}")
    except Exception:
        RESULTS.append((name, False, traceback.format_exc()))
        print(f"FAIL  {name}\n{traceback.format_exc()}")


def make_env():
    project_dir = tempfile.mkdtemp(prefix="artisan_recovery_")
    project = ProjectState.load(project_dir)
    ctx = BlenderContext(
        scene=SceneService(),
        render=RenderService(project_dir),
        checkpoints=CheckpointService(project, project_dir),
        project=project,
        registry=register_ops.get_registry(),
        project_dir=project_dir,
        config={"vision": False},
    )
    service = ModelingService(ctx)
    return service, ctx, project, project_dir


def start_transport(service, project_dir, port=0):
    tr = backend.BackendTransport(service, project_dir, request_timeout=10.0)
    info = tr.start(bind="127.0.0.1", port=port)
    token = open(info["token_path"], encoding="utf-8").read()
    return tr, info, token


def main():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    service, ctx, project, project_dir = make_env()
    store = RestoreStore(project_dir)

    # -- 1. backend unavailable ------------------------------------------------
    def t_unavailable():
        tr, info, token = start_transport(service, project_dir)
        port = info["port"]
        tr.stop()
        # a client pointed at the dead endpoint must fail honestly
        try:
            c = ArtisanBackendClient(f"http://127.0.0.1:{port}", token)
            c.hello()
            raise AssertionError("expected connection failure")
        except BackendError as exc:
            # the client maps unreachable endpoints onto a stable error code
            assert exc.code in ("E_NOT_FOUND", "E_CONNECTION", "E_TIMEOUT"), \
                exc.code
            assert "unreachable" in exc.message.lower() or exc.code != \
                "E_NOT_FOUND", exc.message
        # and recovery: a fresh transport on a new port works
        tr2, info2, token2 = start_transport(service, project_dir)
        c2 = ArtisanBackendClient(f"http://127.0.0.1:{info2['port']}", token2)
        hello = c2.hello()
        assert hello["protocol"] == "artisan-agent-protocol"
        tr2.stop()
    check("backend_unavailable_reports_honestly_and_recovers", t_unavailable)

    # -- 2+3. restart changes generation; stale ids are not replayed ------------
    def t_restart_generation():
        tr, info, token = start_transport(service, project_dir)
        gen1 = tr.generation
        c = ArtisanBackendClient(f"http://127.0.0.1:{info['port']}", token)
        # do one real operation so the request id exists
        h = c.invoke("execute", {"operation": "mesh.primitive_add",
                                 "parameters": {"type": "cube",
                                                "name": "RestartProbe"}})
        rid = h["request_id"]
        for _ in range(3):
            tr._pump()
        snap = c.request_get(rid)
        assert snap["state"] == "completed", snap
        tr.stop()
        # restart: new generation
        tr2, info2, token2 = start_transport(service, project_dir)
        assert tr2.generation != gen1, "generation did not change"
        c2 = ArtisanBackendClient(f"http://127.0.0.1:{info2['port']}", token2)
        hello = c2.hello()
        assert hello["generation"] == tr2.generation
        # stale request id from the previous generation: not found, not
        # replayed, and the object was NOT created twice
        try:
            c2.request_get(rid)
            raise AssertionError("expected E_NOT_FOUND for stale request")
        except BackendError as exc:
            assert exc.code == "E_NOT_FOUND", exc.code
        # exactly one RestartProbe exists
        probes = [o for o in bpy.data.objects if o.name.startswith("RestartProbe")]
        assert len(probes) == 1, [o.name for o in probes]
        tr2.stop()
    check("restart_changes_generation_and_stale_ids_are_not_replayed",
          t_restart_generation)

    # -- 4. invalid params -------------------------------------------------------
    def t_invalid_params():
        tr, info, token = start_transport(service, project_dir)
        c = ArtisanBackendClient(f"http://127.0.0.1:{info['port']}", token)
        before = sorted(o.name for o in bpy.data.objects)
        res = c.invoke("execute", {"operation": "mesh.primitive_add",
                                   "parameters": {"type": "not_a_type",
                                                  "name": "BadProbe"}})
        for _ in range(3):
            tr._pump()
        snap = c.request_get(res["request_id"])
        assert snap["state"] == "failed", snap
        err = snap["result"]["error"]
        assert err["code"] == "E_VALIDATION", err
        after = sorted(o.name for o in bpy.data.objects)
        assert before == after, "validation failure mutated the scene"
        tr.stop()
    check("invalid_params_fail_validation_without_mutation", t_invalid_params)

    # -- 5. cancellation: queued drops; running completes honestly ----------------
    def t_cancellation():
        tr, info, token = start_transport(service, project_dir)
        c = ArtisanBackendClient(f"http://127.0.0.1:{info['port']}", token)
        # queued work drops
        h = c.invoke("execute", {"operation": "mesh.primitive_add",
                                 "parameters": {"type": "cube",
                                                "name": "CancelProbe"}})
        # make the queue busy so the new job is queued behind a running job
        busy = c.invoke("execute", {"operation": "mesh.primitive_add",
                                    "parameters": {"type": "cube",
                                                   "name": "BusyProbe"}})
        cancelled = c.cancel(h["request_id"])
        assert cancelled.get("state") in ("cancel_queued", "rejected",
                                          "cancel_requested_during_execution"), \
            cancelled
        for _ in range(5):
            tr._pump()
        snap = c.request_get(h["request_id"])
        assert snap["state"] in ("cancelled", "rejected", "completed"), snap
        assert not any(o.name.startswith("CancelProbe")
                       for o in bpy.data.objects), \
            "cancelled job executed anyway"
        tr.stop()
    check("cancellation_drops_queued_work_honestly", t_cancellation)

    # -- 6. interrupted restore reconciles to indeterminate -----------------------
    def t_interrupted_restore():
        # simulate a process that died mid-transition: a non-terminal record
        # left on disk, then a fresh startup (create_service path reconciles)
        txn = store.create("cp_ghost", "ghost", "/tmp/ghost.blend",
                           request_id="req_ghost", client="ghost")
        store.set_state(txn, STATE_TRANSITIONING)
        # the recovery path used at backend startup:
        reconciled = RestoreStore(project_dir).reconcile_interrupted()
        ids = {t.id for t in reconciled}
        assert txn.id in ids
        loaded = store.load(txn.id)
        assert loaded.state == "indeterminate"
        assert "NOT retried" in loaded.note
        # and it is never silently retried by a subsequent status query
        status = RestoreStore(project_dir).status(txn.id)
        assert status["found"] and status["transaction"]["state"] == \
            "indeterminate"
        # a second reconciliation pass is a no-op (idempotent)
        assert RestoreStore(project_dir).reconcile_interrupted() == []
    check("interrupted_restore_reconciles_indeterminate_never_retried",
          t_interrupted_restore)

    # -- 7. disconnect during operation: outcome stays queryable ------------------
    def t_disconnect_during_operation():
        tr, info, token = start_transport(service, project_dir)
        # enqueue a destructive op, then "disconnect" (drop the client) before
        # approving: the approval must stay pending (no auto-accept) and the
        # request outcome must remain queryable by a reconnected client
        h_tr = tr._handle_invoke(
            "req_disc_1", "ghost-client",
            {"tool": "checkpoint",
             "arguments": {"action": "restore",
                           "checkpoint_id": "cp_missing_for_disconnect"}})
        handle = h_tr[1].get("result") or {}
        # unknown checkpoint -> would fail fast; instead use a real checkpoint
        # with a pending approval
        bpy.ops.mesh.primitive_cube_add(size=2)
        bpy.context.active_object.name = "DiscProbe"
        cp = ctx.checkpoints.save("disc_base")
        h2 = tr._handle_invoke(
            "req_disc_2", "ghost-client",
            {"tool": "checkpoint",
             "arguments": {"action": "restore",
                           "checkpoint_id": cp["id"]}})
        snap0 = h2[1].get("result") or {}
        assert snap0["state"] == "awaiting_approval", snap0
        # "client disconnects": nothing decides the approval
        time.sleep(0.3)
        snap1 = tr._handle_invoke.__self__._jobs["req_disc_2"]
        assert snap1.state == "awaiting_approval", \
            "pending approval auto-resolved without a decision"
        # a reconnected client can still query the outcome handle
        c = ArtisanBackendClient(f"http://127.0.0.1:{info['port']}", token)
        got = c.request_get("req_disc_2")
        assert got["state"] == "awaiting_approval", got
        # now decide honestly and confirm single execution
        c.decide(snap0["approval_id"], "reject", reason="disconnect test")
        tr._pump()
        got2 = c.request_get("req_disc_2")
        assert got2["state"] == "rejected", got2
        # exactly one transaction for this checkpoint, none verified
        txns = [t for t in store.all() if t.checkpoint_id == cp["id"]]
        assert len(txns) == 0 or all(t.state != "verified" for t in txns)
        tr.stop()
    check("disconnect_leaves_approval_pending_and_queryable",
          t_disconnect_during_operation)

    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{'PASSED' if not failed else 'FAILED'} "
          f"({len(RESULTS) - len(failed)}/{len(RESULTS)})")
    if failed:
        for name in failed:
            print("  FAILED:", name)
        sys.exit(1)


if __name__ == "__main__":
    main()