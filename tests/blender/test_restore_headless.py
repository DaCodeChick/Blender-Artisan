"""Headless Blender tests for the M4.2 safe-restore architecture.

Run headlessly:
    blender --background --factory-startup \
        --python tests/blender/test_restore_headless.py
or via ./tests/run_restore_tests.sh

Covers the restore transaction lifecycle WITHOUT the GUI (the GUI-specific
behavior — real interactive process survival — lives in
tests/blender/test_restore_gui.py):

  1. approved restore rolls the scene back exactly (object identity + geometry)
  2. transaction record reaches 'verified' with emergency checkpoint + revision
  3. project history gains a checkpoint.restore op (history consistency)
  4. invalid checkpoint id -> E_PRECONDITIONS with known list, no mutation
  5. missing checkpoint file -> E_PRECONDITIONS, no mutation
  6. path traversal / outside managed dir -> refused
  7. rejection at the approval gate does not mutate and writes no transaction
  8. cancellation before execution does not mutate and writes no transaction
  9. duplicate request id replays the cached outcome (single execution)
 10. corrupt checkpoint file -> failed transaction, honest error, no crash
 11. restore_status queries (one + all) reflect durable states
 12. no duplicate timers/listeners after a restore; queue unchanged
"""

import os
import sys
import tempfile
import threading
import time
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from blender_artisan.backend import transport as backend  # noqa: E402
from blender_artisan.backend.client import ArtisanBackendClient  # noqa: E402
from blender_artisan.backend.service import ModelingService  # noqa: E402
from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402
from blender_artisan.core.restore import RestoreStore  # noqa: E402

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print(f"PASS  {name}")
    except Exception:
        RESULTS.append((name, False, traceback.format_exc()))
        print(f"FAIL  {name}\n{traceback.format_exc()}")


def fresh_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def add_object(name, location=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=2, location=location)
    bpy.context.active_object.name = name


def object_state():
    return {o.name: [round(float(c), 4) for c in o.location]
            for o in bpy.data.objects}


def make_env():
    project_dir = tempfile.mkdtemp(prefix="artisan_restore_headless_")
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
    tr = backend.BackendTransport(service, project_dir, request_timeout=10.0)
    info = tr.start(bind="127.0.0.1", port=0)
    token = open(info["token_path"], encoding="utf-8").read()
    client = ArtisanBackendClient(f"http://127.0.0.1:{info['port']}", token)

    def invoke_now(envelope):
        """Local dispatch against THIS transport (the module-level
        invoke_now targets the global transport, which is not started)."""
        status, response = tr._handle_invoke(
            envelope["id"], envelope.get("client", "test"),
            envelope.get("params") or {})
        return response.get("result") or response.get("error") or {}

    def pump(times=3):
        for _ in range(times):
            tr._pump()

    return service, ctx, tr, client, project, project_dir, invoke_now


def build_base_scene(ctx):
    """Scene at the base state; checkpoint it; return the checkpoint id."""
    fresh_scene()
    add_object("ChestBody", (0, 0, 0))
    add_object("Lid", (0, 0, 1.5))
    cp = ctx.checkpoints.save("base")
    return cp["id"]


def mutate_scene():
    add_object("Extra", (9, 9, 9))
    bpy.data.objects["ChestBody"].location = (5, 0, 0)


def main():
    fresh_scene()
    service, ctx, tr, client, project, project_dir, invoke_now = make_env()
    store = RestoreStore(project_dir)

    def pump(times=3):
        for _ in range(times):
            tr._pump()

    # -- 1+2+3: approved restore rolls back exactly, verified transaction -----
    def t_restore_rolls_back():
        cp_id = build_base_scene(ctx)
        mutate_scene()
        assert "Extra" in bpy.data.objects
        result = service.invoke("checkpoint", {
            "action": "restore", "checkpoint_id": cp_id},
            meta={"request_id": "req_restore_1", "client": "test"})
        assert result["ok"], result
        data = result["data"]
        assert data["state"] == "verified"
        assert data["objects_restored"] >= 2, data
        assert "Extra" not in bpy.data.objects, "Extra survived restore"
        state = object_state()
        assert state["ChestBody"] == [0.0, 0.0, 0.0], state
        assert state["Lid"] == [0.0, 0.0, 1.5], state
        # emergency checkpoint really contains the mutated scene
        txn = store.load(data["transaction_id"])
        pre = project.get_checkpoint(txn.emergency_checkpoint_id)
        assert pre is not None and os.path.exists(pre["blend_path"])
        # project history + revision
        ops = [h.operation for h in project.history]
        assert "checkpoint.restore" in ops
        assert any(r["label"].startswith("restored:") for r in project.revisions)
    check("approved_restore_rolls_back_and_records_transaction",
          t_restore_rolls_back)

    # -- 4: invalid checkpoint id ---------------------------------------------
    def t_invalid_id():
        before = object_state()
        result = service.invoke("checkpoint", {
            "action": "restore", "checkpoint_id": "cp_does_not_exist"})
        assert not result["ok"], result
        err = result["error"]
        assert err["code"] == "E_PRECONDITIONS", err
        assert err.get("details", {}).get("known") is not None
        assert object_state() == before, "scene mutated by invalid restore"
        n = len(store.all())
        service.invoke("checkpoint", {
            "action": "restore", "checkpoint_id": "cp_does_not_exist"})
        assert len(store.all()) == n, "transaction written for invalid id"
    check("invalid_checkpoint_id_refused_without_mutation", t_invalid_id)

    # -- 5: missing checkpoint file -------------------------------------------
    def t_missing_file():
        cp_id = build_base_scene(ctx)
        n_before = len(store.all())
        cp = project.get_checkpoint(cp_id)
        os.remove(cp["blend_path"])
        before = object_state()
        result = service.invoke("checkpoint", {
            "action": "restore", "checkpoint_id": cp_id})
        assert not result["ok"], result
        assert result["error"]["code"] == "E_PRECONDITIONS", result
        assert object_state() == before
        # refusal happens before the transition begins: no transaction record
        # (transactions only cover transitions that were actually started)
        assert len(store.all()) == n_before, store.all()
    check("missing_checkpoint_file_refused", t_missing_file)

    # -- 6: path traversal / outside managed dir --------------------------------
    def t_traversal_refused():
        outside = tempfile.mkdtemp(prefix="artisan_outside_")
        evil = os.path.join(outside, "evil.blend")
        bpy.ops.wm.save_as_mainfile(filepath=evil, copy=True)
        project.checkpoints.append({
            "id": "cp_evil", "label": "evil", "blend_path": evil,
            "note": "", "ts": time.time(), "revision": None})
        before = object_state()
        result = service.invoke("checkpoint", {
            "action": "restore", "checkpoint_id": "cp_evil"})
        assert not result["ok"], result
        err = result["error"]
        assert err["code"] == "E_PRECONDITIONS", err
        assert "escapes" in err["message"].lower() or \
               "managed" in err["message"].lower(), err
        assert object_state() == before
        # no transaction: refusal happens before the transition begins
        assert all(t.checkpoint_id != "cp_evil" for t in store.all())
    check("path_outside_managed_dir_refused", t_traversal_refused)

    # -- 7: rejection at the approval gate -------------------------------------
    def t_rejection_no_mutation():
        cp_id = build_base_scene(ctx)
        mutate_scene()
        before = object_state()
        handle = invoke_now({
            "id": "req_reject_1", "client": "test",
            "params": {"tool": "checkpoint",
                       "arguments": {"action": "restore",
                                     "checkpoint_id": cp_id}}})
        assert handle["state"] == "awaiting_approval", handle
        client.decide(handle["approval_id"], "reject", reason="test")
        pump()
        snap = client.request_get(handle["request_id"])
        assert snap["state"] == "rejected", snap
        assert object_state() == before, "scene mutated by rejected restore"
        # rejection happens before execution: no transaction record
        assert all(t.checkpoint_id != cp_id or t.state == "verified"
                   for t in store.all())
        # and specifically no NEW transaction from this attempt
        assert not any(t.request_id == "req_reject_1" for t in store.all())
    check("rejection_does_not_mutate_or_record", t_rejection_no_mutation)

    # -- 8: cancellation before execution --------------------------------------
    def t_cancel_before_execution():
        cp_id = build_base_scene(ctx)
        mutate_scene()
        before = object_state()
        handle = invoke_now({
            "id": "req_cancel_1", "client": "test",
            "params": {"tool": "checkpoint",
                       "arguments": {"action": "restore",
                                     "checkpoint_id": cp_id}}})
        assert handle["state"] == "awaiting_approval", handle
        cancelled = client.cancel(handle["request_id"])
        assert cancelled.get("state") in ("rejected", "cancel_queued"), cancelled
        pump()
        snap = client.request_get(handle["request_id"])
        assert snap["state"] in ("rejected", "cancelled"), snap
        assert snap["state"] in ("rejected", "cancelled"), snap
        assert object_state() == before, "scene mutated by cancelled restore"
        assert not any(t.request_id == "req_cancel_1" for t in store.all())
    check("cancellation_before_execution_leaves_scene", t_cancel_before_execution)

    # -- 9: duplicate request id replays cached outcome --------------------------
    def t_duplicate_suppression():
        cp_id = build_base_scene(ctx)
        h1 = invoke_now({
            "id": "req_dup_1", "client": "test",
            "params": {"tool": "checkpoint",
                       "arguments": {"action": "restore",
                                     "checkpoint_id": cp_id}}})
        client.decide(h1["approval_id"], "approve", reason="test")
        pump()
        snap1 = client.request_get(h1["request_id"])
        assert snap1["state"] == "completed", snap1
        # same id + same params -> cached replay of the original handle,
        # no second execution (the cached snapshot is the enqueue-time one)
        h2 = invoke_now({
            "id": "req_dup_1", "client": "test",
            "params": {"tool": "checkpoint",
                       "arguments": {"action": "restore",
                                     "checkpoint_id": cp_id}}})
        assert h2["request_id"] == h1["request_id"]
        n_txns = sum(1 for t in store.all()
                     if t.checkpoint_id == cp_id and t.state == "verified")
        assert n_txns == 1, f"restore executed {n_txns} times"
    check("duplicate_request_id_suppressed", t_duplicate_suppression)

    # -- 10: corrupt checkpoint file -> failed, honest ---------------------------
    def t_corrupt_file():
        cp_id = build_base_scene(ctx)
        cp = project.get_checkpoint(cp_id)
        with open(cp["blend_path"], "wb") as fh:
            fh.write(b"not a blend file at all")
        before = object_state()
        result = service.invoke("checkpoint", {
            "action": "restore", "checkpoint_id": cp_id})
        assert not result["ok"], "corrupt file must not report success"
        failed = [t for t in store.all() if t.state == "failed"]
        assert failed, "no failed transaction recorded"
        assert failed[-1].error, "failed transaction has no error details"
        # scene untouched: the read-only inventory step fails before the
        # transition begins
        assert object_state() == before, object_state()
    check("corrupt_checkpoint_fails_honestly", t_corrupt_file)

    # -- 11: restore_status queries ------------------------------------------------
    def t_restore_status():
        data = service.invoke("checkpoint", {"action": "restore_status"})
        assert data["ok"], data
        statuses = data["data"]["states"]
        assert "verified" in statuses["terminal"]
        assert "transitioning" in statuses["non_terminal"]
        verified = [t for t in data["data"]["transactions"]
                    if t["state"] == "verified"]
        assert verified, "no verified transactions found"
        one = service.invoke("checkpoint", {
            "action": "restore_status",
            "transaction_id": verified[0]["id"]})
        assert one["ok"] and one["data"]["found"]
        missing = service.invoke("checkpoint", {
            "action": "restore_status", "transaction_id": "txn_nope"})
        assert missing["ok"] and not missing["data"]["found"]
    check("restore_status_queries", t_restore_status)

    # -- 12: no duplicate timers/listeners; queue unchanged -----------------------
    def t_no_duplicate_timers():
        pump(times=5)  # drain anything the tests left queued
        assert tr._timer_registered, "pump timer not registered"
        assert tr.running, "listener died"
        assert tr._queue.empty(), "queue not drained"
        # exactly one server thread alive
        alive = [t for t in threading.enumerate()
                 if t.name == "artisan-backend" and t.is_alive()]
        assert len(alive) == 1, f"{len(alive)} backend listener threads"
        # generation is stable for a running backend
        hello = client.hello()
        assert hello.get("generation") == tr.generation
    check("no_duplicate_timers_or_listeners_after_restore",
          t_no_duplicate_timers)

    tr.stop()
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{'PASSED' if not failed else 'FAILED'} "
          f"({len(RESULTS) - len(failed)}/{len(RESULTS)})")
    if failed:
        for name in failed:
            print("  FAILED:", name)
        sys.exit(1)


if __name__ == "__main__":
    main()