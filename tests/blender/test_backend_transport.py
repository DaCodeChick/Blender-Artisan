"""Real-Blender backend transport tests (M4 §16 subset, Stage A).

Run headlessly:
    blender --background --factory-startup \
        --python tests/blender/test_backend_transport.py
or via the wrapper: ./tests/run_backend_tests.sh

Uses the REAL operation registry and REAL scene mutations (no stub scene):
hello/capabilities, tool discovery, authoritative schemas with revision,
real mesh creation, inspection, field-level validation errors, nonmutation
of rejected calls, approval gating (approve + reject), cancellation,
duplicate requests, auth failure, reconnection, checkpoints, main-thread
execution, and graceful shutdown.

In --background mode Blender does not run the timer loop during the test
script, so jobs are pumped deterministically by calling the transport pump
directly on the main thread (the same function the GUI timer invokes).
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
from blender_artisan.backend.client import ArtisanBackendClient, BackendError  # noqa: E402
from blender_artisan.backend.protocol import PROTOCOL_VERSION  # noqa: E402
from blender_artisan.backend.service import ModelingService  # noqa: E402
from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402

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


def make_service():
    project_dir = tempfile.mkdtemp(prefix="artisan_m4_backend_")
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
    return ModelingService(ctx), project_dir


THREAD_IDS = []


def main():
    fresh_scene()
    service, project_dir = make_service()

    # record which thread executes jobs
    original_invoke = service.invoke

    def spy_invoke(tool, arguments, meta=None):
        THREAD_IDS.append(threading.get_ident())
        return original_invoke(tool, arguments, meta=meta)

    service.invoke = spy_invoke
    main_ident = threading.get_ident()

    tr = backend.BackendTransport(service, project_dir,
                                  request_timeout=10.0)
    info = tr.start(bind="127.0.0.1", port=0)
    token = open(info["token_path"], encoding="utf-8").read()
    client = ArtisanBackendClient(f"http://127.0.0.1:{info['port']}", token)

    def pump(times=3):
        for _ in range(times):
            tr._pump()

    # 1. hello / version negotiation / capabilities
    def t_hello():
        res = client.hello()
        assert res["version"] == PROTOCOL_VERSION
        assert "tool_schemas" in res["capabilities"]
        assert "authorization" in res["capabilities"]
        assert isinstance(res["registry_revision"], int)
    check("hello_negotiates_version_and_capabilities", t_hello)

    # 2. seven tools discovered
    def t_tools():
        names = {t["name"] for t in client.tools_list()}
        assert names == {"discover", "describe", "execute", "inspect",
                         "evaluate", "checkpoint", "finish"}
    check("seven_tools_discovered", t_tools)

    # 3. authoritative schema + revision
    def t_describe():
        schema = client.describe("mesh.primitive_add")["schema"]
        assert schema["name"] == "mesh.primitive_add"
        assert schema["registry_revision"] == service.registry.revision
        props = schema["parameters"]  # ParamGroup.to_schema: {name: spec}
        assert "type" in props and "radius" in props
    check("schema_retrieval_with_revision", t_describe)

    # 4. real mesh creation through approval gate
    def t_create():
        handle = client.invoke("execute", {
            "operation": "mesh.primitive_add",
            "parameters": {"type": "cube", "name": "M4Box", "radius": 1.0}})
        # primitive_add is non-destructive: queued -> completed
        assert handle["state"] == "queued", handle
        pump()
        snap = client.wait_for(handle["request_id"], timeout=10)
        assert snap["state"] == "completed", snap
        assert snap["result"]["ok"]
        assert "M4Box" in bpy.data.objects
        # destructive op must gate on approval (target a scratch object so
        # the inspected box survives this check)
        client.invoke("execute", {"operation": "mesh.primitive_add",
                                  "parameters": {"type": "cube",
                                                 "name": "M4Temp"}})
        pump()
        handle2 = client.invoke("execute", {
            "operation": "mesh.delete",
            "parameters": {"object": "M4Temp"}})
        assert handle2["state"] == "awaiting_approval", handle2
        events = client.events(0)
        assert any(e["kind"] == "approval_requested" for e in events)
        client.decide(handle2["approval_id"], "approve")
        pump()
        snap2 = client.wait_for(handle2["request_id"], timeout=10)
        assert snap2["state"] == "completed", snap2
        assert "M4Temp" not in bpy.data.objects
        assert "M4Box" in bpy.data.objects  # inspected later
    check("destructive_create_gated_and_executes_real_mesh", t_create)

    # 5. real geometry inspection
    def t_inspect():
        handle = client.invoke("inspect", {"target": "M4Box"})
        pump()
        snap = client.wait_for(handle["request_id"], timeout=10)
        assert snap["state"] == "completed"
        data = snap["result"]["data"]
        assert data["name"] == "M4Box"
        assert data.get("dimensions") or data.get("dims") or "vertices" in data
    check("inspect_returns_real_geometry", t_inspect)

    # 6. field-level validation error + nonmutation
    def t_validation():
        before = len(bpy.data.objects)
        handle = client.invoke("execute", {
            "operation": "mesh.primitive_add",
            "parameters": {"type": "cube", "name": "Bad",
                           "radius": [1, 2]}})
        pump()
        snap = client.wait_for(handle["request_id"], timeout=10)
        assert snap["state"] == "failed"
        err = snap["result"]["error"]
        assert err["code"] == "E_VALIDATION"
        assert err["details"]["executed"] is False
        paths = {e["path"] for e in err["details"]["errors"]}
        assert "radius" in paths
        assert len(bpy.data.objects) == before  # rejected call changed nothing
    check("validation_field_errors_and_nonmutation", t_validation)

    # 7. approval rejection leaves scene unchanged
    def t_reject():
        before = sorted(o.name for o in bpy.data.objects)
        handle = client.invoke("execute", {
            "operation": "mesh.delete",
            "parameters": {"object": "M4Box"}})
        assert handle["state"] == "awaiting_approval"
        client.decide(handle["approval_id"], "reject", "not today")
        snap = client.wait_for(handle["request_id"], timeout=10)
        assert snap["state"] == "rejected"
        assert sorted(o.name for o in bpy.data.objects) == before
    check("approval_rejection_blocks_mutation", t_reject)

    # 8. cancellation semantics (queued dropped before start)
    def t_cancel_queued():
        job_tool, args = "inspect", {}
        from blender_artisan.backend.transport import _Job
        import hashlib, json as _json
        digest = hashlib.sha1(_json.dumps(args).encode()).hexdigest()
        job = _Job("rq_cancel", "test", job_tool, args, digest)
        tr._jobs["rq_cancel"] = job
        tr._queue.put_nowait(job)
        tr._handle_cancel("c1", {"request_id": "rq_cancel"})
        tr._pump()
        assert job.state == "cancelled"
        assert job.result["error"]["code"] == "E_CANCELLED"
    check("queued_job_cancellation", t_cancel_queued)

    # 9. cancellation of awaiting approval
    def t_cancel_approval():
        # recreate the box so a delete request has a target and gates
        client.invoke("execute", {"operation": "mesh.primitive_add",
                                  "parameters": {"type": "cube",
                                                 "name": "Gone"}})
        pump()
        handle = client.invoke("execute", {
            "operation": "mesh.delete",
            "parameters": {"object": "Gone"}})
        assert handle["state"] == "awaiting_approval", handle
        client.cancel(handle["request_id"])
        snap = client.wait_for(handle["request_id"], timeout=10)
        assert snap["state"] == "rejected"
        assert "Gone" in bpy.data.objects  # cancelled: nothing deleted
    check("awaiting_approval_cancellation", t_cancel_approval)

    # 10. duplicate request handling
    def t_duplicates():
        args = {"operation": "mesh.measure", "parameters": {"object": "M4Box"}}
        h1 = client.invoke("execute", args, request_id="dup1")
        pump()
        client.wait_for("dup1", timeout=10)
        h2 = client.invoke("execute", args, request_id="dup1")
        assert h2["request_id"] == "dup1"  # cached replay, not re-execution
        before_hits = len(THREAD_IDS)
        try:
            client.invoke("execute", {**args, "parameters": {"object": "M4Box",
                                                             "detail": 1}},
                          request_id="dup1")
            raise AssertionError("expected E_DUPLICATE refusal")
        except BackendError as exc:
            assert exc.code == "E_DUPLICATE", exc
        assert len(THREAD_IDS) == before_hits  # refused, not re-executed
        # explicit duplicate-with-different-params must be refused
        resp = client._post("tools.invoke", {"tool": "execute",
                                             "arguments": {**args,
                                                           "parameters":
                                                           {"object": "M4Box",
                                                            "zzz": 2}},
                                             }, request_id="dup1")
        assert resp.get("error", {}).get("code") == "E_DUPLICATE", resp
    check("duplicate_requests_replayed_or_refused", t_duplicates)

    # 11. auth failure + reconnection
    def t_auth():
        bad = ArtisanBackendClient(f"http://127.0.0.1:{info['port']}", "wrong")
        try:
            bad.hello()
            raise AssertionError("expected auth failure")
        except BackendError as exc:
            assert exc.code == "E_AUTH"
        client2 = ArtisanBackendClient(f"http://127.0.0.1:{info['port']}",
                                       token, client="second")
        assert client2.hello()["client"] == "second"
    check("token_auth_and_reconnection", t_auth)

    # 12. checkpoint through protocol
    def t_checkpoint():
        handle = client.invoke("checkpoint", {"action": "save",
                                              "label": "m4"})
        pump()
        snap = client.wait_for(handle["request_id"], timeout=10)
        assert snap["state"] == "completed" and snap["result"]["ok"]
        lst = client.invoke("checkpoint", {"action": "list"})
        pump()
        snap2 = client.wait_for(lst["request_id"], timeout=10)
        cps = snap2["result"]["data"]["checkpoints"]
        assert any(c.get("label") == "m4" for c in cps)
    check("checkpoint_save_and_list", t_checkpoint)

    # 13. main-thread execution guarantee
    def t_main_thread():
        assert THREAD_IDS, "no job executed"
        assert all(t == main_ident for t in THREAD_IDS), \
            f"jobs ran off main thread: {set(THREAD_IDS)} != {main_ident}"
    check("execution_on_main_thread", t_main_thread)

    # 14. graceful shutdown
    def t_shutdown():
        res = client.shutdown()
        assert res.get("stopping")
        for _ in range(20):
            if not tr.running:
                break
            time.sleep(0.1)
        assert not tr.running
        try:
            ArtisanBackendClient(f"http://127.0.0.1:{info['port']}",
                                 token).hello()
            raise AssertionError("expected connection refused after shutdown")
        except BackendError:
            pass
        assert not os.path.exists(info["token_path"])
    check("graceful_shutdown", t_shutdown)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} backend transport "
          f"checks passed")
    if failed:
        print("FAILED:", failed)
        sys.exit(1)
    print("BACKEND TRANSPORT TESTS PASSED")


if __name__ == "__main__":
    main()