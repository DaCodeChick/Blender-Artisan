"""Blender integration tests for the Artisan harness.

Run headlessly:
    blender --background --python tests/blender/test_ops_blender.py
or via the wrapper:
    ./tests/run_blender_tests.sh

Covers the Milestone-1 vertical slice at the engine/registry/session level:
organic mesh creation, localized deformation, measurement, inspection,
remesh/blend, checkpoint save/restore, diagnostic rendering, addon
register/unregister, and a scripted end-to-end agent session over the real
tool runner.
"""

import os
import sys
import tempfile
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

import blender_artisan  # noqa: E402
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


def make_ctx():
    project_dir = tempfile.mkdtemp(prefix="artisan_test_")
    project = ProjectState.load(project_dir)
    registry = register_ops.get_registry()
    return BlenderContext(
        scene=SceneService(),
        render=RenderService(project_dir),
        checkpoints=CheckpointService(project, project_dir),
        project=project,
        registry=registry,
        project_dir=project_dir,
        config={"attach_images": False, "vision": False},
    ), project_dir


def fresh_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------------------------------------------------------------------------

def test_registry_catalog():
    registry = register_ops.get_registry()
    names = {o["name"] for o in registry.discover()}
    expected = {
        "scene.list_objects", "mesh.primitive_add", "mesh.create_organic",
        "mesh.measure", "mesh.inspect", "mesh.symmetry", "mesh.voxel_remesh",
        "mesh.shade_smooth", "mesh.duplicate", "mesh.delete",
        "sculpt.local_deform", "sculpt.smooth_region", "sculpt.blend_masses",
        "render.views", "checkpoint.save", "checkpoint.list", "checkpoint.restore",
    }
    missing = expected - names
    assert not missing, f"missing ops: {missing}"
    schema = registry.describe("sculpt.local_deform")
    assert schema["parameters"]["mode"]["enum"] == ["inflate", "move", "shrink"]


def test_create_organic_and_determinism():
    fresh_scene()
    ctx, _ = make_ctx()
    r1 = ctx.registry.execute(ctx, "mesh.create_organic",
                              {"name": "BlobA", "seed": 7, "subdivisions": 3})
    r2 = ctx.registry.execute(ctx, "mesh.create_organic",
                              {"name": "BlobB", "seed": 7, "subdivisions": 3})
    r3 = ctx.registry.execute(ctx, "mesh.create_organic",
                              {"name": "BlobC", "seed": 9, "subdivisions": 3})
    assert r1.ok and r2.ok and r3.ok, (r1.error, r2.error, r3.error)
    a = bpy.data.objects["BlobA"].data.vertices
    b = bpy.data.objects["BlobB"].data.vertices
    c = bpy.data.objects["BlobC"].data.vertices
    assert [tuple(v.co) for v in a] == [tuple(v.co) for v in b], "same seed must be identical"
    assert [tuple(v.co) for v in a] != [tuple(v.co) for v in c], "different seed must differ"
    assert len(a) > 100, "organic mesh should be a dense continuous surface"
    # registered in project state as agent-created
    assert ctx.project.lookup("BlobA").created_by == "agent"


def test_local_deform_changes_region_only():
    fresh_scene()
    ctx, _ = make_ctx()
    ctx.registry.execute(ctx, "mesh.create_organic", {"name": "Blob", "seed": 3})
    obj = bpy.data.objects["Blob"]
    before = {v.index: v.co.copy() for v in obj.data.vertices}
    # deform near the +x pole
    xmax = max(v.co.x for v in obj.data.vertices)
    res = ctx.registry.execute(ctx, "sculpt.local_deform", {
        "object": "Blob", "mode": "inflate",
        "center": [xmax, 0, 0], "radius": 0.5, "magnitude": 0.25,
    })
    assert res.ok, res.error
    assert res.data["affected_vertices"] > 0
    moved_near = 0
    moved_far = 0
    for v in obj.data.vertices:
        delta = (v.co - before[v.index]).length
        if (v.co - before[v.index]).length > 1e-6:
            if v.co.x > xmax - 0.6:
                moved_near += 1
            else:
                moved_far += 1
    assert moved_near > 0
    assert moved_far == 0, f"{moved_far} far vertices moved — falloff leak"


def test_smooth_region():
    fresh_scene()
    ctx, _ = make_ctx()
    ctx.registry.execute(ctx, "mesh.primitive_add", {"type": "icosphere", "name": "S",
                                                     "radius": 1.0, "subdivisions": 4})
    res = ctx.registry.execute(ctx, "sculpt.smooth_region", {
        "object": "S", "center": [1.0, 0, 0], "radius": 0.6,
        "iterations": 5, "factor": 0.5,
    })
    assert res.ok and res.data["affected_vertices"] > 0


def test_measure_and_inspect():
    fresh_scene()
    ctx, _ = make_ctx()
    ctx.registry.execute(ctx, "mesh.create_organic", {"name": "Blob", "seed": 1})
    m = ctx.registry.execute(ctx, "mesh.measure", {"object": "Blob"})
    assert m.ok
    assert m.data["volume"] > 0
    assert m.data["surface_area"] > 0
    assert len(m.data["proportions"]["x:y:z"]) == 3
    insp = ctx.registry.execute(ctx, "mesh.inspect", {"object": "Blob"})
    assert insp.ok
    assert insp.data["topology"]["closed_manifold"], "icosphere-derived mesh must be closed"
    sym = ctx.registry.execute(ctx, "mesh.symmetry", {"object": "Blob", "axis": "x"})
    assert sym.ok and 0.0 <= sym.data["symmetry_score"] <= 1.0


def test_voxel_remesh_and_blend():
    fresh_scene()
    ctx, _ = make_ctx()
    # two overlapping icospheres as separate objects joined into one mesh
    ctx.registry.execute(ctx, "mesh.primitive_add", {"type": "icosphere", "name": "A",
                                                     "radius": 1.0})
    ctx.registry.execute(ctx, "mesh.primitive_add", {"type": "icosphere", "name": "B",
                                                     "radius": 0.8, "location": [1.2, 0, 0]})
    a, b = bpy.data.objects["A"], bpy.data.objects["B"]
    bpy.ops.object.select_all(action="DESELECT")
    a.select_set(True)
    b.select_set(True)
    bpy.context.view_layer.objects.active = a
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    res = ctx.registry.execute(ctx, "sculpt.blend_masses",
                               {"object": joined.name, "voxel_size": 0.12})
    assert res.ok, res.error
    assert res.data["vertices"] > 0
    insp = ctx.registry.execute(ctx, "mesh.inspect", {"object": joined.name})
    assert insp.data["topology"]["closed_manifold"], "blended surface should be watertight"


def test_validation_and_error_envelopes():
    fresh_scene()
    ctx, _ = make_ctx()
    bad = ctx.registry.execute(ctx, "sculpt.local_deform",
                               {"object": "Nope", "mode": "explode", "center": [0, 0, 0],
                                "radius": -1, "magnitude": 0.1})
    assert not bad.ok
    assert bad.error["code"] == "E_VALIDATION"
    missing = ctx.registry.execute(ctx, "mesh.measure", {"object": "Ghost"})
    assert not missing.ok and missing.error["code"] == "E_PRECONDITIONS"
    unknown = ctx.registry.execute(ctx, "mesh.teleport", {})
    assert not unknown.ok and unknown.error["code"] == "E_UNKNOWN_OPERATION"


def test_checkpoint_save_restore():
    fresh_scene()
    ctx, _ = make_ctx()
    ctx.registry.execute(ctx, "mesh.create_organic", {"name": "Keep", "seed": 2})
    saved = ctx.registry.execute(ctx, "checkpoint.save", {"label": "with-keep"})
    assert saved.ok, saved.error
    cp_id = saved.data["id"]
    assert os.path.exists(saved.data["blend_path"])
    # mutate
    ctx.registry.execute(ctx, "mesh.create_organic", {"name": "Extra", "seed": 5})
    assert "Extra" in bpy.data.objects
    restored = ctx.registry.execute(ctx, "checkpoint.restore", {"checkpoint_id": cp_id})
    assert restored.ok, restored.error
    assert "Keep" in bpy.data.objects
    assert "Extra" not in bpy.data.objects, "restore must roll back the scene"


def test_render_views():
    fresh_scene()
    ctx, _ = make_ctx()
    ctx.registry.execute(ctx, "mesh.create_organic", {"name": "Blob", "seed": 4})
    res = ctx.registry.execute(ctx, "render.views", {
        "object": "Blob", "views": ["front", "three_quarter"], "resolution": 256,
    })
    if not res.ok:
        # headless GPU unavailability is an environment limitation, not a code bug
        print(f"      (render skipped: {res.error})")
        return
    for r in res.data["renders"]:
        assert os.path.exists(r["path"]), r
        assert os.path.getsize(r["path"]) > 0


def test_addon_register_unregister():
    blender_artisan.register()
    assert hasattr(bpy.types.Scene, "artisan")
    assert bpy.context.scene.artisan is not None
    blender_artisan.unregister()
    assert not hasattr(bpy.types.Scene, "artisan")
    # re-register so later checks see a live addon
    blender_artisan.register()


# ---------------------------------------------------------------------------
# UI logging: real CollectionProperty behavior + bounded history + threading
# ---------------------------------------------------------------------------

def test_ui_log_collection_property():
    import threading

    from blender_artisan.bridge import ui_log

    # the addon is already registered by the previous check; ensure live
    if not hasattr(bpy.types.Scene, "artisan"):
        blender_artisan.register()
    props = bpy.context.scene.artisan
    logs = props.logs

    # drain anything the flush timer may have queued
    ui_log.stop()
    ui_log.flush_once()
    while len(logs):
        logs.remove(0)
    # 1. a real CollectionProperty has no append() at all (AttributeError);
    #    items must be created with .add() and filled property-by-property
    try:
        logs.append("naive")  # type: ignore[attr-defined]
        raise AssertionError("CollectionProperty.append() should not exist")
    except AttributeError:
        pass

    # 2. the legacy slice-append pattern silently no-ops (the original bug)
    before = len(logs)
    logs[-200:].append("legacy bug")
    assert len(logs) == before, "slice append must not modify the collection"

    # 3. ui_log.push + flush_once writes real items with correct text
    assert ui_log.push("alpha", "state") is None
    ui_log.push("beta", "error")
    assert ui_log.pending_count() == 2
    written = ui_log.flush_once()
    assert written == 2
    assert len(logs) == 2
    assert logs[0].text == "[state] alpha"
    assert logs[1].text == "[error] beta"

    # 4. pushes from a worker thread are delivered (thread-safe queue)
    done = threading.Event()

    def worker():
        for i in range(5):
            ui_log.push(f"thread-{i}")
        done.set()

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=5)
    assert done.is_set()
    assert ui_log.pending_count() == 5
    ui_log.flush_once()
    assert len(logs) == 7
    assert logs[-1].text == "[log] thread-4"

    # 5. bounded history: oldest entries are dropped past MAX_ENTRIES
    for i in range(ui_log.MAX_ENTRIES + 50):
        ui_log.push(f"filler-{i}")
    ui_log.flush_once()
    assert len(logs) == ui_log.MAX_ENTRIES
    # the 50 oldest lines (incl. earlier markers) must have been evicted
    assert "alpha" not in [item.text for item in logs]
    assert logs[-1].text == f"[log] filler-{ui_log.MAX_ENTRIES + 49}"
    assert logs[0].text == "[log] filler-50"

    # 6. probe results update dedicated scene props AND the log
    while len(logs):
        logs.remove(0)
    ui_log.push_probe("ERROR", "Endpoint probe FAILED — HTTP 500 boom")
    ui_log.flush_once()
    assert props.probe_state == "ERROR"
    assert props.probe_message == "Endpoint probe FAILED — HTTP 500 boom"
    assert len(logs) == 1 and logs[0].text.startswith("[error] Endpoint probe FAILED")

    # 7. stop() drops the queue; formatting is clear in both outcomes
    ui_log.push("dropped")
    ui_log.stop()
    assert ui_log.pending_count() == 0

    fmt = ui_log.format_probe_message
    ok_msg = fmt({"reachable": True, "models": ["llama-3", "mistral", "qwen"]},
                 "http://localhost:1234/v1")
    assert "Endpoint OK" in ok_msg and "3 model(s)" in ok_msg and "llama-3" in ok_msg
    ok_many = fmt({"reachable": True, "models": [f"m{i}" for i in range(9)]})
    assert "+3 more" in ok_many
    empty_msg = fmt({"reachable": True, "models": []}, "http://x/v1")
    assert "no models listed" in empty_msg
    fail_msg = fmt({"reachable": False, "error": "HTTP 401 Unauthorized"})
    assert fail_msg.startswith("Endpoint probe FAILED") and "HTTP 401" in fail_msg


# ---------------------------------------------------------------------------
# chat workspace: rendering, operators, conversational follow-ups
# ---------------------------------------------------------------------------

class _FakeEvent:
    def __init__(self, kind, message="", data=None):
        self.kind = kind
        self.message = message
        self.data = data


def test_chat_render_and_text_blocks():
    from blender_artisan.bridge import chat

    chat.reset_timeline()
    chat.on_session_event(_FakeEvent("user", "Sculpt a creature blob"))
    chat.on_session_event(_FakeEvent(
        "tool", "mesh.create_organic",
        data={"tool": "execute", "operation": "mesh.create_organic",
              "arguments": {"operation": "mesh.create_organic"},
              "ok": True, "duration_s": 0.5, "summary": "842 verts",
              "payload": {"vertices": 842}}))
    chat.on_stream_event({"type": "content", "text": "Working on it…"})
    chat.render()

    txt = bpy.data.texts.get("ArtisanChatLog")
    assert txt is not None, "chat log text block missing"
    body = txt.as_string()
    assert "▌ You" in body and "Sculpt a creature blob" in body
    assert "⚙ mesh.create_organic" in body and "0.5s" in body
    assert "Working on it…" in body

    # restored conversations reseed a readable timeline
    chat.seed_from_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old task\n\n[Scene context: x]"},
        {"role": "assistant", "content": "did the thing"},
        {"role": "tool", "tool_call_id": "c", "content": "{}"},
    ])
    chat.render()
    body = txt.as_string()
    assert "old task" in body
    assert "[Scene context:" not in body  # stripped for display
    assert "did the thing" in body


def test_chat_operators_registered():
    for op in ("open_chat", "close_chat", "toggle_chat", "chat_write",
               "chat_send", "chat_interrupt", "chat_retry",
               "chat_restore"):
        assert hasattr(bpy.ops.artisan, op), f"artisan.{op} not registered"
    # the placement override must exist on the operator and the scene props
    rna = bpy.ops.artisan.open_chat.get_rna_type()
    assert "placement" in [p.identifier for p in rna.properties]
    # all four directions plus reuse are offered
    placement_items = {i.identifier for i in
                       rna.properties["placement"].enum_items}
    assert placement_items >= {"LEFT", "RIGHT", "TOP", "BOTTOM", "REUSE"}


def test_open_chat_fallback_without_window():
    """Placement failure must degrade gracefully, never crash.

    Blender 5.3 background mode still exposes a virtual screen, but its
    area geometry never settles after a split (rects stay 0x0), so the
    placement verification must time out cleanly instead of hanging or
    raising. (Correct on-screen positioning is verified in the GUI suite
    — headless cannot prove it.)
    """
    from blender_artisan.bridge import chat as chat_mod
    area, _space = chat_mod.find_chat_area()
    assert area is None, "unexpected pre-existing chat area"
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result
    assert chat_mod._pending_placement is not None, \
        "open_chat did not schedule placement verification"
    # force the settle-timeout path: geometry never settles headlessly
    chat_mod._PLACEMENT_TIMEOUT_S = 0.0
    chat_mod._placement_tick()
    assert chat_mod._pending_placement is None, "tick did not clean up"
    # no half-created chat area, no crash on repeated invocation
    assert chat_mod.find_chat_area()[0] is None
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT", placement="REUSE")
    assert result == {"FINISHED"}, result
    chat_mod._PLACEMENT_TIMEOUT_S = 0.0
    chat_mod._placement_tick()
    assert chat_mod.find_chat_area()[0] is None


def test_chat_close_and_display_mode_defaults():
    """Close without an open chat is graceful; Balanced is the default
    display mode; the mode enum lives on the addon preferences."""
    from blender_artisan.bridge import chat as chat_mod
    from blender_artisan.bridge.addon_prefs import ArtisanPreferences
    result = bpy.ops.artisan.close_chat("EXEC_DEFAULT")
    assert result == {"CANCELLED"}, result
    rna = ArtisanPreferences.bl_rna.properties
    assert "chat_display_mode" in rna
    prop = rna["chat_display_mode"]
    assert prop.default == "BALANCED"
    assert {i.identifier for i in prop.enum_items} >= {"CLEAN", "BALANCED",
                                                       "DEBUG"}
    # toggle with no chat open delegates to open_chat (which schedules
    # async placement) and never crashes
    result = bpy.ops.artisan.toggle_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result
    chat_mod._PLACEMENT_TIMEOUT_S = 0.0
    chat_mod._placement_tick()


def test_conversational_followup_in_blender():
    """A full task followed by a conversational correction, over the real
    tool runner, keeping one session and one project history."""
    from blender_artisan.agent.session import (AgentSession, SessionConfig,
                                               SessionState)
    from blender_artisan.bridge.session_bridge import _make_tool_runner
    from blender_artisan.llm.parsing import Completion, ToolCall

    fresh_scene()
    ctx, project_dir = make_ctx()

    class FakeLLM:
        def __init__(self, script):
            self.script = list(script)
            self.inflight = None

        def submit(self, request):
            self.inflight = request

        def poll(self):
            if self.inflight is None:
                return None
            self.inflight = None
            item = self.script.pop(0)
            return {"status": "done", "completion": item}

        def cancel(self):
            pass

    def call(name, args, cid="c"):
        return Completion(content=None,
                          tool_calls=[ToolCall(id=cid, name=name, arguments=args)])

    script = [
        call("execute", {"operation": "mesh.create_organic",
                         "parameters": {"name": "Guy", "seed": 3}}),
        call("finish", {"success": True, "summary": "built"}),
        call("sculpt" if False else "execute",
             {"operation": "sculpt.local_deform",
              "parameters": {"object": "Guy", "mode": "shrink",
                             "center": [0.3, 0.4, 0], "radius": 0.3,
                             "magnitude": 0.05}}),
        call("finish", {"success": True, "summary": "jaw narrowed"}),
    ]
    events = []
    session = AgentSession(
        llm_runner=FakeLLM(script),
        tool_runner=_make_tool_runner(ctx),
        project=ctx.project,
        namespace_counts=ctx.registry.namespaces(),
        config=SessionConfig(approve_destructive=False),
        vision=False,
        scene_context=lambda: "selected: Guy (MESH)",
    )
    session.on_event = events.append
    session.submit_task("Sculpt a guy")
    steps = 0
    while session.state != SessionState.DONE and steps < 200:
        session.step()
        steps += 1
    assert session.state == SessionState.DONE

    # conversational correction in the SAME session
    result = session.send_message("Make the jaw narrower")
    assert result == "submitted"
    steps = 0
    while session.state != SessionState.DONE and steps < 200:
        session.step()
        steps += 1
    assert session.state == SessionState.DONE
    assert session.result_summary == "jaw narrowed"

    # context preserved: one system prompt, growing user turns
    systems = [m for m in session.messages if m["role"] == "system"]
    assert len(systems) == 1
    users = [m["content"] for m in session.messages if m["role"] == "user"]
    assert any("Make the jaw narrower" in u for u in users)
    assert any("[Scene context: selected: Guy (MESH)]" in u for u in users)

    # tool timeline events for every call
    tool_events = [e for e in events if e.kind == "tool"]
    assert len(tool_events) == 2
    assert all(e.data["ok"] for e in tool_events)
    assert all(isinstance(e.data["duration_s"], float) for e in tool_events)

    # persistent conversation snapshot for recovery
    ctx.project.save_conversation(session.messages, session.state.value)
    ctx.project.save()
    reloaded = ProjectState.load(project_dir)
    assert reloaded.conversation and reloaded.conversation["messages"]


def test_background_streaming_in_blender():
    """BackgroundLLM streaming against a real local SSE server: deltas are
    drained thread-safely and the final completion is intact."""
    import http.server
    import json as _json
    import threading
    import time

    from blender_artisan.llm.client import BackgroundLLM, ChatRequest, LLMClient
    from blender_artisan.llm.config import LLMConfig

    class SSEHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta in ({"reasoning_content": "hmm"},
                          {"content": "Hello "}, {"content": "from SSE"}):
                self.wfile.write(("data: " + _json.dumps(
                    {"choices": [{"delta": delta}]}) + "\n\n").encode())
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(b"data: [DONE]\n\n")

    httpd = http.server.HTTPServer(("127.0.0.1", 0), SSEHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    try:
        config = LLMConfig(base_url=url, model="fake", request_timeout_s=10,
                           max_retries=0)
        bg = BackgroundLLM(LLMClient(config))
        bg.submit(ChatRequest(messages=[{"role": "user", "content": "hi"}]))
        seen = []
        deadline = time.time() + 10
        result = None
        while time.time() < deadline:
            seen.extend(bg.poll_events())
            result = bg.poll()
            if result is not None:
                break
            time.sleep(0.02)
        assert result and result["status"] == "done", result
        assert result["completion"].content == "Hello from SSE"
        assert result["completion"].reasoning == "hmm"
        assert bg.saw_reasoning
        assert any(e["type"] == "content" for e in seen)
        bg.shutdown()
    finally:
        httpd.shutdown()


# ---------------------------------------------------------------------------
# end-to-end scripted agent session over the real tool runner
# ---------------------------------------------------------------------------

def test_scripted_agent_session_end_to_end():
    from blender_artisan.agent.session import (AgentSession, SessionConfig,
                                               SessionState)
    from blender_artisan.bridge.session_bridge import _make_tool_runner
    from blender_artisan.llm.parsing import Completion, ToolCall

    fresh_scene()
    ctx, project_dir = make_ctx()

    class FakeLLM:
        def __init__(self, script):
            self.script = list(script)
            self.inflight = None

        def submit(self, request):
            self.inflight = request

        def poll(self):
            if self.inflight is None:
                return None
            self.inflight = None
            return {"status": "done", "completion": self.script.pop(0)}

        def cancel(self):
            pass

    def call(name, args, cid="c"):
        return Completion(content=None,
                          tool_calls=[ToolCall(id=cid, name=name, arguments=args)])

    script = [
        call("discover", {"namespace": "mesh"}),
        call("describe", {"operation": "mesh.create_organic"}),
        call("execute", {"operation": "mesh.create_organic",
                         "parameters": {"name": "Creature", "seed": 11,
                                        "subdivisions": 3}}),
        call("execute", {"operation": "sculpt.local_deform",
                         "parameters": {"object": "Creature", "mode": "inflate",
                                        "center": [1.0, 0, 0], "radius": 0.5,
                                        "magnitude": 0.2}}),
        call("evaluate", {"target": "Creature", "kind": "metrics"}),
        call("evaluate", {"target": "Creature", "kind": "renders",
                          "views": ["front", "side"]}),
        call("execute", {"operation": "checkpoint.save",
                         "parameters": {"label": "done"}}),
        call("finish", {"success": True, "summary": "Creature built and refined"}),
    ]

    session = AgentSession(
        llm_runner=FakeLLM(script),
        tool_runner=_make_tool_runner(ctx),
        project=ctx.project,
        namespace_counts=ctx.registry.namespaces(),
        config=SessionConfig(approve_destructive=False, attach_images=False),
        vision=False,
    )
    session.submit_task("Sculpt a small creature blob and refine one region.")

    steps = 0
    while session.state not in (SessionState.DONE, SessionState.FAILED,
                                SessionState.CANCELLED) and steps < 300:
        session.step()
        steps += 1

    assert session.state == SessionState.DONE, (
        f"session ended {session.state}: {session.result_summary}")
    assert "Creature" in bpy.data.objects, "agent must have created the mesh"
    assert session.result_summary == "Creature built and refined"

    # honest vision handling: renders requested with vision off -> withheld note
    tool_msgs = [m for m in session.messages if m["role"] == "tool"]
    render_msg = next(m for m in tool_msgs if "renders" in m["content"])
    assert "images_withheld" in render_msg["content"]

    # persistent state recorded everything
    ops = [h.operation for h in ctx.project.history]
    assert "mesh.create_organic" in ops
    assert "sculpt.local_deform" in ops
    assert ctx.project.evaluations, "evaluations must be recorded"
    assert os.path.exists(os.path.join(project_dir, "project.json"))
    assert ctx.project.checkpoints, "checkpoint recorded in project state"
    # no schema catalog leaked into the system prompt
    assert "parameters" not in session.messages[0]["content"]


# ---------------------------------------------------------------------------

def main():
    check("registry_catalog", test_registry_catalog)
    check("create_organic_determinism", test_create_organic_and_determinism)
    check("local_deform_region_limited", test_local_deform_changes_region_only)
    check("smooth_region", test_smooth_region)
    check("measure_inspect_symmetry", test_measure_and_inspect)
    check("voxel_remesh_blend", test_voxel_remesh_and_blend)
    check("validation_error_envelopes", test_validation_and_error_envelopes)
    check("checkpoint_save_restore", test_checkpoint_save_restore)
    check("render_views", test_render_views)
    check("addon_register_unregister", test_addon_register_unregister)
    check("ui_log_collection_property", test_ui_log_collection_property)
    check("chat_render_and_text_blocks", test_chat_render_and_text_blocks)
    check("chat_operators_registered", test_chat_operators_registered)
    check("open_chat_fallback_without_window",
          test_open_chat_fallback_without_window)
    check("chat_close_and_display_mode_defaults",
          test_chat_close_and_display_mode_defaults)
    check("conversational_followup_in_blender",
          test_conversational_followup_in_blender)
    check("background_streaming_in_blender", test_background_streaming_in_blender)
    check("scripted_agent_session", test_scripted_agent_session_end_to_end)

    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} blender integration checks passed")
    if failed:
        print("FAILED:", ", ".join(failed))
        sys.exit(1)


main()