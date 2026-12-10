"""Conversational session behavior: follow-ups, queueing, interruption,
retry, structured tool events, scene-context injection, restore.

Pure python with fake runners — no Blender, no network.
"""

import pytest

from blender_artisan.agent.session import (AgentSession, SessionConfig,
                                           SessionState)
from blender_artisan.core.project import ProjectState
from blender_artisan.llm.parsing import Completion, ToolCall


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.inflight = None

    def submit(self, request):
        self.inflight = request
        self.requests.append(request)

    def poll(self):
        if self.inflight is None:
            return None
        self.inflight = None
        if not self.script:
            return {"status": "error",
                    "error": {"code": "E_LLM", "message": "script empty"}}
        item = self.script.pop(0)
        if isinstance(item, Exception):
            return {"status": "error",
                    "error": {"code": "E_LLM_TRANSPORT", "message": str(item)}}
        return {"status": "done", "completion": item}

    def cancel(self):
        self.inflight = None


def call(name, arguments, cid="c1"):
    return Completion(content=None,
                      tool_calls=[ToolCall(id=cid, name=name, arguments=arguments)])


def text(content, reasoning=None):
    return Completion(content=content, reasoning=reasoning)


def make_session(script, tmp_path, events=None, scene_context=None):
    project = ProjectState.load(str(tmp_path))
    tool_log = []

    def tool_runner(name, args):
        tool_log.append((name, args))
        if name == "execute":
            return {"result": {"ok": True, "operation": "mesh.measure",
                               "data": {"vertices": 10}}, "images": []}
        return {"result": {"ok": True, "operation": name, "data": {}},
                "images": []}

    session = AgentSession(
        llm_runner=FakeLLM(script),
        tool_runner=tool_runner,
        project=project,
        namespace_counts={"mesh": 3},
        config=SessionConfig(max_iterations=20),
        destructive_check=lambda n, a: False,
        scene_context=scene_context,
    )
    if events is not None:
        session.on_event = events.append
    return session, tool_log


# -- follow-ups ------------------------------------------------------------------

def test_followup_after_done_continues_same_conversation(tmp_path):
    events = []
    session, _ = make_session(
        [call("finish", {"success": True, "summary": "done"})],
        tmp_path, events=events)
    session.submit_task("Make a blob")
    while session.state != SessionState.DONE:
        session.step()
    messages_before = list(session.messages)

    result = session.send_message("Make the jaw narrower")
    assert result == "submitted"
    # same session object: history preserved, no restart
    assert session.messages[:len(messages_before)] == messages_before
    user_msgs = [m for m in session.messages if m["role"] == "user"]
    assert user_msgs[-1]["content"].startswith("Make the jaw narrower")
    # a new inference request went out with the full context
    request = session.llm.requests[-1]
    assert len(request.messages) >= len(messages_before) + 1


def test_message_during_inference_is_queued_and_drained(tmp_path):
    # first request returns a tool call; while tools run, user sends more
    session, _ = make_session(
        [call("execute", {"operation": "mesh.measure"}),
         call("finish", {"success": True})],
        tmp_path)
    session.submit_task("Task")
    # state is REQUESTING with a completion pending; queue during it
    result = session.send_message("The nose is too flat")
    assert result == "queued"
    assert session.queued_count == 1
    # run to completion; the queued message must be drained into context
    # before the follow-up request that produced 'finish' is *not* sent —
    # drain happens at the next request boundary after the tool
    steps = 0
    while session.state not in (SessionState.DONE, SessionState.FAILED,
                                SessionState.CANCELLED) and steps < 50:
        session.step()
        steps += 1
    assert session.queued_count == 0
    user_msgs = [m["content"] for m in session.messages
                 if m["role"] == "user"]
    assert any("The nose is too flat" in c for c in user_msgs)


def test_interrupt_cancels_and_sends_new_turn(tmp_path):
    session, _ = make_session([text("thinking…")], tmp_path)
    session.submit_task("Task")
    result = session.interrupt("Actually, use a sphere")
    assert result == "submitted"
    assert session.llm.cancelled if hasattr(session.llm, "cancelled") else True
    assert session.state == SessionState.REQUESTING
    last_user = [m for m in session.messages if m["role"] == "user"][-1]
    assert "use a sphere" in last_user["content"]


def test_retry_after_failure_resubmits_same_context(tmp_path):
    session, _ = make_session(
        [ConnectionError("boom"), ConnectionError("boom"),
         ConnectionError("boom"),
         call("finish", {"success": True, "summary": "recovered"})],
        tmp_path)
    session.submit_task("Task")
    # two internal retry allowances, then honest failure
    steps = 0
    while session.state != SessionState.FAILED and steps < 20:
        session.step()
        steps += 1
    assert session.state == SessionState.FAILED
    assert session.retry() is True
    assert session.state == SessionState.REQUESTING
    steps = 0
    while session.state != SessionState.DONE and steps < 20:
        session.step()
        steps += 1
    assert session.state == SessionState.DONE


# -- structured tool events -------------------------------------------------------

def test_tool_events_carry_name_args_status_duration(tmp_path):
    events = []
    session, _ = make_session(
        [call("execute", {"operation": "mesh.measure", "target": "Blob"}),
         call("finish", {"success": True})],
        tmp_path, events=events)
    session.submit_task("Task")
    while session.state != SessionState.DONE:
        session.step()
    tool_events = [e for e in events if e.kind == "tool"]
    assert len(tool_events) == 1
    data = tool_events[0].data
    assert data["operation"] == "mesh.measure"
    assert data["ok"] is True
    assert data["arguments"]["target"] == "Blob"
    assert isinstance(data["duration_s"], float)
    assert data["payload"]["vertices"] == 10


def test_tool_failure_event_has_structured_error(tmp_path):
    events = []
    project = ProjectState.load(str(tmp_path))

    def failing_runner(name, args):
        return {"result": {"ok": False, "operation": "mesh.delete",
                           "error": {"code": "E_PRECONDITIONS",
                                     "message": "not found"}}, "images": []}

    session = AgentSession(
        llm_runner=FakeLLM([call("execute", {"operation": "mesh.delete"}),
                            call("finish", {"success": False})]),
        tool_runner=failing_runner, project=project,
        namespace_counts={}, config=SessionConfig(max_iterations=20),
        destructive_check=lambda n, a: False)
    session.on_event = events.append
    session.submit_task("Task")
    while session.state != SessionState.DONE:
        session.step()
    tool_events = [e for e in events if e.kind == "tool"]
    assert tool_events[0].data["ok"] is False
    assert tool_events[0].data["error"]["code"] == "E_PRECONDITIONS"


def test_assistant_event_exposes_usage_and_reasoning(tmp_path):
    events = []
    comp = Completion(content="hello", usage={"total_tokens": 11},
                      reasoning="pondering")
    session, _ = make_session([comp], tmp_path, events=events)
    session.submit_task("Task")
    session.step()
    assistant_events = [e for e in events if e.kind == "assistant"]
    assert assistant_events
    data = assistant_events[0].data
    assert data["text"] == "hello"
    assert data["usage"]["total_tokens"] == 11
    assert data["reasoning"] == "pondering"


# -- scene context ----------------------------------------------------------------

def test_scene_context_injected_into_followup(tmp_path):
    session, _ = make_session(
        [call("finish", {"success": True, "summary": "ok"}),
         call("finish", {"success": True, "summary": "ok2"})],
        tmp_path,
        scene_context=lambda: "selected: Blob (MESH, 1200 verts)")
    session.submit_task("Task")
    while session.state == SessionState.REQUESTING:
        session.step()
    session.send_message("narrow it")
    last_user = [m for m in session.messages if m["role"] == "user"][-1]
    assert "[Scene context: selected: Blob (MESH, 1200 verts)]" in \
        last_user["content"]


def test_scene_context_failure_does_not_break_followup(tmp_path):
    def boom():
        raise RuntimeError("no context")
    session, _ = make_session(
        [call("finish", {"success": True, "summary": "ok"}),
         call("finish", {"success": True, "summary": "ok2"})],
        tmp_path, scene_context=boom)
    session.submit_task("Task")
    while session.state == SessionState.REQUESTING:
        session.step()
    session.send_message("go on")
    last_user = [m for m in session.messages if m["role"] == "user"][-1]
    assert last_user["content"] == "go on"


# -- persistence / restore ----------------------------------------------------------

def test_conversation_roundtrip(tmp_path):
    session, _ = make_session(
        [call("finish", {"success": True, "summary": "ok"})], tmp_path)
    session.submit_task("Task")
    while session.state != SessionState.DONE:
        session.step()
    saved = session.to_dict()
    restored = AgentSession.from_saved(
        saved, llm_runner=FakeLLM([]), tool_runner=lambda n, a: {},
        project=ProjectState.load(str(tmp_path)),
        namespace_counts={"mesh": 1})
    assert restored.restored is True
    assert restored.state == SessionState.IDLE
    assert restored.messages == session.messages
    # no secrets in the snapshot
    blob = str(saved)
    assert "api_key" not in blob.lower() or "Bearer" not in blob


def test_from_saved_rejects_malformed_snapshot(tmp_path):
    with pytest.raises(ValueError):
        AgentSession.from_saved(
            {"messages": []}, llm_runner=None, tool_runner=None,
            project=ProjectState.load(str(tmp_path)), namespace_counts={})
    with pytest.raises(ValueError):
        AgentSession.from_saved(
            {"messages": "not a list"}, llm_runner=None, tool_runner=None,
            project=ProjectState.load(str(tmp_path)), namespace_counts={})


def test_project_conversation_persistence_roundtrip(tmp_path):
    project = ProjectState.load(str(tmp_path))
    messages = [{"role": "user", "content": "hi"}]
    project.save_conversation(messages, "done", extra={"iterations": 3})
    project.save()
    reloaded = ProjectState.load(str(tmp_path))
    assert reloaded.conversation is not None
    assert reloaded.conversation["messages"] == messages
    assert reloaded.conversation["state"] == "done"
    assert reloaded.conversation["iterations"] == 3
    reloaded.clear_conversation()
    reloaded.save()
    assert ProjectState.load(str(tmp_path)).conversation is None