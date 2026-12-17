"""Tests for the AgentSession state machine using fake runners.

No Blender, no network: the session is driven manually with scripted
completions, exercising the full milestone-shaped conversation.
"""

import pytest

from blender_artisan.agent.session import AgentSession, SessionConfig, SessionState
from blender_artisan.core.project import ProjectState
from blender_artisan.llm.parsing import Completion, ToolCall


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.inflight = None
        self.cancelled = False

    def submit(self, request):
        self.inflight = request
        self.requests.append(request)

    def poll(self):
        if self.inflight is None:
            return None
        request = self.inflight
        self.inflight = None
        if not self.script:
            return {"status": "error", "error": {"code": "E_LLM", "message": "script empty"}}
        item = self.script.pop(0)
        if callable(item):
            item = item(request)
        if isinstance(item, Exception):
            return {"status": "error", "error": {"code": "E_LLM_TRANSPORT", "message": str(item)}}
        return {"status": "done", "completion": item}

    def cancel(self):
        self.cancelled = True
        self.inflight = None


def call(name, arguments, cid="c1"):
    return Completion(content=None, tool_calls=[ToolCall(id=cid, name=name, arguments=arguments)])


def text(content):
    return Completion(content=content, tool_calls=[])


def make_session(script, tools=None, tmp_path=None, config=None, vision=False,
                 destructive_check=None):
    project = ProjectState.load(str(tmp_path or "/tmp/artisan_test_session"))
    tool_calls_seen = []

    def tool_runner(name, args):
        tool_calls_seen.append((name, args))
        if tools and name in tools:
            return tools[name](args)
        return {"result": {"ok": True, "operation": name, "data": {}}, "images": []}

    session = AgentSession(
        llm_runner=FakeLLM(script),
        tool_runner=tool_runner,
        project=project,
        namespace_counts={"mesh": 5, "sculpt": 2},
        config=config or SessionConfig(max_iterations=20, max_tool_calls=50),
        vision=vision,
        destructive_check=destructive_check,
    )
    return session, tool_calls_seen


def drain(session, max_steps=200):
    steps = 0
    while session.state not in (SessionState.DONE, SessionState.FAILED,
                                SessionState.CANCELLED) and steps < max_steps:
        session.step()
        steps += 1
        if session.state == SessionState.AWAITING_APPROVAL:
            break
    return session.state


# -- happy path -------------------------------------------------------------------

def test_full_discover_execute_finish_flow(tmp_path):
    script = [
        call("discover", {"namespace": "mesh"}),
        call("describe", {"operation": "mesh.create_organic"}),
        call("execute", {"operation": "mesh.create_organic",
                         "parameters": {"seed": 1}}),
        call("inspect", {}),
        call("finish", {"success": True, "summary": "Blob created"}),
    ]
    session, seen = make_session(script, tmp_path=tmp_path)
    session.submit_task("Create a blob")
    assert drain(session) == SessionState.DONE
    assert session.result_summary == "Blob created"
    assert [name for name, _ in seen] == ["discover", "describe", "execute", "inspect"]
    # system prompt mentions namespaces but not full schemas
    system = session.messages[0]["content"]
    assert "mesh(5)" in system
    assert "parameters" not in system
    # every tool result was appended as a tool message
    tool_msgs = [m for m in session.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 4
    assert all(m["content"] for m in tool_msgs)


def test_finish_not_required_tool_failure_flow(tmp_path):
    script = [
        call("execute", {"operation": "nope.missing", "parameters": {}}),
        call("finish", {"success": False, "summary": "Blocked"}),
    ]
    session, _ = make_session(script, tools={
        "execute": lambda a: {"result": {"ok": False, "operation": a["operation"],
                                         "error": {"code": "E_UNKNOWN_OPERATION",
                                                   "message": "nope"}}, "images": []},
    }, tmp_path=tmp_path)
    session.submit_task("t")
    assert drain(session) == SessionState.DONE


# -- approval gating ------------------------------------------------------------------

def test_destructive_operation_requires_approval(tmp_path):
    script = [
        call("execute", {"operation": "mesh.delete", "parameters": {"object": "Blob"}}),
        call("finish", {"success": True, "summary": "done"}),
    ]
    session, seen = make_session(
        script, tmp_path=tmp_path,
        destructive_check=lambda name, args: name == "execute")
    session.submit_task("t")
    drain(session)
    assert session.state == SessionState.AWAITING_APPROVAL
    assert session.pending.name == "execute"
    session.reject("not today")
    # rejection fed back to the model as an error result
    tool_msgs = [m for m in session.messages if m["role"] == "tool"]
    assert "E_REJECTED" in tool_msgs[0]["content"]
    drain(session)
    assert session.state == SessionState.DONE


def test_approval_then_execute(tmp_path):
    script = [
        call("execute", {"operation": "mesh.delete", "parameters": {}}),
        call("finish", {"success": True, "summary": "done"}),
    ]
    session, seen = make_session(
        script, tmp_path=tmp_path,
        destructive_check=lambda name, args: name == "execute")
    session.submit_task("t")
    drain(session)
    assert session.state == SessionState.AWAITING_APPROVAL
    session.approve()
    drain(session)
    assert session.state == SessionState.DONE
    assert ("execute", {"operation": "mesh.delete", "parameters": {}}) in seen


# -- recovery and honesty -----------------------------------------------------------------

def test_transport_error_retried_then_fails(tmp_path):
    script = [
        RuntimeError("connection refused"),
        RuntimeError("connection refused"),
        RuntimeError("connection refused"),
    ]
    session, _ = make_session(script, tmp_path=tmp_path)
    session.submit_task("t")
    assert drain(session) == SessionState.FAILED
    assert "Inference failed" in (session.result_summary or "")


def test_transport_error_recovered_on_retry(tmp_path):
    script = [
        RuntimeError("blip"),
        call("finish", {"success": True, "summary": "ok"}),
    ]
    session, _ = make_session(script, tmp_path=tmp_path)
    session.submit_task("t")
    assert drain(session) == SessionState.DONE


def test_vision_disabled_withholds_images(tmp_path):
    script = [
        call("evaluate", {"target": "Blob", "kind": "renders"}),
        call("finish", {"success": True, "summary": "ok"}),
    ]
    session, _ = make_session(
        script, vision=False,
        tools={"evaluate": lambda a: {
            "result": {"ok": True, "operation": "evaluate",
                       "data": {"renders": [{"view": "front", "path": "/tmp/f.png"}],
                                "vision_evaluation": False}},
            "images": ["data:image/png;base64,AAAA"]}},
        tmp_path=tmp_path)
    session.submit_task("t")
    drain(session)
    tool_msgs = [m for m in session.messages if m["role"] == "tool"]
    assert "images_withheld" in tool_msgs[0]["content"]
    assert "not sent to the model" in tool_msgs[0]["content"]


def test_vision_enabled_attaches_images(tmp_path):
    script = [
        call("evaluate", {"target": "Blob", "kind": "renders"}),
        call("finish", {"success": True, "summary": "ok"}),
    ]
    session, _ = make_session(
        script, vision=True,
        config=SessionConfig(attach_images=True),
        tools={"evaluate": lambda a: {
            "result": {"ok": True, "operation": "evaluate", "data": {}},
            "images": ["data:image/png;base64,AAAA"]}},
        tmp_path=tmp_path)
    session.submit_task("t")
    drain(session)
    tool_msgs = [m for m in session.messages if m["role"] == "tool"]
    assert isinstance(tool_msgs[0]["content"], list)
    assert tool_msgs[0]["content"][1]["type"] == "image_url"


# -- budgets, cancellation, compaction, unknown tools -----------------------------------

def test_unknown_tool_reported_not_fatal(tmp_path):
    script = [
        call("teleport", {}),
        call("finish", {"success": True, "summary": "ok"}),
    ]
    session, _ = make_session(script, tmp_path=tmp_path)
    session.submit_task("t")
    assert drain(session) == SessionState.DONE
    tool_msgs = [m for m in session.messages if m["role"] == "tool"]
    assert "E_UNKNOWN_TOOL" in tool_msgs[0]["content"]


def test_iteration_budget(tmp_path):
    # infinite discover loop
    session, _ = make_session(
        [call("discover", {})] * 100,
        config=SessionConfig(max_iterations=3, max_tool_calls=50), tmp_path=tmp_path)
    session.submit_task("t")
    assert drain(session) == SessionState.FAILED
    assert "budget" in (session.result_summary or "").lower()


def test_tool_budget(tmp_path):
    session, _ = make_session(
        [call("discover", {})] * 100,
        config=SessionConfig(max_iterations=100, max_tool_calls=4), tmp_path=tmp_path)
    session.submit_task("t")
    assert drain(session) == SessionState.FAILED


def test_cancel(tmp_path):
    session, _ = make_session([call("discover", {})] * 5, tmp_path=tmp_path)
    session.submit_task("t")
    session.step()  # requesting...
    session.cancel()
    assert session.state == SessionState.CANCELLED
    assert session.llm.cancelled


def test_compaction_keeps_system_and_task(tmp_path):
    config = SessionConfig(max_iterations=100, max_tool_calls=200, max_messages=10)
    script = [call("discover", {})] * 30 + [call("finish", {"success": True, "summary": "ok"})]
    session, _ = make_session(script, config=config, tmp_path=tmp_path)
    session.submit_task("Important task")
    drain(session)
    assert session.compacted
    assert session.messages[0]["role"] == "system"
    assert session.messages[1]["content"] == "Important task"
    assert len(session.messages) <= 10 + 2  # system + task + compaction note + window
    assert any("compacted" in str(m.get("content", "")) for m in session.messages)


def test_prose_without_tools_nudged_once(tmp_path):
    script = [
        text("I will build a blob."),
        text("Still thinking..."),
    ]
    session, _ = make_session(script, tmp_path=tmp_path)
    session.submit_task("t")
    # M3.1 §7: the nudge fires once; a second consecutive prose turn is a
    # reasoning-only stall and terminates with a report (never a false DONE)
    assert drain(session) == SessionState.FAILED
    nudges = [m for m in session.messages
              if str(m.get("content", "")).startswith("Continue working:")]
    assert len(nudges) == 1
    assert session.termination_reason == "reasoning_stall"
    assert session.termination_report["reason"] == "reasoning_stall"


def test_prose_done_only_when_configured_allows_three(tmp_path):
    script = [
        text("I will build a blob."),
        text("Still thinking..."),
    ]
    session, _ = make_session(
        script, tmp_path=tmp_path,
        config=SessionConfig(max_iterations=20, max_tool_calls=50,
                             max_reasoning_only_turns=3))
    session.submit_task("t")
    assert drain(session) == SessionState.DONE
    assert session.termination_reason == "prose_without_finish"
    assert session.result_summary.startswith(
        "[ended without a finish call — not verified complete]")


def test_history_recorded_to_project(tmp_path):
    script = [
        call("execute", {"operation": "mesh.create_organic", "parameters": {"seed": 9}}),
        call("finish", {"success": True, "summary": "ok"}),
    ]
    session, _ = make_session(script, tmp_path=tmp_path)
    session.submit_task("t")
    drain(session)
    ops = [h.operation for h in session.project.history]
    assert "mesh.create_organic" in ops
    assert "finish" in ops