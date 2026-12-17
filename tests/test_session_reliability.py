"""Milestone 3.1 reliability regression tests (deterministic, scripted).

Covers §3-§11 of the M3.1 spec without any live model: schema caching and
invalidation, field-level validation diagnostics, validation nonmutation,
bounded recovery (single corrected attempt, identical-resubmission refusal,
exhaustion), reasoning-only stall bounding, budget exhaustion with a
truthful partial-progress report, budget warnings, cancellation during
recovery, tool-result capping, and session persistence of the new state.

The scripted sequences reproduce the observed live failure pattern
(guess-parameter -> E_VALIDATION -> resubmit -> budget burn) deterministically.
"""

import json

import pytest

from blender_artisan.agent.schema_cache import SchemaCache
from blender_artisan.agent.session import (
    AgentSession, SessionConfig, SessionState, TERMINATION_BUDGET,
    TERMINATION_STALL, TERMINATION_USER,
)
from blender_artisan.core.params import ParamSpec
from blender_artisan.core.project import ProjectState
from blender_artisan.core.registry import Operation, OperationRegistry
from blender_artisan.llm.parsing import Completion, ToolCall


# ---------------------------------------------------------------------------
# helpers (mirrors of tests/test_session.py fakes, kept local on purpose)
# ---------------------------------------------------------------------------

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
        self.inflight = None
        if not self.script:
            return {"status": "error",
                    "error": {"code": "E_LLM", "message": "script empty"}}
        item = self.script.pop(0)
        return {"status": "done", "completion": item}

    def cancel(self):
        self.cancelled = True
        self.inflight = None


def call(name, arguments, cid="c1"):
    return Completion(content=None,
                      tool_calls=[ToolCall(id=cid, name=name, arguments=arguments)])


def text(content):
    return Completion(content=content, tool_calls=[])


def validation_error(op="mesh.transform_region", paths=("scale",),
                     message="Parameter validation failed"):
    return {"ok": False, "operation": op,
            "error": {"code": "E_VALIDATION", "message": message,
                      "details": {"phase": "validation", "executed": False,
                                  "operation": op,
                                  "errors": [{"path": p,
                                              "error": "expected number, got array",
                                              "hint": None} for p in paths]}}}


def make_session(script, tools=None, tmp_path=None, config=None, events=None):
    project = ProjectState.load(str(tmp_path or "/tmp/artisan_test_reliability"))
    seen = []

    def tool_runner(name, args):
        seen.append((name, json.dumps(args, sort_keys=True)))
        if tools and name in tools:
            return tools[name](args)
        return {"result": {"ok": True, "operation": name, "data": {}},
                "images": []}

    session = AgentSession(
        llm_runner=FakeLLM(script), tool_runner=tool_runner,
        project=project, namespace_counts={"mesh": 9},
        config=config or SessionConfig(max_iterations=20, max_tool_calls=50))
    if events is not None:
        session.on_event = lambda ev: events.append((ev.kind, ev.message))
    return session, seen


def drain(session, max_steps=400):
    steps = 0
    while session.state not in (SessionState.DONE, SessionState.FAILED,
                                SessionState.CANCELLED) and steps < max_steps:
        session.step()
        steps += 1
    return session.state


# ---------------------------------------------------------------------------
# §3 schema cache
# ---------------------------------------------------------------------------

def _registry():
    reg = OperationRegistry()
    reg.register(Operation(
        name="mesh.demo", summary="demo op", description="demo",
        params=_params(), handler=lambda ctx, p: {"ok": True, **p}))
    return reg


def _params():
    from blender_artisan.core.params import ParamGroup
    return ParamGroup([
        ParamSpec(name="object", type="string", required=True),
        ParamSpec(name="mode", type="enum",
                  enum=["translate", "rotate", "scale"], required=True),
        ParamSpec(name="scale", type="number", min=0.001, max=1000.0,
                  default=1.0),
    ])


def test_schema_cache_hit_and_revision_invalidation():
    reg = _registry()
    cache = SchemaCache(reg)
    schema, cached = cache.get("mesh.demo")
    assert not cached and schema["name"] == "mesh.demo"
    _schema, cached = cache.get("mesh.demo")
    assert cached and cache.stats()["hits"] == 1
    rev = reg.revision
    reg.register(Operation(name="mesh.demo2", summary="x", description="x",
                           params=_params(), handler=lambda c, p: {}))
    assert reg.revision != rev
    _schema, cached = cache.get("mesh.demo")
    assert not cached  # registry changed -> cached schema invalidated


# ---------------------------------------------------------------------------
# §4 validation diagnostics + nonmutation
# ---------------------------------------------------------------------------

def test_validation_envelope_is_field_level_and_marked_rejected():
    reg = _registry()
    result = reg.execute(None, "mesh.demo", {
        "mode": "wiggle",          # invalid enum
        "scale": [1.0, 1.0, 1.0],  # wrong type
        "extra": 1,                # unknown parameter
        # "object" missing -> required
    })
    assert not result.ok
    err = result.to_dict()["error"]
    assert err["code"] == "E_VALIDATION"
    details = err["details"]
    assert details["phase"] == "validation"
    assert details["executed"] is False
    assert details["operation"] == "mesh.demo"
    paths = {e["path"]: e for e in details["errors"]}
    assert "mode" in paths and paths["mode"].get("allowed") == \
        ["translate", "rotate", "scale"]
    assert "scale" in paths
    assert "object" in paths and "missing required" in paths["object"]["error"]
    assert "extra" in paths and paths["extra"].get("hint")


def test_schema_summary_lists_required_and_enum():
    reg = _registry()
    summary = reg.schema_summary("mesh.demo")
    names = {p["name"] for p in summary["required"]}
    assert names == {"object", "mode"}
    mode = next(p for p in summary["required"] if p["name"] == "mode")
    assert mode["enum"] == ["translate", "rotate", "scale"]
    assert reg.schema_summary("mesh.nope") is None


def test_validation_failure_does_not_mutate(tmp_path):
    state = {"hits": 0}

    def handler(ctx, params):
        state["hits"] += 1
        return {"moved": True}

    reg = OperationRegistry()
    reg.register(Operation(name="mesh.touch", summary="s", description="s",
                           params=_params(), handler=handler))
    bad = reg.execute(None, "mesh.touch", {"mode": "scale",
                                           "scale": "nope"})
    assert not bad.ok
    assert state["hits"] == 0  # rejected before the handler ran
    good = reg.execute(None, "mesh.touch", {"object": "A", "mode": "scale"})
    assert good.ok and state["hits"] == 1


# ---------------------------------------------------------------------------
# §5 bounded recovery
# ---------------------------------------------------------------------------

def test_recovery_arms_once_and_identical_resubmission_refused(tmp_path):
    bad_params = {"object": "Box", "mode": "scale", "scale": [1.5, 1.0, 0.75]}
    good_params = {"object": "Box", "mode": "scale", "scale": 1.5,
                   "pivot": [0, 0, 0]}
    calls = {"n": 0}

    def tools(args):
        calls["n"] += 1
        if args.get("parameters") == bad_params:
            return {"result": validation_error()}
        return {"result": {"ok": True, "operation": args["operation"],
                           "data": {"fixed": True}}, "images": []}

    events = []
    script = [
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": bad_params}),
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": bad_params}),   # identical resubmit
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": good_params}),  # one corrected attempt
        call("finish", {"success": True, "summary": "done"}),
    ]
    session, seen = make_session(script, tools={"execute": tools},
                                 tmp_path=tmp_path, events=events)
    session.submit_task("chest body resize")
    assert drain(session) == SessionState.DONE
    # identical resubmission never reached the tool runner
    assert seen.count(("execute", json.dumps(
        {"operation": "mesh.transform_region", "parameters": bad_params},
        sort_keys=True))) == 1
    refused = [m for kind, m in events if "Identical" in m]
    assert refused
    armed = [m for kind, m in events if "recovery armed" in m]
    assert armed
    # the corrected attempt executed and the session finished
    ok_ops = [r.operation for r in session.project.history if r.ok]
    assert "mesh.transform_region" in ok_ops
    assert session.termination_reason == "completed"


def test_recovery_exhausted_after_second_validation_failure(tmp_path):
    p1 = {"object": "Box", "mode": "scale", "scale": [1, 1, 1]}
    p2 = {"object": "Box", "mode": "scale", "scale": 2.0, "oops": 1}

    def tools(args):
        return {"result": validation_error()}

    events = []
    script = [
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": p1}),
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": p2}),
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": p2}),
        call("finish", {"success": False, "summary": "blocked"}),
    ]
    session, seen = make_session(script, tools={"execute": tools},
                                 tmp_path=tmp_path, events=events)
    session.submit_task("t")
    drain(session)
    exhausted = [m for kind, m in events if "recovery exhausted" in m]
    assert exhausted
    assert session._validation_recovery["mesh.transform_region"]["exhausted"]


def test_cancel_during_recovery_is_user_stopped(tmp_path):
    def tools(args):
        return {"result": validation_error()}

    script = [call("execute", {"operation": "mesh.transform_region",
                               "parameters": {"mode": "scale",
                                              "scale": [1, 2, 3]}})]
    session, _ = make_session(script, tools={"execute": tools},
                              tmp_path=tmp_path)
    session.submit_task("t")
    # run one tool turn so recovery is armed, then cancel
    session.step()          # request -> completion with tool call
    session.step()          # dispatch tool -> validation failure armed
    assert session._validation_recovery
    session.cancel()
    assert session.state == SessionState.CANCELLED
    assert session.termination_reason == TERMINATION_USER


# ---------------------------------------------------------------------------
# §7 reasoning-only stall + §8 exhaustion report
# ---------------------------------------------------------------------------

def test_repeated_reasoning_only_turns_stop_with_report(tmp_path):
    events = []
    script = [text("let me think..."), text("still thinking...")]
    session, seen = make_session(script, tmp_path=tmp_path, events=events)
    session.submit_task("t")
    assert drain(session) == SessionState.FAILED
    assert session.termination_reason == TERMINATION_STALL
    report = session.termination_report
    assert report["reason"] == TERMINATION_STALL
    assert report["iterations_used"] <= report["iteration_budget"]
    assert "suggested_next_action" in report
    assert not seen  # no tool ever ran: nothing was claimed as progress


def test_budget_exhaustion_produces_partial_progress_report(tmp_path):
    def tools(args):
        return {"result": {"ok": True, "operation": args["operation"],
                           "data": {"built": 1}}, "images": []}

    script = [call("execute", {"operation": "mesh.loft",
                               "parameters": {"i": 1}})] * 12
    session, seen = make_session(
        script, tools={"execute": tools}, tmp_path=tmp_path,
        config=SessionConfig(max_iterations=4, max_tool_calls=50))
    session.submit_task("t")
    assert drain(session) == SessionState.FAILED
    report = session.termination_report
    assert report["reason"] == TERMINATION_BUDGET
    assert report["iterations_used"] == 4
    assert "mesh.loft" in report["completed_operations"]
    assert report["last_successful_operation"] == "mesh.loft"
    assert session.result_summary.startswith("Task stopped: budget_exhausted")


def test_budget_warning_injected_once(tmp_path):
    script = [call("execute", {"operation": "mesh.loft",
                               "parameters": {"i": 1}}),
              call("finish", {"success": True, "summary": "ok"})]
    session, _ = make_session(
        script, tmp_path=tmp_path,
        config=SessionConfig(max_iterations=3, max_tool_calls=10,
                             budget_warning_at=2))
    session.submit_task("t")
    drain(session)
    notices = [m for m in session.messages
               if "[Budget policy]" in str(m.get("content", ""))]
    assert len(notices) == 1


def test_tool_result_cap_truncates_model_facing_message(tmp_path):
    big = {"blob": "x" * 5000}

    def tools(args):
        return {"result": {"ok": True, "operation": "inspect", "data": big},
                "images": []}

    script = [call("inspect", {}), call("finish", {"success": True,
                                                   "summary": "ok"})]
    session, _ = make_session(
        script, tools={"inspect": tools}, tmp_path=tmp_path,
        config=SessionConfig(max_iterations=10, max_tool_calls=10,
                             max_tool_result_chars=500))
    session.submit_task("t")
    drain(session)
    tool_msgs = [m for m in session.messages if m.get("role") == "tool"]
    assert tool_msgs
    content = tool_msgs[0]["content"]
    assert "truncated" in content
    assert "x" * 5000 not in content


# ---------------------------------------------------------------------------
# persistence of reliability state
# ---------------------------------------------------------------------------

def test_termination_state_persists_and_restores(tmp_path):
    script = [text("think"), text("think more")]
    session, _ = make_session(script, tmp_path=tmp_path)
    session.submit_task("t")
    drain(session)
    snapshot = session.to_dict()
    assert snapshot["termination_reason"] == TERMINATION_STALL
    restored = AgentSession.from_saved(
        snapshot, llm_runner=FakeLLM([]), tool_runner=lambda n, a: {},
        project=ProjectState.load(str(tmp_path)), namespace_counts={})
    assert restored.termination_reason == TERMINATION_STALL
    assert restored.termination_report["reason"] == TERMINATION_STALL
    assert restored.progress_events == session.progress_events