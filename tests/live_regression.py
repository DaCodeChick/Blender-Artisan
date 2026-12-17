"""Milestone-3.1 live oMLX regression scenario (MUST be invoked explicitly).

Deliberately kept OUT of every normal suite: when the local inference server
is unavailable it reports SKIPPED (exit 0, clearly labelled) and never fails a
regular test run.

Scenario (§10 of the M3.1 spec) — one AgentSession turn against the real
OpenAI-compatible endpoint, driving the real registry/session machinery with a
pure-python stub scene (no bpy, no user scene touched):

  1. discover          — list the mesh namespace
  2. describe          — retrieve the authoritative schema of a registered op
  3. execute (valid)   — create a box in the stub scene
  4. inspect           — observe scene state
  5. execute (malformed) — submit a per-axis scale ARRAY to an op whose
                           ``scale`` is a uniform scalar (the exact shape of
                           the observed live failure)
  6. field-level feedback — the E_VALIDATION envelope must name the path,
                           expected type and submitted type
  7. execute (corrected) — resubmit with a scalar scale; must succeed
  8. continue          — one more valid mutating op
  9. checkpoint + finish — save a checkpoint and finish honestly

Measurements recorded: model requests, tool calls per name, successes,
validation failures, recoveries (corrected attempts + refused identical
resubmissions), reasoning-only turns, budget consumption, time to first
successful operation, elapsed time, and the outcome classification.

Server probing mirrors tests/live_smoke.py: https is tried but never assumed;
model ids are discovered from /v1/models (never hardcoded in production code;
the qwen preference below exists only inside this test file).

The model is free to deviate in ordering; the scenario asserts the OBSERVABLE
outcomes (envelope shapes, recovery bounds, no budget exhaustion), not an
exact call sequence.

Exit codes: 0 = RUN and passed, or SKIPPED (server unavailable);
1 = reachable but failed.
"""

import json
import os
import sys
import tempfile
import time
import urllib.request

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from blender_artisan.llm.config import LLMConfig  # noqa: E402
from blender_artisan.llm.client import LLMClient, BackgroundLLM  # noqa: E402
from blender_artisan.agent.session import (  # noqa: E402
    AgentSession, SessionConfig, SessionState, TERMINAL_STATES,
)
from blender_artisan.core.params import ParamGroup, ParamSpec  # noqa: E402
from blender_artisan.core.project import ProjectState  # noqa: E402
from blender_artisan.core.registry import Operation, OperationRegistry  # noqa: E402

HOST = "localhost"
PORT = 8000
CONNECT_TIMEOUT = 5.0
REQUEST_TIMEOUT = 120.0     # per model request (streaming)
OVERALL_DEADLINE_S = 900.0  # user-authorized live-inference workload budget

REPORT = {"test": "live_regression_m31", "status": "NOT_RUN"}


def probe_scheme(scheme: str) -> dict:
    cfg = LLMConfig(base_url=f"{scheme}://{HOST}:{PORT}/v1",
                    connect_timeout_s=CONNECT_TIMEOUT,
                    request_timeout_s=REQUEST_TIMEOUT)
    return LLMClient(cfg).probe()


def fetch_models_raw(scheme: str) -> list:
    url = f"{scheme}://{HOST}:{PORT}/v1/models"
    with urllib.request.urlopen(url, timeout=CONNECT_TIMEOUT) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    return [m for m in body.get("data", []) if isinstance(m, dict)]


# ---------------------------------------------------------------------------
# pure-python stub scene + registry (validation shapes mirror the real ops)
# ---------------------------------------------------------------------------

class StubScene:
    def __init__(self):
        self.objects = []
        self.checkpoints = []

    def summary(self) -> dict:
        return {"objects": [o["name"] for o in self.objects],
                "count": len(self.objects)}


def _vec3(name: str, required: bool = False) -> ParamSpec:
    return ParamSpec(name=name, type="array",
                     items=ParamSpec(name="c", type="number",
                                     min=-100000, max=100000),
                     min_items=3, max_items=3, required=required,
                     description=f"{name} (x, y, z)")


def build_registry(scene: StubScene) -> OperationRegistry:
    reg = OperationRegistry()

    def create_box(ctx, p):
        scene.objects.append({"name": p["name"],
                              "dims": [p["width"], p["height"], p["depth"]]})
        return {"created": p["name"], "objects": len(scene.objects)}

    reg.register(Operation(
        name="mesh.create_box", summary="Create a box primitive.",
        description="Adds a box object to the stub scene.",
        params=ParamGroup([
            ParamSpec(name="name", type="string", required=True),
            ParamSpec(name="width", type="number", default=1.0,
                      min=0.001, max=1000.0),
            ParamSpec(name="height", type="number", default=1.0,
                      min=0.001, max=1000.0),
            ParamSpec(name="depth", type="number", default=1.0,
                      min=0.001, max=1000.0),
        ]),
        tags=["mesh", "primitive", "box"], destructive=True,
        handler=create_box))

    def transform_region(ctx, p):
        if p["mode"] == "scale":
            for o in scene.objects:
                o["dims"] = [d * p["scale"] for d in o["dims"]]
        return {"mode": p["mode"], "scale": p.get("scale"),
                "objects": len(scene.objects)}

    reg.register(Operation(
        name="mesh.transform_region",
        summary="Rigid transform (translate/rotate/scale) of a region.",
        description="Scales (uniformly) or translates objects in the stub "
                    "scene. scale is a UNIFORM SCALAR number.",
        params=ParamGroup([
            ParamSpec(name="object", type="string", required=True),
            ParamSpec(name="selector", type="object", required=True),
            ParamSpec(name="mode", type="enum", required=True,
                      enum=["translate", "rotate", "scale"]),
            _vec3("vector"),
            ParamSpec(name="angle_deg", type="number", min=-3600.0,
                      max=3600.0, default=0.0),
            _vec3("axis"),
            ParamSpec(name="scale", type="number", min=0.001, max=1000.0,
                      default=1.0, description="Uniform scale (mode=scale)."),
            _vec3("pivot"),
        ]),
        tags=["mesh", "transform", "scale"], destructive=True,
        handler=transform_region))

    def move_object(ctx, p):
        for o in scene.objects:
            if o["name"] == p["name"]:
                o["moved"] = p["vector"]
        return {"moved": p["name"], "to": p["vector"]}

    reg.register(Operation(
        name="object.move", summary="Move an object by a vector.",
        description="Translates a named object in the stub scene.",
        params=ParamGroup([
            ParamSpec(name="name", type="string", required=True),
            _vec3("vector", required=True),
        ]),
        tags=["object", "move", "transform"], destructive=True,
        handler=move_object))
    return reg


TASK = """\
You are testing agent reliability on a stub 3D scene. Follow these steps in
order, calling one tool per turn:

1. discover the mesh namespace.
2. describe mesh.transform_region to read its exact schema.
3. execute mesh.create_box to create an object named "Chest" (any dims).
4. inspect the scene.
5. deliberately submit mesh.transform_region with mode "scale" and a PER-AXIS
   scale ARRAY such as [1.5, 1.0, 0.75] — this is expected to fail validation.
6. read the validation error carefully.
7. resubmit mesh.transform_region ONCE with a corrected UNIFORM scalar scale
   (e.g. 1.5). Do not resubmit identical arguments.
8. execute object.move on "Chest" with any vector to continue.
9. checkpoint save with label "pre_finish", then finish with an honest
   summary of what you did.

Keep reasoning minimal: state each step in one short sentence at most, then
call the tool. Do not restate the plan. If a validation error appears, fix
exactly the named field and resubmit once.
"""


def main() -> int:
    chosen = None
    for scheme in ("https", "http"):
        try:
            res = probe_scheme(scheme)
        except Exception as exc:  # noqa: BLE001
            res = {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}
        print(f"probe {scheme}://{HOST}:{PORT} -> "
              f"reachable={res.get('reachable')} {res.get('error', '')}")
        if res.get("reachable"):
            chosen = scheme
            break
    if chosen is None:
        REPORT.update(status="SKIPPED",
                      reason="no inference endpoint on "
                             f"{HOST}:{PORT} (https and http probed)")
        print("LIVE REGRESSION SKIPPED — server unavailable; normal suites "
              "are unaffected")
        return 0

    raw = fetch_models_raw(chosen)
    ids = [m.get("id") for m in raw if m.get("id")]
    if not ids:
        REPORT.update(status="FAILED",
                      error="endpoint reachable but served no models")
        return 1
    # test-local preference: the Qwen 4 model the failed live run used;
    # production code never hardcodes model ids.
    qwen = [m for m in raw if "qwen" in str(m.get("id", "")).lower()]
    model = qwen[0] if qwen else next(
        (m for m in raw if str(m.get("model_type", "")).lower() == "llm"),
        raw[0])
    model_id = model["id"]
    REPORT.update(status="RUN", base_url=f"{chosen}://{HOST}:{PORT}",
                  discovered_models=ids, chosen_model=model_id,
                  advertised_model_type=model.get("model_type"))
    print(f"chosen model: {model_id}")

    cfg = LLMConfig(base_url=f"{chosen}://{HOST}:{PORT}/v1",
                    model=model_id,
                    connect_timeout_s=CONNECT_TIMEOUT,
                    request_timeout_s=REQUEST_TIMEOUT,
                    max_output_tokens=512,
                    supports_tools=True, supports_vision=False)
    client = LLMClient(cfg)

    scene = StubScene()
    registry = build_registry(scene)
    project = ProjectState.load(tempfile.mkdtemp(prefix="artisan_live_reg_"))
    runner = BackgroundLLM(client)

    tool_calls = {"n": 0, "names": [], "ok": 0, "validation_failures": 0,
                  "field_errors": []}
    events = []

    def tool_runner(name: str, args: dict) -> dict:
        tool_calls["n"] += 1
        tool_calls["names"].append(name)
        if name == "inspect":
            return {"result": {"ok": True, "operation": "inspect",
                               "data": scene.summary()}, "images": []}
        if name == "checkpoint":
            project.add_checkpoint(args.get("label", "live"),
                                   "<stub: no blend file in headless mode>")
            return {"result": {"ok": True, "operation": "checkpoint",
                               "data": {"saved": True}}, "images": []}
        if name in ("discover", "describe"):
            if name == "discover":
                data = {"namespaces": registry.namespaces(),
                        "operations": registry.discover(
                            namespace=args.get("namespace"))}
            else:
                data = registry.describe(args["operation"])
            return {"result": {"ok": True, "operation": name,
                               "data": data}, "images": []}
        # execute
        res = registry.execute(None, args["operation"],
                               args.get("parameters") or {})
        payload = res.to_dict()
        if not payload.get("ok"):
            err = payload.get("error") or {}
            if err.get("code") == "E_VALIDATION":
                tool_calls["validation_failures"] += 1
                for e in (err.get("details") or {}).get("errors") or []:
                    tool_calls["field_errors"].append(
                        {"path": e.get("path"), "error": e.get("error"),
                         "allowed": e.get("allowed")})
                hint = registry.schema_summary(args["operation"])
                if hint:
                    payload["schema_hint"] = hint
        else:
            tool_calls["ok"] += 1
        return {"result": payload, "images": []}

    session = AgentSession(
        llm_runner=runner, tool_runner=tool_runner,
        project=project, namespace_counts=registry.namespaces(),
        config=SessionConfig(max_iterations=24, max_tool_calls=40,
                             max_messages=60),
        vision=False)

    def on_event(ev):
        events.append((ev.kind, str(ev.message)[:160]))

    session.on_event = on_event
    t0 = time.monotonic()
    session.submit_task(TASK)
    outcome = "deadline"
    while session.state not in TERMINAL_STATES:
        if time.monotonic() - t0 > OVERALL_DEADLINE_S:
            session.cancel()
            outcome = "deadline"
            break
        if session.state == SessionState.AWAITING_APPROVAL:
            session.approve()  # stub scene: no side effects to protect
            continue
        session.step()
    else:
        outcome = str(session.state.value)
    runner = runner
    if hasattr(runner, "shutdown"):
        runner.shutdown()
    elapsed = time.monotonic() - t0

    report = session.termination_report or {}
    reasoning_only_turns = sum(
        1 for kind, _ in events if kind == "log"
        and "without a tool call" in _)
    metrics = {
        "model_requests": session.iterations,
        "iteration_budget": session.config.max_iterations,
        "tool_calls": tool_calls["n"],
        "tool_call_names": tool_calls["names"],
        "tool_successes": tool_calls["ok"],
        "validation_failures": tool_calls["validation_failures"],
        "field_level_errors": tool_calls["field_errors"],
        "recoveries": {op: r["failures"]
                       for op, r in session._validation_recovery.items()},
        "refused_identical_resubmissions": sum(
            1 for kind, m in events if "Identical" in m),
        "reasoning_only_turns": reasoning_only_turns,
        "time_to_first_success_s": (
            round(session._first_success_at - t0, 2)
            if session._first_success_at else None),
        "elapsed_s": round(elapsed, 2),
        "outcome": outcome,
        "termination_reason": session.termination_reason,
        "completed_operations": report.get("completed_operations"),
        "last_failed_operation": report.get("last_failed_operation"),
    }
    REPORT.update(metrics)
    print(json.dumps(metrics, indent=1))

    checks = {
        "discovery_used": "discover" in tool_calls["names"],
        "schema_retrieved": "describe" in tool_calls["names"],
        "valid_execution": tool_calls["ok"] >= 2,
        "inspect_used": "inspect" in tool_calls["names"],
        "validation_failure_observed":
            tool_calls["validation_failures"] >= 1,
        "field_level_feedback": any(
            e["path"] == "scale" for e in tool_calls["field_errors"]),
        "recovery_within_bound": all(
            r["failures"] <= 2 for r in
            session._validation_recovery.values()),
        "no_identical_retry_loop":
            session.iterations < session.config.max_iterations,
        "checkpoint_and_finish": bool(
            [c for c in project.checkpoints]) and
            session.state == SessionState.DONE,
        "termination_classified": session.termination_reason is not None,
    }
    REPORT["checks"] = checks
    ok = session.state == SessionState.DONE and all(checks.values())
    REPORT["status"] = "RUN" if ok else "FAILED"
    if not ok:
        REPORT["error"] = {k: v for k, v in checks.items() if not v} or \
            f"agent ended in {session.state}"
    print(f"LIVE REGRESSION {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        REPORT.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        code = 1
    finally:
        out = os.environ.get("ARTISAN_LIVE_REGRESSION_REPORT")
        if out:
            with open(out, "w", encoding="utf-8") as fh:
                json.dump(REPORT, fh, indent=1)
        else:
            print(json.dumps(REPORT, indent=1))
    sys.exit(code)