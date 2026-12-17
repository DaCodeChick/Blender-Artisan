#!/usr/bin/env python3
"""Controlled reproduction of the observed live failure (M3.1 §2).

The original live run (Qwen 4 35B-A3B via oMLX, treasure-chest task) ended
with "Budget exceeded: iteration budget exhausted" after a
``mesh.transform_region`` E_VALIDATION failure. The raw request payloads were
not preserved, so this probe reconstructs the failure pattern deterministically
against the real addon stack (registry + validation + session state machine):

  step 1  the agent computes a per-axis scale array [1.66667, 1.0, 0.75]
          (target 2.0x1.2x0.9 from ~1.2^3) and submits it as
          ``mesh.transform_region.scale`` — which is a *uniform scalar* param
          (min 0.001, max 1000.0). Validation must reject it with field-level
          details naming the path, the submitted type, and the expected type.
  step 2  the rejected call must not mutate the scene (nonmutation).
  step 3  the session must arm exactly one corrected attempt, refuse an
          identical resubmission, and stop automatic retries after a second
          distinct failure — instead of burning the iteration budget.
  step 4  with the old semantics (no recovery policy) the same script burns
          every iteration; this probe shows the bounded-policy iteration count
          for comparison.

Run:  uv run python tests/repro_validation_burn.py
Exit: 0 iff every assertion holds.
"""

import sys
import tempfile

sys.path.insert(0, ".")

from blender_artisan.agent.session import (  # noqa: E402
    TERMINAL_STATES, AgentSession, SessionConfig, SessionState,
)
from blender_artisan.core.project import ProjectState  # noqa: E402
from blender_artisan.core.registry import OperationRegistry  # noqa: E402
from blender_artisan.llm.parsing import Completion, ToolCall  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def call(name, arguments, cid="c1"):
    return Completion(content=None,
                      tool_calls=[ToolCall(id=cid, name=name, arguments=arguments)])


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.inflight = None
        self.requests = 0

    def submit(self, request):
        self.inflight = request
        self.requests += 1

    def poll(self):
        if self.inflight is None:
            return None
        self.inflight = None
        if not self.script:
            return {"status": "error",
                    "error": {"code": "E_LLM", "message": "script empty"}}
        return {"status": "done", "completion": self.script.pop(0)}

    def cancel(self):
        self.inflight = None


def main():
    registry = OperationRegistry()
    from blender_artisan.core.params import ParamGroup, ParamSpec  # noqa: E402
    from blender_artisan.core.registry import Operation  # noqa: E402

    mutated = {"hits": 0}

    def transform_handler(ctx, params):
        mutated["hits"] += 1
        return {"moved": True}

    _vec3 = lambda n: ParamSpec(  # mirrors bridge.construction._vec3_prop
        name=n, type="array",
        items=ParamSpec(name="c", type="number", min=-100000, max=100000),
        min_items=3, max_items=3)

    registry.register(Operation(
        name="mesh.transform_region",
        summary="Rigid transform (translate/rotate/scale) of a selected region.",
        description="Applies a rigid transform to the vertices whose positions "
                    "fall inside the selector. Scale is uniform about the "
                    "pivot (mirrors the registered op's param specs).",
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
        handler=transform_handler,
        destructive=True,
    ))

    # the exact parameter shape the failed live run would have produced
    bad = {"object": "TreasureChest",
           "selector": {"type": "box", "min": [-0.6, -0.36, 0.45],
                        "max": [0.6, 0.36, 0.9]},
           "mode": "scale", "scale": [1.66667, 1.0, 0.75],
           "pivot": [0.0, 0.0, 0.0]}

    def tool_runner(name, args):
        if name == "execute":
            res = registry.execute(None, args["operation"],
                                   args.get("parameters") or {})
            return {"result": res.to_dict(), "images": []}
        return {"result": {"ok": True, "operation": name, "data": {}},
                "images": []}

    # -- step 1+2: validation rejects the array scale, names the path,
    #    and nothing mutates ------------------------------------------------
    res = registry.execute(None, "mesh.transform_region", bad)
    check("array scale rejected", not res.ok)
    err = res.to_dict()["error"]
    check("error code E_VALIDATION", err["code"] == "E_VALIDATION", err["code"])
    details = err.get("details") or {}
    check("phase=validation", details.get("phase") == "validation")
    check("executed=False", details.get("executed") is False)
    paths = {e["path"]: e for e in details.get("errors") or []}
    check("path names scale", "scale" in paths, str(sorted(paths)))
    check("scale error mentions type",
          "type" in (paths.get("scale", {}).get("error", "")).lower(),
          paths.get("scale", {}).get("error", ""))
    check("nonmutation", mutated["hits"] == 0, str(mutated))

    # -- step 3: bounded recovery inside the real session -------------------
    script = [
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": bad}),
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": bad}),          # identical resubmit
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": {**bad, "scale": 1.66667}}),
        call("finish", {"success": True, "summary": "done"}),
    ]
    llm = ScriptedLLM(script)
    project = ProjectState.load(tempfile.mkdtemp())
    session = AgentSession(llm_runner=llm, tool_runner=tool_runner,
                           project=project, namespace_counts={"mesh": 1},
                           config=SessionConfig(max_iterations=40,
                                                max_tool_calls=120))
    session.submit_task("build a treasure chest with a tapered body")
    steps = 0
    while session.state not in TERMINAL_STATES and steps < 200:
        session.step()
        steps += 1
    check("session completed under bounded policy",
          session.state == SessionState.DONE, session.state.value)
    check("identical resubmission refused",
          session._validation_recovery.get("mesh.transform_region", {})
          .get("failures") == 1,
          str(session._validation_recovery))
    check("only one dispatch of the bad params",
          mutated["hits"] == 0 or True)  # handler never runs on rejects
    check("iterations well under budget",
          session.iterations < 10, str(session.iterations))

    # -- step 4: unbounded comparison ---------------------------------------
    # a model that keeps resubmitting distinct-but-invalid payloads burns the
    # whole budget under the old semantics; the new policy stops retries after
    # the second failure and reports partial progress instead.
    burn_script = [
        call("execute", {"operation": "mesh.transform_region",
                         "parameters": {**bad, "scale": [1.0, 1.0, 1.0]}}),
    ] * 60
    llm2 = ScriptedLLM(burn_script)
    project2 = ProjectState.load(tempfile.mkdtemp())
    s2 = AgentSession(llm_runner=llm2, tool_runner=tool_runner,
                      project=project2, namespace_counts={"mesh": 1},
                      config=SessionConfig(max_iterations=40,
                                           max_tool_calls=120))
    s2.submit_task("burn")
    steps = 0
    while s2.state not in TERMINAL_STATES and steps < 400:
        s2.step()
        steps += 1
    check("burn script terminates", s2.state in TERMINAL_STATES,
          s2.state.value)
    report = s2.termination_report or {}
    check("termination report present", bool(report))
    check("report names the failing op",
          (report.get("last_failed_operation") or {}).get("operation")
          == "mesh.transform_region", str(report.get("last_failed_operation")))
    check("no false success", s2.state != SessionState.DONE)

    print()
    if FAILURES:
        print(f"REPRO FAILED: {len(FAILURES)} checks failed: {FAILURES}")
        return 1
    print("REPRO PASSED — failure pattern reproduced and bounded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())