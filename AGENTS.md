# Blender Artisan — Agent Development Rules

These instructions apply to coding agents working anywhere in this repository. Follow them alongside the user's current instructions. Do not treat a successful command invocation as proof that Blender behavior is correct.

## 1. No blind retry loops

**A failed attempt must produce new evidence before another attempt is permitted.**

- Do not rerun an unchanged failing command hoping for a different outcome.
- Allow at most **two attempts to reproduce the same failure** without a written diagnosis. After the second, stop execution and report the evidence, likely failure boundary, and next discriminating test.
- A retry is justified only by a specific change in code, environment, test inputs, instrumentation, or a concrete transient-failure hypothesis. State what changed and what outcome would confirm or reject the hypothesis.
- Never increase timeouts merely to hide a hang. Increasing a timeout requires evidence that the operation is progressing and a documented expected duration.
- Do not silently cycle through speculative fixes. If two distinct fixes fail to change the observed behavior, stop, summarize, and request direction or propose one narrowly scoped diagnostic.
- Respect explicit user interruption immediately. Do not start another run after an interruption unless asked.

## 2. Debug by isolating the failure

Before modifying production code for a hang or repeated failure:

1. Identify the exact failing command, stage, and last successful event.
2. Separate application behavior from the test harness, process launcher, inference endpoint, and operating-system behavior.
3. Reproduce with the smallest relevant test or standalone probe; avoid the full suite during diagnosis.
4. Add timestamped, flushed logs at stage entry/exit, subprocess creation/exit, and important timer callbacks.
5. Record the hypothesis, evidence, and one test that distinguishes it from alternatives.
6. Fix the demonstrated cause, then run the isolated regression test; run broader suites only after it passes.

If the failure cannot be reproduced or diagnosed, say so. Never label a hypothesis a confirmed root cause without supporting evidence.

## 3. Strict time budgets, watchdogs, and cleanup

**Do not use 200–300-second timeouts for Blender GUI testing.** Long idle waits are failures, not debugging strategies. These limits apply to agent-invoked tests, scripts, subprocesses, polling loops, and GUI automation. A wrapper timeout must not silently override a stricter inner deadline.

| Scope | Maximum elapsed time | Required behavior |
|---|---:|---|
| No observable progress in an active GUI stage | **10 seconds** | Abort the stage, capture diagnostics, and investigate. A repeating heartbeat alone does **not** count as progress. |
| Individual GUI test stage | **30 seconds** | Hard fail; never silently extend or restart the stage. |
| Isolated GUI test process, including startup and shutdown | **60 seconds** | Parent-enforced wall-clock kill and cleanup. |
| Full GUI suite | **120 seconds total** | Parent-enforced hard deadline; identify and isolate the slow stage rather than raising the limit. |

- **These are ceilings, not targets.** Simple editor splits, placement checks, and timer callbacks should ordinarily complete within seconds. Use shorter limits where feasible.
- **No 200-, 240-, or 300-second `timeout`, `wait`, `communicate`, polling, or shell-wrapper values** for automated Blender GUI runs. Do not disguise them by nesting multiple shorter waits or automatic retries.
- **Never increase a timeout as a workaround for a hang.** If a genuinely long operation (for example, an intentionally expensive render or model inference) requires more time, treat it as a separately identified workload with explicit user approval for its deadline; do not apply that exception to GUI placement tests.
- Instrument stage entry/exit with monotonic timestamps, flushed output, and a measurable progress condition. A heartbeat establishes liveness only; it does not reset the 10-second no-progress deadline.
- On timeout, record the stage, last actual progress, last heartbeat, logs, process state, and any traceback. Terminate the child, then force-kill and reap it if necessary. Clean up temporary test profiles without touching the user's Blender session or projects.
- Each test must have explicit success, failure, and cleanup paths. An idle open Blender window is **not** a passing test.
- Do not launch overlapping GUI tests unless required by the test. **Do not automatically rerun a timed-out test**; first diagnose the failure with a smaller probe and a new hypothesis.
- If the full suite cannot finish within 120 seconds, stop and report the slow stage and evidence. Do not extend the suite to five minutes.

## 4. Blender-specific invariants

Target Blender 5.3.1 on Apple Silicon unless the task states otherwise. Verify version-dependent behavior against the running Blender build and, when necessary, the matching Blender source.

- Blender screen-area and region coordinates use a **bottom-left origin**; Y increases upward. Verify placement from settled area rectangles, not visual assumptions.
- `bpy.ops.screen.area_split` behavior must be checked empirically. In the investigated Blender 5.3.1 build, the new area takes the minority side: factor <= 0.5 yields left/bottom, factor > 0.5 yields right/top. Do not rely on the operator's `cursor` argument to select the side.
- Screen geometry can settle asynchronously. Newly created areas may initially report zero geometry. Use bounded main-thread polling and verify the final rectangles.
- `area_split` returning `FINISHED` does not by itself prove an area was created. Verify area identity/pointer changes and final geometry.
- `area_swap` swaps space data, not screen rectangles; do not use it as a geometric placement repair.
- `bpy.app.timers` callbacks must return a numeric delay to continue or `None` to unregister. Never return booleans as timer control values.
- Use Blender RNA collection methods (`.add()`, `.remove()`) for `CollectionProperty`; do not treat it as a Python list.
- Blender data operations must run on the main thread. Background workers may perform inference and queue events but must not access `bpy` data directly.
- Avoid risky file-load operations from timer callbacks when a fresh Blender process can test project reopen more faithfully.
- A headless test cannot establish that a GUI panel is visible or that an area is on the intended side. Use actual GUI tests for those claims.

These are observed constraints, not substitutes for checking behavior after Blender upgrades.

## 5. Test strategy and honest verification

- Start with the smallest relevant pure-Python test, then targeted headless Blender integration, then targeted GUI test. Run the complete suites once the fix is stable.
- Automated Blender verification must use isolated processes (`--background`, `--factory-startup`, isolated user configuration) unless the user explicitly authorizes testing against their active Blender session. Use isolated Blender user configurations for automated tests. Do not overwrite the user's preferences, startup file, active project, or live workspace.
- GUI tests must verify observable state (area geometry, displayed controls, events, process exit), not merely operator return codes or screenshot creation.
- Test runners must propagate assertion failures, Python exceptions, Blender draw exceptions, and subprocess nonzero exits to their final exit status.
- Distinguish scripted/mock OpenAI-compatible endpoint tests from live inference against oMLX, LM Studio, or another real model server.
- Never claim a test passed unless its result was actually observed in this run. Report exact commands, counts, and any skipped or untested paths.

## 6. Engineering scope

- Preserve Blender Artisan's Blender-native architecture: no MCP, no external agent orchestration, and no unnecessary dependencies.
- Keep the seven generic model-facing tools and hierarchical operation discovery unless the user explicitly authorizes an architectural change.
- Prefer narrow, reviewable fixes with regression tests over broad rewrites.
- Protect user scenes, unsaved changes, unrelated editor areas, and conversation/project history.
- Do not perform destructive operations on user data without authorization.

## 7. Required status report after a debugging session

Report concisely:

1. **Symptom:** what failed, with the exact stage or command.
2. **Evidence:** observed logs, return codes, timing, geometry, or source behavior.
3. **Root cause:** confirmed or explicitly still a hypothesis.
4. **Change:** files/behavior modified and why.
5. **Verification:** targeted tests, broader suites, and remaining limitations.
6. **Retry accounting:** number of reproduction attempts and why any retries were justified.

If blocked after two reproductions, stop and provide this report **before** further execution. Do not replace a diagnosis with “I'll try again.”

## 8. Progress and completion reporting hygiene

- Progress updates state what was completed, what is being investigated,
  what was verified, and what remains blocked — concisely, then act. Do not
  restate established safety rules in routine updates; complying with them
  does not require announcing them.
- Do not mention disabled, unavailable, irrelevant, or unused tools in
  routine progress updates or completion reports unless their status
  materially affects the task, the verification, or a requested audit.
  Report actual actions, results, failures, and relevant limitations.
- This is a reporting policy, not a prohibition on discussing tools: answer
  explicit questions about MCP or any other tool normally; report a blocker
  when an unavailable tool genuinely blocks the task; and never conceal real
  tool usage or security-relevant events — report those accurately.
- Completion reports distinguish actual actions from hypothetical avoidance:
  state what was done and how it was verified ("I did X, verified by Y"),
  not what was merely not invoked. Hypothetical safety narration belongs
  only when the user asks about it or an audit requires it.
