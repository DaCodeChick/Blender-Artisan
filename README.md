# Blender Artisan

A **Blender-native AI agent harness**. The addon *is* the harness: it manages
inference, reasoning state, operation discovery/execution, visual evaluation,
and persistent project state directly inside Blender. No MCP, no external
agent orchestration — the language model supplies the reasoning, the addon
supplies the infrastructure.

Target: Blender **5.3.x (tested on 5.3.1, macOS Apple Silicon)**; the
`bl_info` floor declares 4.2 but older versions are not tested.
Model-agnostic: any OpenAI-compatible endpoint (LM Studio, oMLX, etc.).

## Architecture

```
blender_artisan/
├── core/          Pure python (no bpy — unit-testable everywhere)
│   ├── params.py      Typed parameter specs + strict validation
│   ├── registry.py    Operation registry: discover / describe / execute
│   ├── project.py     Persistent project state (objectives, history,
│   │                  revisions, evaluations, checkpoints) → project.json
│   └── errors.py      Structured errors with stable machine-readable codes
├── engine/        Pure geometry algorithms (no bpy)
│   ├── deform.py      Radial falloff fields, local inflate/move/shrink,
│   │                  localized Laplacian smoothing
│   ├── organic.py     Seeded multi-lobe + value-noise radial displacement
│   └── metrics.py     Bounding boxes, proportions, volume/area, mirror
│                      symmetry (quantized spatial hash)
├── llm/           Model integration (stdlib urllib only)
│   ├── config.py      Explicit endpoint capability declarations
│   ├── parsing.py     Response normalization + JSON recovery from
│   │                  malformed/model-prose output
│   └── client.py      Blocking client + BackgroundLLM threaded worker
├── agent/         Harness core (pure python, injectable runners)
│   ├── tools.py       The 7 generic tools: discover, describe, execute,
│   │                  inspect, evaluate, checkpoint, finish
│   ├── prompts.py     Compact system prompts (namespace census only —
│   │                  the operation catalog never rides in requests)
│   └── session.py     State machine: budgets, compaction, approvals,
│                      cancellation, honest vision degradation
└── bridge/        The only package that imports bpy
    ├── addon_prefs.py Endpoint + capability configuration
    ├── services.py    Scene inspection, diagnostic rendering, checkpoints
    ├── register_ops.py Operation catalog (bmesh-backed)
    ├── session_bridge.py bpy.app.timers main-thread driver
    └── ui.py          Sidebar panel (task input, controls, log, approvals)
```

### Threading model

- **Inference** runs on a daemon worker thread (`BackgroundLLM`); the main
  thread only polls it — the UI never blocks on network I/O.
- **Tool execution** happens on Blender's main thread, one tool per timer
  tick, so cancellation, approvals, and budgets are enforced at cooperative
  boundaries between operations (a Python timeout cannot safely interrupt an
  arbitrary Blender operation — recovery is designed around this).

### The internal API

The model sees exactly seven generic tools. Modeling capability is reached
through `execute` with on-demand schema retrieval:

```
discover(namespace?, query?)   -> compact operation summaries
describe(operation)            -> full typed parameter schema
execute(operation, parameters) -> {ok, data | error, warnings, duration_ms}
inspect(target?)               -> scene inventory / measured object report
evaluate(target, kind)         -> renders (vision) or metrics (always)
checkpoint(action, ...)        -> save / list / restore scene checkpoints
finish(success, summary)       -> end the task honestly
```

Every execution is validated against its schema, gated on preconditions and
destructiveness, logged into the persistent project database, and versioned.

### Persistent project state

`<project_dir>/project.json` (default: `<blend dir>/.artisan/`) records
objectives, constraints, stable object identities, the full operation
history, geometry revisions, evaluation results, the current construction
plan, and the checkpoint index.
Checkpoints are real `.blend` copies under `.artisan/checkpoints/`;
renders go to `.artisan/renders/`. The LLM transcript is never the source
of truth.

## Installation

1. Zip the `blender_artisan/` folder (or point Blender at the repo).
2. Blender → Preferences → Add-ons → Install… → select the zip → enable
   **Blender Artisan**.
3. Open the 3D Viewport sidebar (N) → **Artisan** tab.
4. Configure the model in either of two places — both draw the *same*
   preference properties, so they never diverge:
   - the **Artisan sidebar → Model Configuration** collapsible section
     (Inference Endpoint, Model Capabilities, Generation, Harness), or
   - **Add-on Preferences**, opened via the **Config** button in the
     Artisan panel (navigates Blender straight to the addon's page), or
     via Preferences → Add-ons → Blender Artisan.
5. Set your endpoint **Base URL** (e.g. `http://localhost:1234/v1`),
   **Model**, and declare its capabilities explicitly (tool calling,
   vision, JSON mode, reasoning effort) — the harness never guesses.
   Use **Probe Endpoint** in the panel to verify reachability and list
   served model ids.

## Running a task

### Chat workspace (conversational)

Press **Open Chat** in the sidebar. Because Blender's Python API cannot
register a new editor space type (that lives in C), the chat rides on a
**Text Editor area** split off from the timeline/3D view — an honest
native alternative, not a custom space type. It gives native scrolling,
multiline input, and zero third-party dependencies.

- The conversation timeline shows your messages, assistant replies
  (streamed live as tokens arrive), reasoning when the endpoint exposes
  it (never synthesized — the UI says when it is unavailable), tool
  calls with arguments/duration/results, approval prompts, and errors.
- A sidebar **Artisan Chat** panel (Text Editor N-panel) provides
  Write / Send / Interrupt / Retry / Pause / Resume / Cancel, verbose
  tool-payload toggle, and **Restore** (reloads the saved conversation
  from `project.json` after a crash or addon reload).
- Follow-ups keep the full context: scene inventory, selection, object
  identities, constraints, and the whole operation history — no restart
  per message. "Make the jaw narrower." or "Undo the last
  deformation." continue the same session. Messages sent during an
  active request are queued (or use **Interrupt** to preempt).
- The header shows model, reasoning effort, state, elapsed time,
  iteration count, estimated context usage, and current activity.
- Streaming is standard SSE from any OpenAI-compatible endpoint; all
  provider-specific parsing lives in `llm/streaming.py` behind the same
  `LLMClient` adapter.

#### Display modes

The **Display** setting (Chat Workspace config, also in the Artisan Chat
N-panel) controls information density. Modes filter the *structured*
event history at render time — nothing is deleted from the underlying
entries, so switching modes restores full detail immediately, even
mid-stream:

| Mode | Shows | Hides |
|---|---|---|
| **Clean** | conversation, errors, approvals, compact activity | tool calls, JSON, reasoning, state/diagnostic lines |
| **Balanced** (default) | + exposed reasoning, compact tool summaries (name/status/duration), one-line tool errors | raw JSON, arguments, verbose results, state/diagnostics |
| **Debug** | everything: arguments, raw results, state transitions, diagnostics, usage | — (full payloads under the Verbose toggle) |

Reasoning is only ever shown when the endpoint actually exposes it —
never synthesized, never relabeled; it renders visually distinct from the
assistant's reply and survives mode switches and conversation restore.

#### Open / Close toggle

The sidebar button is state-aware: **Open Chat** when no chat area
exists, **Close Chat** when one does (the label follows manual closure
or editor-type changes too). Closing removes only the Artisan-managed
area (`area_close`, with an `area_join` fallback) — the session, inference
in flight, conversation history, scene, and unrelated editors are all
untouched, and reopening reconnects to the same conversation at the
configured placement.

#### Chat placement

The **Chat Placement** preference (Configuration → Chat Workspace, also
in the sidebar's Model Configuration section) chooses where Open Chat
puts a *new* chat area:

| Option | Result |
|---|---|
| **Left of Viewport** (default) | vertical column left of the 3D viewport, ~28% of its width |
| **Right of Viewport** | vertical column right of the viewport |
| **Top of Viewport** | horizontal area above the viewport, ~30% of its height |
| **Bottom of Viewport** | horizontal area beneath the viewport, ~30% of its height |
| **Reuse Existing** | reuse an open chat; fall back to Left when none exists |

Chat Width (%)/Chat Height (%) are configurable (10–50%; Blender's split
operator cannot give a newly created area more than half of its source);
Height applies to both Top and Bottom. A small **Place** dropdown in the
sidebar overrides the preference for a single open. Placement applies only
when creating a new area — an already-open chat is always reused (never
duplicated, never moved), and manual resizes are respected. The chat area
and its log are ordinary Blender data, so `.blend`/workspace persistence
carries them across project reopens and addon reloads; reopening
reconnects instead of duplicating.

Implementation note: Blender 5.3's `area_split` ignores its `cursor`
argument and gives the new area the **minority side**: `factor ≤ 0.5`
places it left (vertical) / bottom (horizontal), `factor > 0.5` right /
top — a mapping verified in the 5.3 source *and* empirically across the
default, Animation, and pre-split nonstandard layouts. Area rects use a
**bottom-left origin** (`Area.y` grows upward — a common trap that
inverts top/bottom reasoning). `core/placement.py` encodes the verified
mapping for all four sides, and `bridge/chat.py` classifies the *actual*
area rectangles from a main-thread tick (split geometry settles
asynchronously) instead of trusting the factor. A wrong side is repaired
with supported operations only: the misplaced area is removed with
`area_join` (restoring the original layout) and the split is retried once
with the reciprocal factor; a second failure leaves the layout untouched
and reports an explicit error — placement is never silently wrong.
(`area_swap` cannot repair sides: it exchanges space *data* between
adjacent areas, not geometry — verified as a no-op for same-type areas.)

### Sidebar (status surface)

1. Type a modeling task in the Artisan panel, press **Start Task**.
2. The agent observes the scene, discovers operations, reads schemas, and
   executes them step by step. Watch the log.
3. Destructive operations pause for **Approve / Reject** (configurable).
4. **Pause / Resume / Cancel** are available at any time.
5. When the agent calls `finish`, the summary appears in the log.

If the configured model has no vision capability, renders are still written
to disk but the harness explicitly tells the model they were *not* sent —
visual evaluation is never faked; geometric metrics are used instead.

## Current operation catalog (Milestones 1 + 2 + 3)

| Namespace | Operations |
|---|---|
| scene | `list_objects` |
| mesh | `primitive_add`, `create_organic`, `measure`, `inspect`, `symmetry`, `voxel_remesh`, `shade_smooth`, `duplicate`, `delete`, **`loft`**, **`extrude_faces`**, **`inset_faces`**, **`bridge_loops`**, **`subdivide_edges`**, **`transform_region`**, **`symmetrize`**, **`topology`** |
| sculpt | `local_deform` (inflate/move/shrink w/ falloff + displacement cap), `smooth_region` (localized Laplacian), `blend_masses` (voxel merge + relax) |
| render | `views` (diagnostic renders; orthographic mode, wireframe-over-solid, landmark/symmetry-plane/component-boundary overlays, reference-silhouette overlay, scene isolation) |
| checkpoint | `save`, `list`, `restore` |
| plan | **`set`**, **`get`**, **`check`** (construction plans: components, stages, measurable acceptance criteria; references, required views, silhouette tolerances, landmark targets, mandatory/preference/informational severities) |
| **reference** | **`set`**, **`get`**, **`remove`**, **`calibrate`** (managed project-local image copies, orthographic calibration, cross-view consistency) |
| **landmark** | **`set`**, **`list`**, **`check`** (user/measured/inferred provenance, tolerance/priority, distance/alignment/symmetry constraints, geometry verification) |
| **silhouette** | **`extract`**, **`project`**, **`compare`** (alpha or explicit-background masks, calibration-exact orthographic projection, IoU / boundary distance / per-region breakdown / diff images) |

All geometry operations are backed by real algorithms (falloff-weighted
displacement fields, seeded organic shape fields, voxel remeshing, measured
symmetry/volume/proportion metrics, deterministic lofting, spatial selectors,
pure topology analysis) — not renamed primitive transforms.
`mesh.create_organic` is deterministic per seed, so revisions are
reproducible; `mesh.loft` verifies its produced vertex/face structure against
the deterministic expectation before accepting it.

### Milestone 2: controlled construction and refinement

- **Structured construction**: `mesh.loft` skins a connected surface through
  cross-section profiles (equal point counts required; side walls via
  Blender's `bridge_loops`, n-gon caps); `mesh.extrude_faces` /
  `mesh.inset_faces` edit faces identified by a *spatial selector* (sphere or
  box, optional normal-direction filter) — never by unstable vertex indices;
  `mesh.bridge_loops` joins two compatible boundary loops and *refuses*
  unequal loops (verified: unequal bridging produces non-manifold garbage);
  `mesh.subdivide_edges` controls cuts, quad grid fill, and edge-loop
  placement (`edge_percent`); `mesh.transform_region` applies rigid
  translate/rotate/scale to a selected region.
- **Topology-aware refinement**: `mesh.topology` reports components, boundary
  /non-manifold/wire edges, loose vertices, degenerate faces, and Euler
  characteristic; every mutating operation returns a `topology_delta`
  (vertex/edge/face/component counts before → after). `mesh.symmetrize`
  pairs mirror vertices and reports `unmatched` honestly instead of
  inventing geometry.
- **Shape planning**: `plan.set` stores a validated plan (named components
  with dimensional targets and symmetry requirements, ordered stages with
  dependencies, measurable acceptance criteria) in project state; `plan.check`
  measures the object and evaluates every criterion — unmeasurable criteria
  are reported `unmeasured`, never silently passed.
- **Failure safety**: parameters are schema- and semantically validated
  before mutation; an empty selection is an error; bmesh work happens on a
  copy and the mesh is only replaced after every step succeeds, so a failed
  refinement cannot corrupt accepted geometry (verified byte-identical).

### Milestone 3: reference-driven modeling

- **Reference management** (`reference.*`): images are registered against a
  target with a role (front/left/right/rear/top/bottom/three_quarter/custom),
  projection, calibration, and provenance. Images outside the project
  directory are copied into `<project>/**references/**` and *owned* by the
  project (removed with it); missing source files produce actionable errors.
  No image binaries are stored in `project.json`.
- **Calibration** (`engine/coords.py`, pure python): orthographic calibration
  `{projection, u_axis, d_axis, origin_world, origin_px, world_per_pixel}`
  with aspect-preserving pixel↔world conversion, known-dimension scale
  solving, two-point solves, perspective refusal (a perspective view is never
  silently treated as orthographic), and pairwise cross-view consistency
  checks that flag mis-scaled siblings instead of absorbing the conflict.
- **Landmarks and constraints** (`landmark.*`, `engine/landmarks.py`):
  2D/3D landmarks with strictly separated `user` / `measured` /
  `inferred` provenance, confidence, visibility/occlusion, tolerance and
  priority; distance / alignment / symmetry constraints with mandatory,
  preference, and informational severities. `landmark.check` verifies user
  landmarks against real geometry (a landmark farther than its tolerance
  from any vertex is *violated*, never assumed correct) and marks
  constraints on stale landmarks `unmeasured` rather than passing them.
- **Silhouettes** (`silhouette.*`, `engine/silhouette.py`): masks from real
  alpha or an explicit background color (dark-is-background is never
  inferred); calibration-exact orthographic projection of meshes with
  ear-clipped polygon triangulation (fan triangulation painted over
  concavities — observed and fixed); IoU, boundary distance (multi-source
  BFS), per-region breakdown, missing/excessive mass, and diff images
  (gray = match, red = missing, blue = excess). A silhouette match is
  reported as necessary-but-not-sufficient evidence of 3D correctness.
- **Wireframe-over-solid diagnostics**: `render.views` gained
  `orthographic`, `wireframe` (real evaluated topology via a WIREFRAME
  modifier duplicate — never fabricated lines), `show_landmarks`,
  `show_symmetry_plane`, `show_component_boundaries`, and
  `overlay_reference`; overlays are temporary objects removed afterwards
  and scene settings are restored. `isolate=True` hides non-target objects
  for the capture (stray scene objects otherwise contaminate silhouettes —
  observed with a startup file's default cube and fixed).
- **Plans** (`core/plan.py`): criteria gained severities and reference/view/
  landmark bindings; one-sided semantics (IoU targets are floors, landmark
  gaps are ceilings); unmeasured mandatory criteria never pass.

### Milestone 3.1: agent execution reliability

- **Schema-first execution** (`agent/schema_cache.py`): the session-level
  cache serves authoritative compact schemas (`required` / `optional` with
  types, enums, bounds) keyed to the registry revision; any register /
  unregister / clear invalidates it. `describe` reports whether its answer
  was cached, and a validation failure carries a compact `schema_hint` so the
  model can correct named fields without a redundant `describe`.
- **Field-level validation diagnostics** (`core/registry.py`,
  `core/params.py`): every `E_VALIDATION` envelope now states `phase`
  (`validation` / `preconditions` / `lookup` / `execution`), whether the
  operation `executed` (validation and precondition failures never do), the
  operation name, and per-field `errors[]` with path, expected type /
  constraint, submitted type, valid enum values, missing-required and
  unknown-parameter entries. No stack traces reach the model or the chat;
  the human-readable failure line surfaces the first field discrepancy.
  Rejected calls provably do not mutate the scene (regression-tested).
- **Bounded validation recovery** (`agent/session.py`): one corrected
  attempt is armed per operation; resubmitting identical rejected arguments
  is refused before dispatch (`E_IDENTICAL_RETRY`); a second distinct
  validation failure exhausts automatic retries for that operation. Every
  step is visible through events, and cancellation during recovery ends the
  session as user-stopped.
- **Budget semantics and stall bounding**: `iterations` counts model
  requests (including reasoning-only and nudge turns); tool executions count
  separately against `max_tool_calls`. Consecutive reasoning-only turns are
  detected from observable events (never from prose claims) and terminate
  with a report; a one-shot budget warning is injected before exhaustion;
  budgets are never raised or silently reset. Progress comes only from tool
  outcomes, checkpoints, satisfied constraints, plan passes and
  measurements.
- **Graceful termination reports** (§8 taxonomy): `completed`,
  `user_stopped`, `budget_exhausted`, `tool_budget_exhausted`,
  `validation_stopped`, `runtime_failure`, `prose_without_finish`,
  `reasoning_stall`. Exhaustion/stall paths emit a local (no extra inference)
  partial-progress report: completed operations, last success/failure with
  error code, unmet plan criteria, latest checkpoint, a best-effort scene
  probe, budget usage, elapsed time, and a suggested next action. Ending
  without a `finish` call is never reported as success.
- **Tool-result efficiency**: model-facing tool messages are capped
  (`max_tool_result_chars`); oversized payloads are replaced by a truncation
  notice while the full payload stays in the chat Debug timeline and project
  record.
- **Execution-discipline prompt** (`agent/prompts.py`): concise strategy once,
  schema reuse, act once prerequisites are met, no re-litigating settled
  decisions, deterministic geometry ops over hand-computed coordinate
  arrays, no plan restatement. Reasoning is never truncated and tool calls
  are never fabricated.

### Reproducible demonstration

```bash
./tests/run_head_demo.sh [blender] [output-dir]
```

Builds a stylized, symmetrical head base (distinct cranium, jaw, chin, and
open neck connection) through the same registry the agent uses: plan →
loft → topology inspect → symmetrize → targeted chin refinement → a
*failed* refinement that must not corrupt geometry → plan.check →
checkpoint → diagnostic renders with measured mechanical visual checks
(presence, framing against projected bounds, illumination, silhouette
connectivity). Writes `head_base_report.json` and exits nonzero on any
broken invariant. Numeric metrics verify geometry, topology, and those
mechanical render properties only; likeness and artistic quality are left
to the saved renders and a human or vision reviewer — never claimed from
metrics alone.

```bash
./tests/run_reference_demo.sh [blender] [output-dir]
```

Milestone 3 demonstration on a deliberately asymmetric target (an L-prism
block, distinct from the head base): known orthographic references rendered
with exact calibration, one deliberately mis-scaled reference whose conflict
must be detected, user + measured landmarks with mandatory constraints, an
intentionally imperfect start mesh, a bounded correction loop (extrude the
post top by the measured deficit) with **measured** silhouette improvement
(IoU 0.835 → 0.976), a constraint-violating correction that is detected and
rolled back from a checkpoint, topology constraints preserved, wireframe-
over-solid and silhouette-diff images, and a machine-readable report
separating geometric correctness, projection correctness, visual similarity,
and likeness (likeness never claimed). Exits nonzero if any invariant fails.

```bash
./tests/run_live_smoke.sh [report-json]
```

Explicitly-invoked live inference smoke test (kept out of every normal
suite): probes HTTPS then HTTP on localhost:8000, discovers model ids from
`/v1/models` (never hardcoded), streams one completion through the
production client with time-to-first-token instrumentation, and runs one
small agent interaction (one `discover` call + final reply). When the server
is unavailable it reports SKIPPED and exits 0.

```bash
./tests/run_live_regression.sh [report-json]
python tests/repro_validation_burn.py   # deterministic failure reproduction
```

Milestone 3.1 live regression scenario (explicitly invoked, outside every
normal suite): a nine-step bounded scenario (discover → describe → valid
execute → inspect → deliberately malformed per-axis scale → field-level
feedback → corrected scalar resubmit → continue → checkpoint/finish) against
the real endpoint with the real registry and session machinery over a
pure-python stub scene. It measures model requests, tool calls, successes,
validation failures, recoveries, refused identical resubmissions,
reasoning-only turns, budget consumption, time to first success, elapsed
time, and the outcome classification, and asserts the observable reliability
properties (field-level feedback naming `scale`, recovery within bound, no
budget exhaustion, honest termination class). `tests/repro_validation_burn.py`
is the deterministic (no-network) reproduction of the observed live failure:
array `scale` rejected with field-level details, nonmutation, bounded
recovery inside the real session, and a burn-script comparison showing the
old semantics exhausting the budget while the new policy terminates with a
partial-progress report.

## Testing

Pure-python suite (no Blender needed):

```bash
uv run pytest          # 287 tests: validation, registry, engine math
                       # (deform/organic/metrics + selection, topology,
                       # loft, mirror, transform, render-imaging, coords,
                       # landmarks, references, silhouette projection),
                       # LLM parsing/recovery, HTTP client, streaming
                       # (SSE framing, fragment-ation, cancel), project
                       # state (incl. plan + reference persistence), agent
                       # session + conversational follow-ups, chat renderer,
                       # construction plans (incl. M3 criteria), agent
                       # execution reliability (schema cache, validation
                       # envelopes, bounded recovery, stall/budget reports)
```

Blender integration suites (headless, real Blender):

```bash
./tests/run_blender_tests.sh      # Milestone 1: 18 checks
./tests/run_construct_tests.sh    # Milestone 2: 23 checks
./tests/run_render_visual_tests.sh  # render rig visual checks: 7
./tests/run_reference_tests.sh    # Milestone 3: 11 checks
```

Covers: catalog registration, deterministic organic mesh creation,
region-limited deformation (verified no falloff leak), local smoothing,
measurement/inspection/symmetry, voxel blend watertightness, validation
error envelopes, checkpoint save/restore round-trip, diagnostic rendering,
addon register/unregister, UI log CollectionProperty behavior (real
`.add()`/`.remove()` semantics, worker-thread pushes, bounded 200-entry
history, probe-result properties, probe message formatting), and a
scripted end-to-end agent session over the real tool runner.

GUI verification suite (real Blender GUI window, isolated user config):

```bash
./tests/run_gui_tests.sh          # config UI, probe feedback, chat workspace
./tests/run_gui_placement_tests.sh  # chat placement: left/right/bottom,
                                    # reuse, reload, project reopen
```

Installs the addon into the isolated profile's addons directory exactly
like a user install, then verifies with real UI rendering and screenshots:
addon enable via `addon_utils`, preference persistence to the user config
(binary `userpref.blend`), the sidebar **Model Configuration** section
(shipped collapsed default + expanded render with all fields), and that
the **Config** button opens the Preferences editor directly on the Add-ons
page with the Artisan addon expanded. It also invokes the real **Probe
Endpoint** operator against an unreachable endpoint and asserts the clear
failure feedback (scene probe properties + formatted log lines) reaches the
sidebar via the shared ui_log timer — with no task running — and screenshots
it. Screenshots land in a temp dir reported at the end of the run.

## Verified functionality (Blender 5.3.1, macOS arm64)

- All 287 pure tests, all 18 + 23 + 7 + 11 headless Blender integration
  checks, all 16 GUI verification steps, and all 33 GUI chat-workspace
  steps (two processes, including project reopen) pass.
- Milestone 2 construction operations verified against real bmesh geometry
  in Blender 5.3.1: lofted caps produce closed manifolds (Euler 2), open
  lofts report their rim boundary edges, extrude/inset/bridge/subdivide
  keep the surface manifold, region transforms touch only selected
  vertices, symmetrize raises measured symmetry to 1.0, and a failed
  refinement (empty selector) errors without altering the mesh.
- The head-base demonstration (`tests/run_head_demo.sh`) passes all 12
  invariants (9 geometry/topology + 3 per-view mechanical visual checks)
  and all 4 plan acceptance criteria, and saves diagnostic renders; the
  report states explicitly that likeness is not asserted from metrics.
- The reference demonstration (`tests/run_reference_demo.sh`) passes all 8
  invariants on the asymmetric L-prism target: mis-scaled-reference conflict
  detection, initial measured discrepancy, one bounded correction with
  measured improvement (silhouette IoU 0.835 → 0.976 against a known
  orthographic reference), topology preserved (closed manifold, single
  component), constraint-violating correction detected and rolled back,
  and wireframe-over-solid renders passing mechanical visual checks.
- The live inference smoke (`tests/run_live_smoke.sh`, explicitly invoked)
  passed against the local oMLX endpoint: HTTPS probed first (SSL error →
  HTTP used), both served models discovered from `/v1/models`, the
  advertised `llm`-typed model chosen for a text-only smoke, streaming
  time-to-first-token measured at 10.08 s, and one agent interaction reached
  `DONE` after a single `discover` tool call. With no server running it
  reports SKIPPED and exits 0.
- The Milestone 3.1 live regression (`tests/run_live_regression.sh`,
  explicitly invoked) passed against the local oMLX endpoint with the
  discovered Qwen 4 35B-A3B model: 11–12 model requests against a budget of
  24, the nine-step scenario completed (`DONE`, termination `completed`),
  the deliberately malformed per-axis `scale` array rejected with field-level
  feedback (`scale: expected type number, got list`), every validation
  failure recovered within the one-corrected-attempt bound, zero
  reasoning-only turns, time to first successful operation 2.27 s, total
  elapsed 8.56 s. The deterministic reproduction
  (`tests/repro_validation_burn.py`) passes all of its checks, including the
  burn-script comparison (old semantics exhaust the budget; the bounded
  policy terminates with a truthful partial-progress report).
- Diagnostic render rig verified in Blender 5.3.1: the original defect
  (sun with default rotation + no ambient fill) rendered vertical walls
  pure black against the transparent film (measured dark-foreground
  fraction 1.0 on the head base). The rig now uses a camera-relative
  aimed key light plus uniform ambient fill, bounding-sphere framing with
  distance-scaled clip planes, and the Standard view transform; every
  render is measured afterwards (coverage, unlit area, silhouette
  connectivity, border contact, projected-bounds alignment) and the head
  base measures dark-foreground 0.0 with a single connected silhouette
  in all three views.
- Addon registers/unregisters cleanly inside Blender (panel, operators,
  scene properties, preferences).
- UI logging is centralized in `bridge/ui_log.py`: thread-safe queue on
  the producer side, main-thread flush timer writing real
  CollectionProperty items (`.add()` + `.text`, bounded to 200 entries).
  Worker threads never touch bpy directly. Flush exceptions are printed
  and surfaced in the log — never silently swallowed.
- **Probe Endpoint** shows clear success ("Endpoint OK — N model(s): …")
  or failure ("Endpoint probe FAILED — HTTP 4xx/5xx …" / transport error)
  in the sidebar without a running task; HTTP status and response detail
  are included by `LLMClient.probe()`.
- The sidebar shows agent state, iteration count, and elapsed time while
  requesting (throttled redraws keep the counter ticking, so a slow
  inference is distinguishable from a stalled request); session tick errors
  are logged and retried with backoff instead of silently stopping the
  session timer.
- Checkpoints are real blend files; restore rolls the scene back exactly.
- Diagnostic renders (front/three-quarter/etc.) render headlessly.
- Conversational sessions work end-to-end in a real Blender window:
  task → tool timeline → follow-up correction, with SSE streaming
  (verified against a scripted local OpenAI-compatible SSE server),
  conversation persistence in `project.json`, and restore after reload.
- Chat rendering note: Blender 5.3 only repaints a Text Editor body when
  `SpaceTextEditor.top` is assigned; `bridge/chat.py` uses that for both
  display refresh and scrollback-aware autoscroll.
- Chat placement is geometry-verified in a real GUI for all four
directions: LEFT/RIGHT at the requested 28% width, TOP/BOTTOM at 30%
height (including in a nonstandard pre-split layout where the placement
target touches no window edge), classified from real `Area` rects with
the bottom-left-origin convention (never list ordering, factor
assumptions, or hardcoded coordinates); repeated opens reuse the single
area; an unrelated Text Editor with user work is never adopted or
overwritten; addon reload and a fresh-process project reopen both
reconnect the existing chat without duplication.
- Display modes are verified end-to-end in the GUI with marker events:
  Clean/Balanced never render raw tool JSON; Debug restores everything
  after Clean; errors and approvals are visible in every mode; toggle
  close/reopen preserves the session object (sentinel-verified), the
  conversation, the viewport, and unrelated editors; manual editor-type
  changes are detected and the toggle adapts.

### Known limitations

- Live GUI session against a real inference server has not been exercised
  in CI here; the live smoke and live regression run headless (no GUI).
  Streaming and completion are covered against a local scripted
  OpenAI-compatible SSE server (wire-format compatibility), and the headless
  live runs prove real-model compatibility for chat, one agent turn, and the
  nine-step reliability scenario. The configuration UI and chat workspace
  are verified in a real Blender GUI window with an isolated profile
  (run_gui_tests.sh).
- Reference images are managed, calibrated, and compared, but there is no
  AI image generation/enhancement and no semantic feature recognition:
  references are ingested as provided and compared mechanically.
- Silhouette and landmark metrics verify geometry and projection only.
  Visual similarity (IoU, boundary distance) is reported as a measurement;
  artistic likeness remains a human/vision judgment and is never claimed
  from metrics.
- Orthographic calibration assumes the reference artwork is orthographic;
  perspective artwork is refused for calibration rather than silently
  approximated, and uncertain perspective cases report an uncertainty band.
- The head-base demonstration verifies geometry and topology, not likeness:
  the lofted profile stack is a stylized blockout, and "looks like a head"
  remains a human/vision judgment (the demo says so in its report).
- Only one concurrent agent session; single-scene projects.
- `checkpoint.restore` reopens the blend file, discarding unsaved changes
  (gated behind user approval).

## Next milestone (proposed)

1. Richer sculpt vocabulary: crease/carve with controlled falloff,
   proportional landmark protection, mirrored deformation.
2. Hard-surface construction set: parametric extrusion/inset/boolean
   workflows built on the Milestone-2 region-editing operations.
3. Correction-loop automation: discrepancy → region → registry op →
   expected effect → bounded correction → re-evaluate → accept/reject/
   rollback, driven by plan criteria rather than hand-written demos.
4. Vision-assisted reference evaluation against real (non-orthographic)
   artwork, with explicit uncertainty reporting.