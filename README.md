# Blender Artisan

An **agent-independent Blender modeling backend**. The addon owns geometry,
references, evaluation, execution, authorization, cancellation, checkpoints,
persistence, and diagnostics. External agents (Pi first, via a replaceable
adapter) own conversation, reasoning, model selection, budgets, and context.
The two halves speak a versioned loopback JSON protocol
([`docs/PROTOCOL.md`](docs/PROTOCOL.md)); adapters implement
[`docs/ADAPTER_CONTRACT.md`](docs/ADAPTER_CONTRACT.md). No MCP, no second
agent loop inside Blender.

Target: Blender **5.3.x (tested on 5.3.1, macOS Apple Silicon)**; the
`bl_info` floor declares 4.2 but older versions are not tested.
Agent-agnostic: any external agent that speaks the protocol can drive it
(Pi is the reference adapter; the backend hardcodes no model, key, or server).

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
│   ├── acquisition.py Reference-acquisition guards (magic sniffing, SSRF
│   │                  destination checks, size/dimension limits)
│   └── metrics.py     Bounding boxes, proportions, volume/area, mirror
│                      symmetry (quantized spatial hash)
├── backend/       The agent-independent service layer (M4)
│   ├── protocol.py    artisan-agent-protocol v1: envelopes, methods, codes
│   ├── tooldefs.py    The 7 generic tool schemas (single source of truth)
│   ├── service.py     Tool dispatch + validation + project recording
│   ├── transport.py   Loopback HTTP transport: queue, approvals, cancel,
│   │                  dedup, main-thread timer pump, graceful shutdown
│   └── client.py      Stdlib client for scripts/tests
└── bridge/        The only package that imports bpy
    ├── addon_prefs.py Backend transport configuration
    ├── services.py    Scene inspection, diagnostic rendering, checkpoints
    ├── register_ops.py Operation catalog (bmesh-backed)
    ├── acquisition.py Guarded reference acquisition ops (local/URL/artifact)
    ├── documents.py   Optional PDF handlers (lazy PyMuPDF dependency)
    └── ui.py          Minimal backend control panel + diagnostics
integrations/pi/   The Pi adapter (TypeScript extension; the only adapter)
```

### Threading model

- **Transport** runs an HTTP server on its own threads; requests are queued
  and executed **one per tick on Blender's main thread** via a bounded
  `bpy.app.timers` pump, so geometry, approvals, and cancellation stay at
  cooperative boundaries (a Python timeout cannot safely interrupt an
  arbitrary Blender operation — recovery is designed around this).
- **Reference downloads** run on a worker thread; main-thread registration
  happens through a bounded poll. Transport threads never touch bpy.

### The seven tools

External agents see exactly seven generic tools. Modeling capability is
reached through `execute` with on-demand schema retrieval:

```
discover(namespace?, query?)   -> compact operation summaries
describe(operation)            -> full typed schema + registry revision
execute(operation, parameters) -> {ok, data | error, warnings, duration_ms}
inspect(target?)               -> scene inventory / measured object report
evaluate(target, kind)         -> renders (paths) or metrics (always)
checkpoint(action, ...)        -> save / list / restore scene checkpoints
finish(success, summary)       -> backend record; the agent owns the run
```

Every execution is validated against its schema, gated on preconditions and
destructiveness, logged into the persistent project database, and versioned.
Operation schemas are derived from the registry — they are never duplicated
in the protocol or the adapter.

### Persistent project state

`<project_dir>/project.json` (default: `<blend dir>/.artisan/`) records
objectives, constraints, stable object identities, the full operation
history, geometry revisions, evaluation results, the current construction
plan, reference provenance, and the checkpoint index.
Checkpoints are real `.blend` copies under `.artisan/checkpoints/`;
renders go to `.artisan/renders/`. Conversational history belongs to the
external agent and is never embedded in Artisan projects (legacy `conversation`
keys in old project files are ignored on load). The agent transcript is never
the source of truth.

## Installation

1. Zip the `blender_artisan/` folder (or point Blender at the repo).
2. Blender → Preferences → Add-ons → Install… → select the zip → enable
   **Blender Artisan**.
3. Open the 3D Viewport sidebar (N) → **Artisan** tab → **Agent Backend**:
   enable the transport (port, bind, request timeout) or press **Start
   Backend**. The panel shows protocol version, connected clients, active
   operations, pending approvals (approve/reject locally), and recent
   diagnostics. The backend is loopback-only unless non-loopback binding is
   explicitly enabled; the connection token lives in a 0600 file and is never
   logged.

## Running with an external agent (Pi)

The backend has no conversation UI by design — the external agent supplies
one. The reference adapter is a Pi extension:

```bash
# 1. start the backend (Blender sidebar, or the headless test host)
# 2. point Pi at it and load the adapter
ARTISAN_BACKEND_URL=http://127.0.0.1:8765 \
ARTISAN_TOKEN_PATH=<project>/.artisan/backend.token \
pi -e integrations/pi/artisan/index.ts
```

The adapter registers the seven `artisan_*` tools with Pi, negotiates with
`hello`, confirms destructive approvals through `ctx.ui.confirm` when a UI
exists (the Blender backend panel is the local fallback otherwise — it never
auto-approves), maps abort signals to `cancel`, and exposes `/artisan-status`.
Pi keeps its own conversation, model configuration, budgets, and context;
nothing about the model is hardcoded in the backend.

Verification of this path (real Pi, real Blender, real model):

```bash
./tests/run_pi_live.sh [report-json] [timeout-seconds]
```

Explicitly invoked, outside every normal suite: it starts a headless backend
host, runs the installed Pi CLI with the adapter against it, and verifies
**observable backend outcomes** — protocol negotiation, the seven tools, a
created mesh, local + URL reference acquisition with hash-verified
provenance, multi-view association on one target, and the recorded project
history. A text-only model must not describe image content; the report keeps
the model's own summary for human non-fabrication review.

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
  unknown-parameter entries. No stack traces reach the model or the caller;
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

### Milestone 4: agent-independent backend

- **Backend extraction** (`backend/`): the same seven tools and the same
  result shapes the native session produced now live behind a versioned
  loopback JSON protocol (`artisan-agent-protocol` v1) with capability
  discovery, correlation IDs, stable error codes, field-level validation
  errors, authorization, cancellation, progress events, duplicate-request
  handling, and graceful shutdown. Operation schemas are derived from the
  registry (never duplicated) and carry the registry revision for cache
  invalidation.
- **Stage migration**: Stage A (protocol + service + transport, 14 real
  Blender checks), Stage B (acquisition, Pi adapter, docs, GUI
  responsiveness), Stage C (removal of the native chat/inference/agent loop
  *only after* external integration passed its acceptance tests), Stage D
  (full regression + live Pi verification). The gate held: nothing was
  deleted until the Pi-driven flow was proven against real Blender.
- **Reference acquisition** (`reference.acquire_*`, `engine/acquisition.py`):
  local files, HTTPS/HTTP URLs, and hash-verified artifact transfer. Guards:
  magic-byte + dimension sniffing, size/dimension caps, safe filenames,
  pinned-IP connections (DNS-rebinding safe), bounded re-validated redirects,
  and private/loopback destinations refused unless explicitly configured.
  Downloads run off the main thread; registration reuses the existing
  reference managed-copy/metadata/persistence system. Multi-view sheets
  associate several crops with ONE target with explicit roles and full
  provenance — view roles are never guessed; an unassigned crop registers as
  `custom`/`unassigned_view`. Optional PDF handlers (`document.*`) validate,
  enforce limits, keep page provenance, and fail clearly without PyMuPDF.
- **Vision-capability boundary**: the backend never evaluates images.
  `evaluate(kind=renders)` returns paths plus an explicit note that whether
  any model may view them is the external agent's decision; text-only agents
  can register and manage references without fabricating visual observations
  (verified live with a text-only model).
- **Project split**: Artisan owns geometry/references/evaluation/
  checkpoints/diagnostics; conversational state lives with the external
  agent. `finish` records backend operation completion only and says so.
- **Removed after integration passed** (Stage C): native chat workspace,
  transcript rendering, display modes, LLM configuration, streaming client,
  the internal agent loop/session state machine, conversation persistence,
  and the chat placement machinery. The minimal backend panel (status,
  connected clients, approvals with local fallback, cancellation, recent
  errors, diagnostics) replaces the chat surface.

### Milestone 5: reference-driven geometry reconstruction

- **Evidence contract** (`core/evidence.py`): every reference-to-geometry
  measurement carries one of five classes — `observed`, `user_specified`,
  `derived`, `assumed`, `unknown` — with frame, units, and source.
  Assumptions are never silently promoted into observations: promotion is an
  explicit, recorded operation (full provenance history kept) and promoting
  to `observed` requires an evidence reference. Measurements persist in the
  project state (`ProjectState.measurements`, additive; legacy files load
  as empty).
- **Deterministic benchmark** (`tests/m5_fixture.py`): the "Offset Gearbox
  Housing" — a lofted tapered housing, an asymmetric +X protrusion whose
  axis is offset upward, and an off-center base plate (three separate
  editable components, explicit symmetry/asymmetry). Genuine orthographic
  front/left/right references are rendered from the ground truth with exact
  per-view calibration; the ground-truth blend is generated independently
  and stays hidden from the reconstruction side. `fixture.json` carries the
  structured measurements, landmarks, mandatory constraints, derived
  construction profiles, and **pre-registered** acceptance thresholds
  (per-view IoU — never averaged, worst-view rule; landmark displacement;
  bbox/center/dimension errors; topology invariants). Thresholds are fixed
  at fixture time and never lowered afterwards.
- **Bounded refinement** (`tests/m5_reconstruct.py`): construct from the
  structured constraints → measure per-view union silhouette IoU + landmark
  verification + topology → select the smallest correction addressing the
  largest measured discrepancy → checkpoint → apply → re-evaluate → keep or
  restore. Fixed budgets (iterations, corrections, no-improvement stop);
  every correction is motivated by a measured discrepancy, never by prose.
  A documented planning decision replaced extruding the tapered housing's
  top cap (measured to leave a taper-continuation residual below the
  pre-registered front-view threshold) with an exact re-loft.
- **Assembly comparison** (`silhouette.compare` `objects` parameter):
  additive union projection of several meshes against one reference — a
  single component's projection cannot measure an assembly's silhouette
  agreement. Per-view mandatory; the worst view governs.
- **Landmark verification fixes**: verification now measures distance to the
  component's *surface* (`closest_point_on_mesh`, vertex-scan fallback) —
  center-of-face landmarks no longer report false violations — and honors
  the landmark `component` field (`not_applicable` against other components;
  `"A/B interface"` landmarks apply to A). A check without an object reports
  its unverified state explicitly.
- **Independent evaluation** (`tests/m5_independent_eval.py`): the final
  scene is judged against the hidden ground truth by an evaluator that never
  reads the reconstruction's own report — per-view IoU, landmark surface
  displacement, bbox/center/dimension errors, and independent bmesh topology
  against the fixture's pre-registered thresholds, with overlay/mask
  diagnostics and a human-readable summary. Repeatability is verified across
  two independent runs (`tests/run_m5_eval.sh`).
- **Live integration** (`tests/run_pi_m5_live.sh`): the real Pi CLI (RPC
  mode) with the real extension and the user's configured local model
  performed the reconstruction inside a real interactive Blender GUI from a
  task brief + fixture only (no scripted tool sequence — the model plans).
  The ground truth was never provided (verified: no tool parameter ever
  references it); the final scene passed the independent evaluator. This is
  **measurement-driven reconstruction**, not image-to-3D: the text-only
  model never sees images and reports only tool-returned measurements.

### Milestone 6: multi-view sheet interpretation and character reconstruction

- **Deterministic sheet analysis** (`engine/sheet.py`, ops `sheet.analyze` /
  `sheet.crop` / `sheet.observations` / `sheet.report_observation`):
  background detection, foreground segmentation, run-length connected
  components, valley splitting of touching views, view-role candidates with
  explicit uncertainty, contour extraction (boundary trace +
  Douglas-Peucker), wireframe line-candidate extraction (near-white cores,
  axis runs + total-least-squares component tracing with a residual gate —
  X-crossings are rejected, not mis-fitted), color-region and vertical color
  band segmentation, and landmark candidates. Everything is a ranked
  hypothesis; nothing is authoritative topology.
- **Provenance-tracked interpretation**: the external agent or a vision
  model submits structured interpretations via
  `sheet.report_observation`; stored entries carry source, provenance
  (`vision_model_proposal` / `agent_reported`), evidence class `assumed`
  (M5 contract), optional confidence with a required basis, and pixel
  evidence. Model-agnostic interface; vision is the agent's property.
- **Per-reference component hierarchy**: vertical color bands (per-row
  median foreground color — stable against thin wireframe lines) are merged
  and labeled by position/hue heuristics with `uncertain: true` and an
  explicit basis; never a hardcoded character template.
- **Reconstruction reuses the existing engine** (`tests/m6_reconstruct.py`):
  one capped `mesh.loft` object per inferred component (no second geometry
  engine), estimated per-view calibration (declared 1.6-world-unit character
  height; side-view mirror assumption disclosed), silhouette IoU against the
  sheet views via the M5 comparison ops, projected-mesh-edge vs
  wireframe-candidate agreement as a SOFT constraint, bounded coordinate-
  descent refinement with checkpoints, per-component topology validation,
  and a persistent uncertainty report.
- **Live vision integration** (`tests/run_pi_m6_live.sh`): the real Pi CLI
  (RPC) with the sheet ATTACHED as a real image; the configured VLM sees it,
  resolves the view roles the deterministic classifier could not (front /
  three-quarter / side / rear with stated visual evidence), records
  component candidates, builds lofted components, and verifies topology —
  inside a real interactive GUI Blender, verified against observable state
  only (no scripted replay, no fabricated claims).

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

## Testing

Pure-python suite (no Blender needed):

```bash
uv run pytest          # 215 tests: validation, registry, engine math
                       # (deform/organic/metrics + selection, topology,
                       # loft, mirror, transform, render-imaging, coords,
                       # landmarks, references, silhouette projection,
                       # acquisition guards), project state (incl. plan +
                       # reference + measurement persistence), evidence
                       # contract (classification, promotion rules),
                       # backend protocol (envelopes, codes, dedup,
                       # service dispatch)
```

Blender integration suites (headless, real Blender):

```bash
./tests/run_blender_tests.sh        # M1 slice + backend end-to-end: 12 checks
./tests/run_backend_tests.sh        # protocol/transport: 14 checks
./tests/run_acquisition_tests.sh    # reference acquisition: 9 checks
./tests/run_construct_tests.sh      # Milestone 2: 23 checks
./tests/run_render_visual_tests.sh  # render rig visual checks: 7
./tests/run_reference_tests.sh      # Milestone 3: 11 checks
```

GUI verification suites (real Blender GUI window, isolated user config):

```bash
./tests/run_gui_tests.sh          # backend config UI, panel, diagnostics
./tests/run_backend_gui_tests.sh  # UI responsiveness during backend
                                  # activity, approvals, cancellation
./tests/run_restore_gui_tests.sh  # M4.2 Gate 1: approved checkpoint restore
                                  # in a real GUI, verified rollback,
                                  # durable transaction, liveness
```

Headless failure/recovery and restore suites:

```bash
./tests/run_restore_tests.sh          # M4.2: 10 restore-lifecycle checks
./tests/run_failure_recovery_tests.sh # M4.3 B6: 6 fault-injection scenarios
./tests/run_m5_ops_tests.sh           # M5: union comparison + landmark
                                      # verification regressions: 4 checks
./tests/run_m6_ops_tests.sh           # M6: sheet ops (analyze/crop/
                                      # observations/provenance): 5 checks
```

Milestone 6 sheet pipeline (headless):

```bash
./tests/run_m6_sheet_probe.sh <sheet.png> [out]   # view/contour/wireframe
                                                  # analysis + crops
./tests/run_m6_reconstruct.sh <analysis.json> <out> <sheet.png> [labels]
                                                  # hierarchy + lofts +
                                                  # measured evaluation
./tests/run_pi_m6_live.sh [report] [timeout]      # Gate 5: real Pi + VLM
                                                  # with attached sheet
```

Milestone 5 benchmark (deterministic, headless):

```bash
./tests/run_m5_fixture.sh [dir]      # generate benchmark + hidden GT
./tests/run_m5_reconstruct.sh [fixture] [out]  # baseline + bounded
                                      # refinement + acceptance report
./tests/run_m5_eval.sh [fixture]     # independent GT evaluation ×2 runs
                                      # + repeatability check
```

Live external-agent verification (explicitly invoked, never in normal
suites; an unavailable backend/agent must not fail normal suites):

```bash
./tests/run_pi_live.sh [report-json] [timeout-seconds]   # headless host
./tests/run_pi_gui_live.sh [report-json] [timeout-seconds]  # M4.3 Gate 2:
# real Pi (RPC mode) + real extension + configured local model driving a
# REAL interactive Blender GUI; approvals via the Pi extension-UI
# sub-protocol; observable-state verification afterwards
./tests/run_pi_m5_live.sh [report-json] [timeout-seconds]  # M5 Gate 3:
# real Pi + real extension + configured local model performing a
# measurement-driven reconstruction in a REAL interactive GUI; hidden
# ground truth judged by the independent evaluator afterwards
./tests/run_pi_m6_live.sh [report-json] [timeout-seconds]  # M6 Gate 5:
# real Pi + real extension + configured VLM with the character sheet
# ATTACHED as a real image; vision-derived interpretations verified
# against stored observations; no scripted replay
```

## Verified functionality (Blender 5.3.1, macOS arm64)

- All 215 pure tests, all 12 + 14 + 10 + 6 + 9 + 23 + 7 + 11 + 4 + 5 headless
  Blender integration checks, the GUI configuration suite, the GUI backend
  responsiveness suite, and the M4.2 GUI restore suite (10 checks) pass.
- M4.2 safe restore: approved checkpoint restore verified in a REAL
  interactive GUI process — exact scene rollback, durable transaction record
  (`verified`), emergency pre-restore checkpoint, main-thread liveness across
  the transition, no duplicate timers/listeners, rejection safety, clean
  shutdown. Interrupted restores reconcile to `indeterminate` on startup and
  are never retried or assumed successful.
- M4.3 Gate 2: the real Pi CLI (RPC mode, real extension, configured local
  model) drove the backend inside a real interactive Blender GUI end-to-end:
  discovery, schema retrieval, geometry creation, mesh editing, inspection,
  checkpoint save, post-checkpoint mutation, approved restore (verified
  rollback), an explicit rejection through the Pi approval UI path, local +
  URL reference acquisition with hash-verified provenance, and an honest
  finish summary — all confirmed from observable backend state while the GUI
  stayed alive and responsive.
- Milestone 5 deterministic benchmark: the reconstruction pipeline built
  the asymmetric three-component assembly from structured constraints and
  passed every pre-registered threshold (per-view IoU front 0.9700 ≥ 0.97,
  left 0.9718 ≥ 0.97, right 0.9718 ≥ 0.95, worst-view rule enforced; all
  landmarks at distance 0; dimension/bbox errors 0; closed single-component
  manifolds), recovering seeded deviations through three measured
  corrections in 87 operations. The independent evaluator judged the final
  scene against the hidden ground truth (IoU 1.0000, all checks pass) with
  identical results across two runs.
- Milestone 5 live integration: the real Pi CLI (RPC mode) with the real
  extension and the user's configured local model completed the
  measurement-driven reconstruction inside a real interactive Blender GUI
  from a task brief + fixture alone (the model planned its own 114-event
  workflow: reference registration with verbatim calibration, lofting from
  derived profiles, per-view union comparison, landmark + topology checks,
  checkpoint, honest finish). The ground truth was never exposed (verified
  from durable history), the final scene passed the independent evaluator,
  and the model's report contained measured numbers only — including an
  honest caveat that the front-view IoU cleared its threshold by 1.8e-5.
- Milestone 6 sheet pipeline: on the external benchmark sheet (kept outside
  the repo, sha256 recorded in the M6 report) the deterministic analyzer
  found 12 regions — 4 full-body views + 8 expression busts — with the side
  view confidently classified and the other three honestly uncertain;
  wireframe-candidate extraction was visually verified to trace the drawn
  overlay (hat facets, cape, sleeves, sock and boot seams). The
  reconstruction driver inferred a 10-mass component hierarchy from vertical
  color bands, built capped closed-manifold lofts per component, refined
  global scale by coordinate descent (front-view silhouette IoU 0.596 →
  0.657, side 0.525), and reported edge agreement and uncertainty honestly.
- Milestone 6 live vision integration: with the sheet attached to the RPC
  prompt, the configured VLM resolved all four view roles from its own
  observation (front / three-quarter / side / rear, each with stated visual
  evidence and analyze-matching evidence bboxes), recorded component
  candidates (horned hat, blue hair, red cape, pleated skirt, boots), built
  two lofted components as separate closed-manifold objects, saved a
  checkpoint, and finished with explicit unverified-estimate caveats — all
  confirmed from observable backend state.
- The backend transport was verified in real Blender: hello negotiation with
  capabilities, real mesh creation through `tools.invoke`, destructive
  operations gated on `awaiting_approval` and executed after an explicit
  approval, rejection paths, cancellation semantics per queue state,
  duplicate-request handling, bounded queues, and graceful shutdown. Jobs
  execute on the main thread only (thread identities recorded by the test).
- GUI responsiveness during backend activity is verified in a real Blender
  GUI window: a UI heartbeat timer keeps firing while an external client
  drives requests, approvals resolve through the protocol, and shutdown is
  clean within the AGENTS.md time budgets.
- Reference acquisition guards are unit-tested without network or Blender
  (magic sniffing, PNG/JPEG dimension parsing, private-address detection,
  SSRF destination checks, safe filenames, scheme restriction, payload
  limits), and integration-tested headlessly: local registration with
  provenance, hash/size-verified artifact transfer (both mismatch paths
  rejected), multi-view crops sharing one target, ambiguous crops never
  guessing roles, private URL destinations refused by default and accepted
  only via explicit configuration, and acquisition provenance surviving
  project reload.
- The live Pi verification (`tests/run_pi_live.sh`, explicitly invoked)
  passed with the real Pi CLI (1.10.0) and the user's configured text-only
  model over oMLX: protocol v1 negotiated, seven tools listed, `PiLiveProbe`
  created and inspected, a local reference and a URL reference acquired with
  hash-verified provenance, three explicit views (front/left/back) associated
  with one target, every operation recorded in the project history, and the
  model's finish summary reporting only tool-returned facts while explicitly
  declining to describe image content (no fabrication).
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
- Diagnostic render rig verified in Blender 5.3.1: camera-relative aimed key
  light plus uniform ambient fill, bounding-sphere framing with
  distance-scaled clip planes, and the Standard view transform; every render
  is measured afterwards (coverage, unlit area, silhouette connectivity,
  border contact, projected-bounds alignment).
- Addon registers/unregisters cleanly inside Blender (backend panel,
  operators, scene properties, preferences).
- UI logging is centralized in `bridge/ui_log.py`: thread-safe queue on the
  producer side, main-thread flush timer writing real CollectionProperty
  items (bounded to 200 entries). Worker threads never touch bpy directly.
- Checkpoints are real blend files; restore is an in-process append
  transition with a durable transaction record, an emergency pre-restore
  checkpoint, and post-transition scene verification (verified in a real
  GUI process — see `tests/run_restore_gui_tests.sh`).
- Diagnostic renders (front/three-quarter/etc.) render headlessly.

### Known limitations

- **Restore fidelity boundary**: the append mechanism restores objects and
  their datablocks exactly (names, transforms, meshes), but it is a data-level
  transition, not a session reload: window/screen layout, undo history, and
  some non-object session state are not part of a checkpoint. The emergency
  pre-restore checkpoint protects the pre-restore scene.
- **Interrupted restores are indeterminate, never auto-retried**: if the
  process dies mid-transition, the transaction record is reconciled to
  `indeterminate` on the next backend start and surfaced in diagnostics.
  Inspect the scene or restore from the emergency checkpoint; do not assume
  the outcome either way.
- The live Pi verification runs headless (background Blender host + Pi CLI)
  via `tests/run_pi_live.sh`; the M4.3 acceptance run
  (`tests/run_pi_gui_live.sh`) additionally drives a REAL interactive GUI
  Blender through the real Pi CLI in RPC mode, with approvals answered over
  the Pi extension-UI sub-protocol and observable-state verification
  afterwards.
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
- **Benchmark scope**: the M5 benchmark is a hard-surface, measurement-
  complete assembly (every dimension is supplied or derived in the fixture).
  It demonstrates the measurement→correct→verify→accept workflow and its
  guards (hidden ground truth, pre-registered thresholds, independent
  evaluation, repeatability); it is not evidence about reconstructing
  objects whose measurements are unknown or whose references are
  perspective artwork.
- **Front-view IoU margin**: the benchmark's front-view threshold (0.97)
  is cleared by exact geometry by only ~1.8e-5, because the residual
  between mesh rasterization and the rendered reference (≈2–3% edge effect)
  sits close to the threshold. The thresholds were pre-registered and are
  never lowered; a future benchmark iteration should widen the margin by
  design (higher resolution or looser per-view thresholds fixed before any
  run), not by post-hoc adjustment.
- **M6 sheet scope**: the character-sheet benchmark has no ground-truth
  mesh; silhouette IoU measures agreement with the reference image, not 3D
  correctness, and the reconstruction is a blockout-level loft stack, not a
  faithful character. Component semantics are position/hue heuristics with
  `uncertain: true` (the vision channel can override them with stated
  evidence, but nothing is promoted automatically).
- **M6 wireframe detection is tuned for bright overlays**: the near-white
  core threshold was benchmarked on the reference sheet against its bright
  flat fills; other overlay styles (dark lines, colored wires) need
  re-benchmarking or the vision channel.
- **M6 calibration is estimated**: character height (1.6 world units) and
  the side-view mirror axis are declared assumptions recorded in every
  report; measurements that depend on them carry that uncertainty.
- Single-scene projects; one backend instance per Blender process.
- PDF support requires PyMuPDF, which is not a bundled dependency; without
  it the document handlers fail with a clear, actionable message.

## Next milestone (proposed)

1. Faithful organic reconstruction: silhouette-driven proportional shaping
   and sculpt-vocabulary refinement (the sculpt ops exist) over the M6 loft
   blockouts, with per-component reference masks for component-level IoU
   instead of whole-view agreement only.
2. Adaptive wireframe extraction: derive line thresholds from image
   statistics instead of the benchmark-tuned near-white gate, and handle
   dark/colored overlay styles.
3. Reconstruction under measurement uncertainty: references without exact
   calibration (scale uncertainty bands), landmark-ambiguous views, and
   honest "unknown" reporting instead of fabricated precision.
4. Correction-loop automation driven by plan criteria and measured
   discrepancy across whole projects (extending the M5/M6 bounded-
   refinement pattern beyond single fixtures).
5. Richer sculpt vocabulary: crease/carve with controlled falloff,
   proportional landmark protection, mirrored deformation.
6. Additional adapters beyond Pi (the protocol and adapter contract are
   deliberately agent-agnostic).
