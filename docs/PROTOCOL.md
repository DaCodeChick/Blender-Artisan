# Artisan Agent Protocol v1

Versioned JSON protocol between an external agent (Pi first) and the Blender
Artisan backend. The backend is agent-independent: it owns geometry,
validation, authorization, cancellation, checkpoints, persistence and
diagnostics. The external agent owns conversation, reasoning, model selection,
context and budgets.

Transport (loopback-only by default):

- `POST /rpc` with `Content-Type: application/json` and header
  `X-Artisan-Token: *** loopback token; 0600 file; not logged)`.
- `GET /health` (unauthenticated, minimal liveness).
- Bodies capped at 24 MB. Responses are single JSON envelopes; there is no
  streaming and no shared memory.

## Envelope

Request:

```json
{
  "protocol": "artisan-agent-protocol",
  "version": 1,
  "id": "<client-generated correlation id>",
  "client": "pi-adapter",
  "method": "tools.invoke",
  "params": { },
  "request_id": "<optional; same as id for invoke>"
}
```

Accepted response:

```json
{ "ok": true, "id": "<correlation>", "result": { } }
```

Error response:

```json
{ "ok": false, "id": "<correlation>", "error": { "code": "E_VALIDATION", "message": "...", "field_errors": [ {"path": "vector", "error": "expected type number, got list"} ] } }
```

Unknown methods return `E_NOT_FOUND`. Version mismatch returns
`E_PROTOCOL_VERSION` with the supported range. Duplicate in-flight `request_id`
from the same client returns `E_DUPLICATE`. After shutdown, calls return
`E_SHUTDOWN`.

## Methods

| method | params | result |
|---|---|---|
| `hello` | `client` | protocol/version, server version, capabilities, registry revision |
| `backend.status` | — | state, active/queued counts, approvals pending |
| `tools.list` | `namespace?`, `query?` | 7 tool definitions + live operation catalog |
| `tools.describe` | `operation` | typed schema, defaults, revision, destructive flag |
| `tools.invoke` | `tool`, `arguments`, `request_id?` | `{state: queued\|awaiting_approval\|running\|completed\|rejected\|cancelled\|failed, request_id}` |
| `request.get` | `request_id` | request state + result/error; pending approvals include the operation + params |
| `auth.decide` | `approval_id`, `decision` (`approve`/`reject`), `reason?` | decision recorded; pending approvals expose their `approval_id` via `request.get` |
| `cancel` | `request_id?`, `all?` | queued→dropped, awaiting_approval→rejected, running→cooperative + honest note |
| `events.poll` | `since?` | bounded event ring (progress, validation failures, approvals) |
| `backend.shutdown` | — | graceful stop; `E_SHUTDOWN` afterwards |

## The seven tools

`discover`, `describe`, `execute`, `inspect`, `evaluate`, `checkpoint`,
`finish`. Operation names and schemas are NOT duplicated in the protocol:
`tools.list`/`tools.describe` derive them from the live registry, so schema and
implementation cannot drift.

`execute` parameters validate field-by-field before any mutation. Validation
failures return `E_VALIDATION` with `field_errors[].path` naming the offending
parameter and the expected-vs-submitted discrepancy; the scene is unchanged.

`finish` records backend operation completion in the project only. It never
claims the conversation is complete; that judgment belongs to the external
agent.

## Authorization and cancellation

Destructive operations (`checkpoint restore` plus any operation the registry
marks destructive) enter `awaiting_approval` and are recorded. An external
agent may approve via `auth.decide`; a human may approve in the Blender
backend panel. Neither path auto-approves. `cancel` semantics are explicit per
queue state (see table). Cancellation of a running operation is cooperative:
the backend completes the current main-thread job, reports honestly, and
refuses further work for that request.

## Safe checkpoint restore (M4.2)

`checkpoint restore` is an in-process **append** transition
(`bpy.data.libraries.load`), not a session reload: the backend transport,
timer pump, approvals, and listener survive the transition, and the terminal
outcome is published in-band. The previous synchronous
`bpy.ops.wm.open_mainfile` implementation is removed — it discarded the
running session (and the timer's Python frame) from inside the GUI event
loop and silently killed live GUI processes.

Every restore attempt writes a durable transaction record under
`<project_dir>/restores/` with explicit states:
`requested -> accepted -> transitioning -> verified | failed`, plus
`cancelled` (before execution) and `indeterminate` (process died
mid-transition; reconciled on startup, never retried, never assumed
successful). Before the transition, an emergency pre-restore checkpoint of
the current scene is saved, so user work always has a rollback path. Success
(`verified`) is only reported after the restored scene is checked (object
inventory matches the checkpoint, geometry present, no leftovers) — never
inferred from transport-level facts. `checkpoint` with
`action=restore_status` (optionally `transaction_id`) queries the durable
records.

`hello` and `backend.status` carry a `generation` id that changes on every
backend (re)start, so agents can detect that a restarted backend is not the
one they previously talked to. Stale request ids from a previous generation
are not replayed; reconciliation state is readable via `restore_status`.

## Progress events

`events.poll` returns a bounded ring (512) of events with monotonic `seq`:
`op_started`, `op_success`, `op_failed`, `validation_failed` (with field
errors), `approval_pending`, `approval_resolved`, `cancelled`. Progress is
observable state, never model prose.

## Versioning

`PROTOCOL_VERSION = 1`, `SUPPORTED = (1, 1)`. Server version tracks the addon
(`0.4.0` at Milestone 4 Stage B). Breaking changes bump the protocol version;
additive fields are always tolerated by clients.