# Adapter contract: connecting an external agent to the Artisan backend

An adapter is a thin process that speaks the [Artisan Agent Protocol](./PROTOCOL.md)
over loopback HTTP. It owns the agent loop; the backend owns everything about
the scene.

## Required behavior

1. **Capability discovery first.** Call `hello`, then `tools.list`, and fetch
   operation schemas with `tools.describe` before modeling. Never cache schemas
   across a registry revision change.
2. **Validate through the backend.** Send `tools.invoke`; treat `E_VALIDATION`
   field errors as authoritative (they name the offending path and the
   expected-vs-submitted discrepancy). Fix once, resubmit; identical resubmits
   are refused.
3. **Respect authorization.** Destructive operations arrive as
   `awaiting_approval`. Ask the human (or your own approval surface) and call
   `auth.decide`. Never auto-approve. If no human surface exists, leave the
   request pending for the Blender backend panel and report honestly.
4. **Honor cancellation.** On abort, call `cancel` with the in-flight
   `request_id`. Queued work drops; awaiting approvals reject; running work is
   cooperative and reports honestly.
5. **Poll, don't stream.** Use `request.get` until a terminal state. Timeouts
   are the adapter's budget decision; the backend never extends them.
6. **Report disconnection.** A failed `hello`/`rpc` means the backend is
   unreachable: surface it, stop claiming modeling capability, and do not retry
   blindly. `hello`/`backend.status` carry a `generation` id that changes on
   every backend (re)start: if it changes, the backend you talked to is gone;
   stale request ids from the previous generation are not replayed, and any
   restore interrupted by the restart is recorded `indeterminate` (query
   `checkpoint action=restore_status`) — never assume its outcome.
7. **Treat restore outcomes as durable facts.** `checkpoint restore` returns
   a `transaction_id`; the backend verifies the rolled-back scene before
   reporting `verified` and saves an emergency pre-restore checkpoint first.
   On transport failure mid-restore, query `restore_status` instead of
   retrying or assuming.
8. **Own the conversation.** `finish` records backend completion only. Deciding
   when the task is conversationaly complete is the adapter's judgment.

## The Pi adapter (reference implementation)

`integrations/pi/artisan/index.ts` registers the seven tools with Pi via
`pi.registerTool`, negotiates with `hello`, confirms destructive approvals via
`ctx.ui.confirm` when a UI exists (Blender panel otherwise), maps `AbortSignal`
to `cancel`, and exposes `/artisan-status`. Configuration is environment-only
(`ARTISAN_BACKEND_URL`, `ARTISAN_TOKEN`/`ARTISAN_TOKEN_PATH`); no secrets are
stored by the backend beyond the 0600 token file, and no model is hardcoded.

## What adapters must NOT do

- Push catalogs into prompts beyond live `tools.list` results.
- Fabricate observations: text-only models may request renders via
  `evaluate(kind=renders)` but must not claim to have seen them; vision
  capability is a runtime property of the agent, not of the backend.
- Guess view roles for reference sheets; pass explicit roles or leave them
  `unassigned_view`.
- Bypass loopback: the backend refuses non-loopback binds unless
  explicitly configured.