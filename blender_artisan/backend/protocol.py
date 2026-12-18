"""Artisan Agent Protocol v1 — wire format, negotiation, error codes.

Pure Python (no bpy): usable by tests, clients, and adapters without Blender.

Transport: JSON records over loopback HTTP (POST /rpc). One request, one
response, correlated by ``id``. Invocation is asynchronous: ``tools.invoke``
returns a request handle (possibly ``awaiting_approval``); outcomes are read
with ``request.get`` and progress with ``events.poll``. This keeps HTTP
requests short, cancellation responsive, and approvals unbounded-safe.

Stable error codes (machine-readable; never stack traces):

- E_PROTOCOL_VERSION  unsupported protocol major version
- E_AUTH              missing/invalid connection token
- E_NOT_FOUND         unknown method / tool / operation / request / approval
- E_VALIDATION        parameter validation failure (field-level details)
- E_CANCELLED         request cancelled before or during execution
- E_TIMEOUT           client wait exceeded; request may still be pending
- E_DUPLICATE         request id reused with different parameters
- E_SHUTDOWN          backend is shutting down
- E_INTERNAL          unexpected server-side failure (message sanitized)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

PROTOCOL_NAME = "artisan-agent-protocol"
PROTOCOL_VERSION = 1

SERVER_VERSION = "0.4.0"  # Milestone 4 backend release line

METHODS = (
    "hello",                # version negotiation + capabilities
    "backend.status",       # transport/queue/approval state
    "tools.list",           # the seven tools with authoritative schemas
    "tools.describe",       # operation schema + registry revision
    "tools.invoke",         # structured call (async handle)
    "request.get",          # outcome of a previously invoked request
    "auth.decide",          # approve/reject a pending approval
    "cancel",               # cancel queued/running/awaiting work
    "events.poll",          # bounded progress-event ring
    "backend.shutdown",     # graceful stop
)

ERROR_CODES = (
    "E_PROTOCOL_VERSION", "E_AUTH", "E_NOT_FOUND", "E_VALIDATION",
    "E_CANCELLED", "E_TIMEOUT", "E_DUPLICATE", "E_SHUTDOWN", "E_INTERNAL",
)

# Capability discovery: what the backend guarantees, independent of adapter.
CAPABILITIES = (
    "tool_schemas",          # seven tools, registry-derived operation schemas
    "schema_revision",       # registry revision for adapter cache invalidation
    "validation_diagnostics",  # field-level E_VALIDATION details
    "validation_nonmutation",  # rejected calls never mutate
    "authorization",         # destructive ops gated by exact-request approval
    "local_approval_fallback",  # Blender panel can decide approvals
    "cancellation",          # queued dropped; running cooperative; honest
    "progress_events",       # bounded server-side event ring
    "checkpoints",           # save/list/restore with project persistence
    "reference_acquisition",  # local file / url / artifact ingestion
    "graceful_shutdown",
)

_JOB_STATES = ("queued", "running", "awaiting_approval", "completed",
               "rejected", "cancelled", "failed")


def make_error(code: str, message: str,
               details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stable, machine-readable error envelope (no stack traces)."""
    if code not in ERROR_CODES:  # pragma: no cover — programming guard
        code = "E_INTERNAL"
    err: Dict[str, Any] = {"code": code, "message": str(message)}
    if details:
        err["details"] = details
    return err


def encode_request(method: str, params: Optional[dict] = None,
                   request_id: str = "r1",
                   client: str = "script") -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL_NAME,
        "version": PROTOCOL_VERSION,
        "id": request_id,
        "client": client,
        "method": method,
        "params": params or {},
    }


def encode_response(request_id: str, result: Optional[dict] = None,
                    error: Optional[dict] = None,
                    revision: Optional[int] = None) -> Dict[str, Any]:
    resp: Dict[str, Any] = {
        "protocol": PROTOCOL_NAME,
        "version": PROTOCOL_VERSION,
        "id": request_id,
        "ok": error is None,
    }
    if result is not None:
        resp["result"] = result
    if error is not None:
        resp["error"] = error
    if revision is not None:
        resp["revision"] = revision
    return resp


def decode_request(raw: Any) -> Dict[str, Any]:
    """Validate an inbound envelope; raises ValueError on malformed input."""
    if not isinstance(raw, dict):
        raise ValueError("envelope must be a JSON object")
    if raw.get("protocol") != PROTOCOL_NAME:
        raise ValueError(f"protocol must be {PROTOCOL_NAME!r}")
    version = raw.get("version")
    if not isinstance(version, int) or version != PROTOCOL_VERSION:
        raise ValueError(f"unsupported protocol version {version!r}")
    method = raw.get("method")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if not isinstance(raw.get("id"), str) or not raw.get("id"):
        raise ValueError("request id must be a non-empty string")
    params = raw.get("params")
    if params is not None and not isinstance(params, dict):
        raise ValueError("params must be an object")
    client = raw.get("client")
    if client is not None and not isinstance(client, str):
        raise ValueError("client must be a string")
    return {"id": raw["id"], "method": method, "params": params or {},
            "client": client or "anonymous"}


def job_state_ok(state: str) -> bool:
    return state in _JOB_STATES


def job_states() -> List[str]:
    return list(_JOB_STATES)