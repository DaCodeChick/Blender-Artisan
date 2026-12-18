"""Loopback HTTP transport for the Artisan Agent Protocol (M4 §5).

Threading model (AGENTS.md compliant):
- A daemon ``ThreadingHTTPServer`` thread accepts loopback connections and
  answers read-only / pure-python methods directly.
- ``tools.invoke`` enqueues a bounded job; Blender's main thread executes it
  from a ``bpy.app.timers`` tick (the existing main-thread mechanism). No bpy
  access ever happens on a transport thread.
- Cancellation: queued jobs are dropped before start; jobs awaiting approval
  are rejected; a running job completes honestly (bpy handlers are not
  preemptible) and the result carries ``cancelled_during_execution``.
- Approvals are tied to the exact request digest; there is no implicit
  approval on missing responses, and reconnection does not bypass them.
- Duplicate requests (same client + id) replay the cached response; id reuse
  with different parameters is refused with E_DUPLICATE.
- No subprocesses are spawned; shutdown joins the server thread and removes
  the token file.
"""

from __future__ import annotations

import hashlib
import json
import queue
import secrets
import threading
import time
import uuid
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

import bpy

from .protocol import (PROTOCOL_NAME, PROTOCOL_VERSION, SERVER_VERSION,
                       CAPABILITIES, decode_request, encode_response,
                       make_error)

MAX_BODY_BYTES = 24 * 1024 * 1024   # bounded request size (artifact transfers)
MAX_QUEUE = 32                      # bounded job queue
MAX_EVENTS = 512                    # bounded progress ring
MAX_DEDUP = 256                     # bounded duplicate-response cache
DEFAULT_REQUEST_TIMEOUT = 60.0      # seconds a handler waits for a job

_LOOPBACK = ("127.0.0.1", "localhost", "::1")


class _Job:
    __slots__ = ("request_id", "client", "tool", "arguments", "digest",
                 "state", "result", "event", "cancel_flag", "approval_id",
                 "queued_at")

    def __init__(self, request_id: str, client: str, tool: str,
                 arguments: dict, digest: str):
        self.request_id = request_id
        self.client = client
        self.tool = tool
        self.arguments = arguments
        self.digest = digest
        self.state = "queued"
        self.result: Optional[dict] = None
        self.event = threading.Event()
        self.cancel_flag = False
        self.approval_id: Optional[str] = None
        self.queued_at = time.monotonic()


class BackendTransport:
    def __init__(self, service, project_dir: str,
                 request_timeout: float = DEFAULT_REQUEST_TIMEOUT):
        self.service = service
        self.project_dir = project_dir
        self.request_timeout = request_timeout
        self._queue: "queue.Queue[_Job]" = queue.Queue(maxsize=MAX_QUEUE)
        self._jobs: Dict[str, _Job] = {}
        self._approvals: Dict[str, _Job] = {}
        self._events: deque = deque(maxlen=MAX_EVENTS)
        self._seq = 0
        self._dedup: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._token = ""
        self._token_path = ""
        self._stop_requested = False
        self._timer_registered = False
        # Process generation: changes on every backend (re)start so agents
        # can detect that a restarted backend is not the one they talked to.
        self.generation = uuid.uuid4().hex[:12]
        self.started_at = 0.0
        self.port = 0

    # -- lifecycle -----------------------------------------------------------

    def start(self, bind: str = "127.0.0.1", port: int = 8765,
              allow_non_loopback: bool = False) -> dict:
        if bind not in _LOOPBACK and not allow_non_loopback:
            raise ValueError(
                "refusing to bind a non-loopback address without explicit "
                "backend_expose_non_loopback configuration")
        self._token = secrets.token_urlsafe(32)
        self._token_path = f"{self.project_dir}/backend.token"
        with open(self._token_path, "w", encoding="utf-8") as fh:
            fh.write(self._token)
        try:
            import os
            os.chmod(self._token_path, 0o600)
        except OSError:
            pass
        self._server = ThreadingHTTPServer((bind, port),
                                           self._make_handler())
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="artisan-backend",
            daemon=True)
        self._thread.start()
        self.started_at = time.monotonic()
        self._push("transport_started",
                   {"port": self.port, "bind": bind,
                    "protocol": f"{PROTOCOL_NAME}/{PROTOCOL_VERSION}"})
        self._ensure_timer()
        return {"port": self.port, "bind": bind, "token_path": self._token_path,
                "protocol": PROTOCOL_VERSION}

    def stop(self) -> None:
        self._stop_requested = True
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:  # noqa: BLE001
                pass
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if threading.current_thread() is threading.main_thread():
            self._unregister_timer()
        # reject anything still pending so no client hangs
        with self._lock:
            pending = list(self._jobs.values())
        for job in pending:
            if job.state in ("queued", "awaiting_approval", "running"):
                job.state = "cancelled"
                job.result = {"status": "cancelled",
                              "error": make_error(
                                  "E_SHUTDOWN", "backend shutting down")}
                job.event.set()
        try:
            import os
            if self._token_path:
                os.remove(self._token_path)
        except OSError:
            pass
        self._push("transport_stopped", {})

    @property
    def running(self) -> bool:
        return self._server is not None

    # -- HTTP ------------------------------------------------------------------

    def _make_handler(self):
        transport = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # quiet; ui_log owns diagnostics
                pass

            def do_POST(self):  # noqa: N802 — stdlib naming
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY_BYTES:
                    self._respond(413, {"ok": False, "error": make_error(
                        "E_INTERNAL", "request body too large")})
                    return
                raw = self.rfile.read(length) if length else b""
                token = self.headers.get("X-Artisan-Token") or ""
                if token != transport._token:
                    self._respond(401, {"ok": False, "error": make_error(
                        "E_AUTH", "invalid or missing token")})
                    return
                try:
                    envelope = decode_request(json.loads(raw.decode("utf-8")))
                except Exception as exc:  # noqa: BLE001
                    self._respond(400, make_error("E_INTERNAL",
                                                  f"malformed request: {exc}"))
                    return
                try:
                    status, payload = transport._dispatch(envelope)
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    # _dispatch returns already-encoded envelopes; only an
                    # unexpected escape from its internals reaches here
                    status, payload = 200, {"protocol": "artisan-agent-protocol",
                                            "version": 1, "id": envelope["id"],
                                            "ok": False,
                                            "error": make_error(
                                                "E_INTERNAL",
                                                f"internal error: "
                                                f"{type(exc).__name__}")}
                self._respond(status, payload)

            def _respond(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler

    def _dispatch(self, env: dict):
        method, params = env["method"], env["params"]
        rid = env["id"]
        if method == "hello":
            return 200, encode_response(
                rid, result={
                    "protocol": PROTOCOL_NAME,
                    "version": PROTOCOL_VERSION,
                    "server_version": SERVER_VERSION,
                    "capabilities": list(CAPABILITIES),
                    "registry_revision": self.service.registry.revision,
                    "generation": self.generation,
                    "client": params.get("client", env["client"]),
                }, revision=self.service.registry.revision)
        if method == "backend.status":
            with self._lock:
                states = {}
                for job in self._jobs.values():
                    states[job.state] = states.get(job.state, 0) + 1
            return 200, encode_response(rid, result={
                "running": self.running,
                "port": self.port,
                "protocol": f"{PROTOCOL_NAME}/{PROTOCOL_VERSION}",
                "server_version": SERVER_VERSION,
                "queue_depth": self._queue.qsize(),
                "job_states": states,
                "pending_approvals": len(self._approvals),
                "generation": self.generation,
                "connected_clients": sorted({j.client for j in
                                              self._jobs.values()}),
                "uptime_s": round(time.monotonic() - self.started_at, 2)
                if self.started_at else None,
            })
        if method == "tools.list":
            return 200, encode_response(
                rid, result={"tools": self.service.tools_list()},
                revision=self.service.registry.revision)
        if method == "tools.describe":
            try:
                schema = self.service.describe_operation(params["operation"])
            except Exception as exc:  # noqa: BLE001
                from ..core.errors import as_error_dict
                err = as_error_dict(exc)
                status = 200
                return status, encode_response(
                    rid, error=make_error(
                        err.get("code", "E_INTERNAL")
                        if err.get("code") in ("E_NOT_FOUND",)
                        else "E_INTERNAL",
                        err.get("message", "unknown operation")))
            return 200, encode_response(rid, result={"schema": schema},
                                        revision=self.service.registry.revision)
        if method == "events.poll":
            after = int(params.get("after", 0))
            events = [e for e in self._events if e["seq"] > after]
            return 200, encode_response(rid, result={
                "events": events, "last_seq": self._seq})
        if method == "cancel":
            return self._handle_cancel(rid, params)
        if method == "auth.decide":
            return self._handle_decide(rid, params)
        if method == "request.get":
            job = self._jobs.get(params.get("request_id", ""))
            if job is None:
                return 200, encode_response(
                    rid, error=make_error("E_NOT_FOUND", "unknown request"))
            return 200, encode_response(rid, result=self._snapshot(job))
        if method == "tools.invoke":
            return self._handle_invoke(rid, env["client"], params)
        if method == "backend.shutdown":
            threading.Thread(target=self.stop, daemon=True).start()
            return 200, encode_response(
                rid, result={"stopping": True,
                             "note": "graceful shutdown initiated"})
        return 200, encode_response(
            rid, error=make_error("E_NOT_FOUND", f"unknown method {method}"))

    # -- invoke / approvals / cancellation --------------------------------------

    def _handle_invoke(self, rid: str, client: str, params: dict):
        if self._stop_requested:
            return 200, encode_response(
                rid, error=make_error("E_SHUTDOWN", "backend is shutting down"))
        tool = params.get("tool", "")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return 200, encode_response(
                rid, error=make_error("E_INTERNAL",
                                      "arguments must be an object"))
        digest = hashlib.sha1(
            json.dumps(arguments, sort_keys=True).encode("utf-8")).hexdigest()
        key = (client, rid)
        with self._lock:
            cached = self._dedup.get(key)
            if cached is not None and cached[1] is not None:
                cached_digest, cached_response = cached
                if cached_digest == digest:
                    return 200, json.loads(json.dumps(cached_response))
                return 200, encode_response(
                    rid, error=make_error(
                        "E_DUPLICATE",
                        "request id reused with different parameters"))
            if self._queue.full():
                return 200, encode_response(
                    rid, error=make_error(
                        "E_INTERNAL", "backend queue full; retry later"))
            job = _Job(rid, client, tool, arguments, digest)
            self._jobs[rid] = job
            if self.service.is_destructive(tool, arguments):
                job.state = "awaiting_approval"
                job.approval_id = f"ap_{len(self._approvals) + 1}_{rid}"
                self._approvals[job.approval_id] = job
            else:
                try:
                    self._queue.put_nowait(job)
                except queue.Full:  # pragma: no cover — race guard
                    self._jobs.pop(rid, None)
                    return 200, encode_response(
                        rid, error=make_error("E_INTERNAL",
                                              "backend queue full"))
            response = encode_response(rid, result=self._snapshot(job))
            self._dedup[key] = (digest, response)
            while len(self._dedup) > MAX_DEDUP:
                self._dedup.popitem(last=False)
        if job.state == "awaiting_approval":
            self._push("approval_requested",
                       {"approval_id": job.approval_id, "request_id": rid,
                        "tool": tool, "arguments": arguments})
        else:
            self._push("request_queued", {"request_id": rid, "tool": tool})
        return 200, json.loads(json.dumps(response))

    def _handle_decide(self, rid: str, params: dict):
        approval_id = params.get("approval_id", "")
        decision = params.get("decision", "")
        with self._lock:
            job = self._approvals.pop(approval_id, None)
        if job is None:
            return 200, encode_response(
                rid, error=make_error("E_NOT_FOUND",
                                      "unknown or already-decided approval"))
        if decision == "approve":
            job.state = "queued"
            job.approval_id = None
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                job.state = "failed"
                job.result = {"status": "failed",
                              "error": make_error("E_INTERNAL",
                                                  "queue full on approval")}
                job.event.set()
            self._push("approval_decided",
                       {"approval_id": approval_id, "decision": "approve",
                        "request_id": job.request_id})
        elif decision == "reject":
            job.state = "rejected"
            job.result = {"status": "rejected",
                          "reason": params.get("reason", "rejected by user")}
            job.event.set()
            self._push("approval_decided",
                       {"approval_id": approval_id, "decision": "reject",
                        "request_id": job.request_id})
        else:
            return 200, encode_response(
                rid, error=make_error("E_INTERNAL",
                                      "decision must be approve or reject"))
        return 200, encode_response(rid, result={"state": job.state})

    def _handle_cancel(self, rid: str, params: dict):
        job = self._jobs.get(params.get("request_id", ""))
        if job is None:
            return 200, encode_response(
                rid, error=make_error("E_NOT_FOUND", "unknown request"))
        if job.state == "queued":
            job.cancel_flag = True
            state = "cancel_queued"
        elif job.state == "awaiting_approval":
            with self._lock:
                self._approvals.pop(job.approval_id, None)
            job.state = "rejected"
            job.result = {"status": "rejected", "reason": "cancelled by user"}
            job.event.set()
            state = "rejected"
        elif job.state == "running":
            job.cancel_flag = True  # cooperative; honest note at completion
            state = "cancel_requested_during_execution"
        else:
            state = job.state
        self._push("request_cancelled",
                   {"request_id": job.request_id, "semantics": state})
        return 200, encode_response(rid, result={"state": state})

    def _snapshot(self, job: _Job) -> dict:
        snap = {"request_id": job.request_id, "state": job.state,
                "tool": job.tool}
        if job.approval_id:
            snap["approval_id"] = job.approval_id
        if job.result is not None:
            snap["result"] = job.result
        return snap

    # -- main-thread execution --------------------------------------------------

    def _ensure_timer(self) -> None:
        if not self._timer_registered:
            bpy.app.timers.register(self._pump, first_interval=0.05)
            self._timer_registered = True

    def _unregister_timer(self) -> None:
        if self._timer_registered:
            try:
                bpy.app.timers.unregister(self._pump)
            except Exception:  # noqa: BLE001 — already gone
                pass
            self._timer_registered = False

    def _pump(self) -> Optional[float]:
        """Main-thread job pump. One bounded slice per tick; never raises."""
        if self._stop_requested:
            self._unregister_timer()
            return None
        try:
            slice_end = time.monotonic() + 0.2
            while time.monotonic() < slice_end:
                try:
                    job = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._execute(job)
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._push("pump_error", {"note": "see console traceback"})
        if not self._queue.empty():
            return 0.0
        return 0.05

    def _execute(self, job: _Job) -> None:
        if job.cancel_flag:
            job.state = "cancelled"
            job.result = {"status": "cancelled",
                          "error": make_error("E_CANCELLED",
                                              "cancelled before execution")}
            job.event.set()
            self._push("request_finished",
                       {"request_id": job.request_id, "state": "cancelled"})
            return
        job.state = "running"
        started = time.monotonic()
        self._push("request_started",
                   {"request_id": job.request_id, "tool": job.tool})
        try:
            result = self.service.invoke(job.tool, job.arguments, meta={
                "request_id": job.request_id, "client": job.client})
        except Exception as exc:  # noqa: BLE001 — handler-level failure
            import traceback
            traceback.print_exc()
            result = {"ok": False, "operation": job.tool,
                      "error": make_error("E_INTERNAL",
                                          f"execution failed: "
                                          f"{type(exc).__name__}")}
        ok = bool(result.get("ok"))
        if job.cancel_flag:
            result = dict(result)
            result["cancelled_during_execution"] = True
            result["note"] = ("Cancellation arrived after execution started; "
                              "the operation completed because bpy handlers "
                              "are not preemptible mid-call.")
        job.result = result
        job.state = "completed" if ok else "failed"
        job.event.set()
        self._push("request_finished", {
            "request_id": job.request_id, "tool": job.tool,
            "ok": ok, "duration_s": round(time.monotonic() - started, 3),
            "error_code": (result.get("error") or {}).get("code"),
        })

    # -- events -------------------------------------------------------------------

    def _push(self, kind: str, data: dict) -> None:
        with self._lock:
            self._seq += 1
            self._events.append({"seq": self._seq, "ts": time.time(),
                                 "kind": kind, "data": data})


# ---------------------------------------------------------------------------
# module-level lifecycle (wired from addon prefs / UI / register)
# ---------------------------------------------------------------------------

_transport: Optional[BackendTransport] = None


def get_transport() -> Optional[BackendTransport]:
    return _transport


def create_service():
    """Build the ModelingService over live Blender services (same context the
    native session used, minus the session)."""
    from .service import ModelingService
    from ..bridge import addon_prefs, register_ops
    from ..bridge.services import (BlenderContext, CheckpointService,
                                   RenderService, SceneService,
                                   default_project_dir)
    from ..core.project import ProjectState
    from ..core.restore import RestoreStore

    prefs = addon_prefs.get_prefs()
    project_dir = prefs.project_dir or default_project_dir()
    # M4.2 reconciliation: a restore interrupted by a process restart is
    # recorded as indeterminate — never retried, never assumed successful.
    reconciled = RestoreStore(project_dir).reconcile_interrupted()
    if reconciled:
        try:
            from ..bridge import ui_log
            for txn in reconciled:
                ui_log.push(
                    f"Restore {txn.id} (checkpoint {txn.checkpoint_id}) was "
                    f"interrupted by a backend restart; outcome unknown, "
                    f"not retried", "error")
        except Exception:  # noqa: BLE001 — diagnostics never block startup
            pass
    project = ProjectState.load(project_dir)
    scene_svc = SceneService()
    render_svc = RenderService(project_dir)
    cp_svc = CheckpointService(project, project_dir)
    registry = register_ops.get_registry()
    ctx = BlenderContext(
        scene=scene_svc, render=render_svc, checkpoints=cp_svc,
        project=project, registry=registry, project_dir=project_dir,
        # M4 §10: vision capability is a property of the EXTERNAL agent, not
        # of the backend. The backend never evaluates images itself; it only
        # exposes render paths for the agent to decide about.
        config={"vision": False},
    )
    return ModelingService(ctx)


def invoke_now(envelope: dict) -> dict:
    """Non-blocking dispatch for tests/scripts (returns the request handle)."""
    tp = _transport
    if tp is None:
        raise RuntimeError("backend transport is not running")
    status, response = tp._handle_invoke(
        envelope.get("id") or f"local_{id(envelope)}",
        envelope.get("client", "local"), envelope.get("params") or {})
    return response.get("result") or response.get("error") or {}


def start(allow_non_loopback: bool = False, port: Optional[int] = None,
          bind: str = "127.0.0.1") -> dict:
    global _transport
    if _transport is not None and _transport.running:
        return {"already_running": True, "port": _transport.port}
    service = create_service()
    from ..bridge import addon_prefs
    prefs = addon_prefs.get_prefs()
    transport = BackendTransport(
        service, prefs.project_dir or _default_dir(),
        request_timeout=float(prefs.backend_request_timeout))
    info = transport.start(bind=bind,
                           port=port or int(prefs.backend_port),
                           allow_non_loopback=allow_non_loopback)
    _transport = transport
    return info


def stop() -> None:
    global _transport
    if _transport is not None:
        _transport.stop()
        _transport = None


def _default_dir() -> str:
    from ..bridge.services import default_project_dir
    return default_project_dir()


def shutdown() -> None:
    stop()