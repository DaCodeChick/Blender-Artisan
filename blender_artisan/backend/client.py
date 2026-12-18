"""Scripted loopback client for the Artisan Agent Protocol (M4 §5/§15).

Pure stdlib. Used by deterministic tests and as the reference implementation
for the adapter contract; the Pi adapter performs the same calls over fetch.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from .protocol import encode_request


class BackendError(Exception):
    def __init__(self, code: str, message: str, details: Optional[dict] = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details or {}


class ArtisanBackendClient:
    def __init__(self, base_url: str, token: str, client: str = "script",
                 timeout: float = 10.0):
        self.base_url = base_url.rstrip("/") + "/rpc"
        self.token = token
        self.client = client
        self.timeout = timeout
        self._seq = 0

    # -- plumbing -----------------------------------------------------------

    def _next_id(self, prefix: str = "r") -> str:
        self._seq += 1
        return f"{prefix}{self._seq}"

    def _post(self, method: str, params: Optional[dict] = None,
              request_id: Optional[str] = None) -> dict:
        rid = request_id or self._next_id()
        body = encode_request(method, params, request_id=rid, client=self.client)
        req = urllib.request.Request(
            self.base_url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "X-Artisan-Token": self.token},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # 4xx/5xx carry JSON envelopes
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except ValueError:
                raise BackendError("E_INTERNAL",
                                   f"HTTP {exc.code}: {raw[:200]}") from exc
        except urllib.error.URLError as exc:
            raise BackendError("E_NOT_FOUND", f"unreachable backend: {exc}") from exc

    def _call(self, method: str, params: Optional[dict] = None,
              request_id: Optional[str] = None) -> dict:
        resp = self._post(method, params, request_id=request_id)
        if not resp.get("ok"):
            err = resp.get("error") or {}
            raise BackendError(err.get("code", "E_INTERNAL"),
                               err.get("message", ""), err.get("details"))
        return resp.get("result") or {}

    # -- protocol surface ------------------------------------------------------

    def hello(self) -> dict:
        return self._call("hello", {"client": self.client})

    def status(self) -> dict:
        return self._call("backend.status")

    def tools_list(self) -> list:
        return self._call("tools.list").get("tools", [])

    def describe(self, operation: str) -> dict:
        return self._call("tools.describe", {"operation": operation})

    def events(self, after: int = 0) -> list:
        return self._call("events.poll", {"after": after}).get("events", [])

    def invoke(self, tool: str, arguments: dict,
               request_id: Optional[str] = None) -> dict:
        """Submit an invocation; returns the immediate handle/response."""
        return self._call("tools.invoke",
                          {"tool": tool, "arguments": arguments},
                          request_id=request_id)

    def request_get(self, request_id: str) -> dict:
        return self._call("request.get", {"request_id": request_id})

    def decide(self, approval_id: str, decision: str,
               reason: str = "") -> dict:
        return self._call("auth.decide",
                          {"approval_id": approval_id, "decision": decision,
                           "reason": reason})

    def cancel(self, request_id: str) -> dict:
        return self._call("cancel", {"request_id": request_id})

    def shutdown(self) -> dict:
        return self._call("backend.shutdown")

    # -- convenience ------------------------------------------------------------

    def wait_for(self, request_id: str, timeout: float = 30.0,
                 poll: float = 0.05) -> dict:
        """Poll request.get until a terminal state or timeout (E_TIMEOUT)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snap = self.request_get(request_id)
            state = snap.get("state")
            if state in ("completed", "rejected", "cancelled", "failed"):
                return snap
            if state == "awaiting_approval":
                snap["awaiting_approval"] = True
                return snap
            time.sleep(poll)
        raise BackendError("E_TIMEOUT",
                           f"request {request_id} not terminal within {timeout}s")

    def call_tool(self, tool: str, arguments: dict,
                  timeout: float = 30.0) -> dict:
        """invoke + wait; returns {state, result|error, ...} handle snapshot."""
        handle = self.invoke(tool, arguments)
        rid = handle.get("request_id")
        if handle.get("state") in ("completed", "rejected", "cancelled",
                                   "failed"):
            return handle
        return self.wait_for(rid, timeout=timeout)