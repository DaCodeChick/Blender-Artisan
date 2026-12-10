"""OpenAI-compatible chat client (stdlib only) + background worker.

The blocking `LLMClient.chat()` is used headlessly (tests, CLI). Inside
Blender the `BackgroundLLM` worker performs network I/O on a worker thread;
the main-thread session polls it non-blockingly so the UI never freezes.

API keys are never logged or written to project files.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..core.errors import LLMError, LLMResponseError, LLMTransportError
from .config import LLMConfig
from .parsing import Completion, parse_chat_response
from .streaming import StreamAccumulator, StreamCancelled, stream_chat_chunks


@dataclass
class ChatRequest:
    messages: List[dict]
    tools: Optional[List[dict]] = None
    tool_choice: Optional[Any] = None
    json_mode: bool = False


class LLMClient:
    """Blocking client. Safe to call from a worker thread only."""

    def __init__(self, config: LLMConfig):
        self.config = config

    def _build_payload(self, request: ChatRequest,
                       stream: bool) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": request.messages,
            "max_tokens": self.config.max_output_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "stream": stream,
        }
        if stream and self.config.stream_include_usage:
            payload["stream_options"] = {"include_usage": True}
        if self.config.supports_reasoning_effort and self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        if request.tools:
            if self.config.supports_tools:
                payload["tools"] = request.tools
                if request.tool_choice:
                    payload["tool_choice"] = request.tool_choice
            else:
                # honest degradation: force structured JSON instead of tools
                payload["messages"] = request.messages + [{
                    "role": "system",
                    "content": (
                        "This endpoint does not support native tool calling. "
                        "Respond with a single JSON object only: "
                        '{"tool": "<tool_name>", "arguments": {...}}'
                    ),
                }]
                payload["temperature"] = 0.0
        if request.json_mode and self.config.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def chat(self, request: ChatRequest) -> Completion:
        payload = self._build_payload(request, stream=False)
        body = self._post(payload)
        completion = parse_chat_response(body, self.config)
        return completion

    def chat_stream(self, request: ChatRequest,
                    on_event=None,
                    cancel_event: Optional[threading.Event] = None) -> Completion:
        """Streaming chat over SSE.

        ``on_event(dict)`` is invoked (on the calling worker thread) with
        normalized deltas from StreamAccumulator. Raises StreamCancelled if
        ``cancel_event`` is set; the accumulator state is discarded — the
        caller treats it as a cancelled request, never a partial completion.
        """
        payload = self._build_payload(request, stream=True)
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        req = urllib.request.Request(self.config.chat_url, data=data, headers=headers)
        try:
            resp = urllib.request.urlopen(
                req, timeout=self.config.request_timeout_s)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:  # noqa: BLE001
                pass
            raise LLMTransportError(
                f"Inference endpoint returned HTTP {exc.code}",
                detail=detail, status=exc.code)
        except urllib.error.URLError as exc:
            raise LLMTransportError(
                f"Cannot reach inference endpoint {self.config.base_url}",
                reason=str(exc.reason))

        accumulator = StreamAccumulator()

        def _check(_unused):
            if cancel_event is not None and cancel_event.is_set():
                raise StreamCancelled()

        try:
            with resp:
                for chunk_payload in stream_chat_chunks(resp, self.config,
                                                        on_raw=_check):
                    for event in accumulator.feed(chunk_payload):
                        if on_event is not None:
                            on_event(event)
                    _check(None)
        except StreamCancelled:
            raise
        except (OSError, TimeoutError) as exc:
            # mid-stream disconnect: partial output must not become a completion
            raise LLMTransportError(f"Streaming connection lost: {exc}")
        return accumulator.finalize()

    def _post(self, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        last_error: Optional[LLMError] = None
        for attempt in range(self.config.max_retries + 1):
            req = urllib.request.Request(self.config.chat_url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(
                    req, timeout=self.config.request_timeout_s
                ) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise LLMResponseError(
                        f"Endpoint returned non-JSON body: {raw[:200]!r}", cause=str(exc)
                    )
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:  # noqa: BLE001
                    pass
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.config.max_retries:
                    last_error = LLMTransportError(
                        f"HTTP {exc.code} from inference endpoint", detail=detail
                    )
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise LLMTransportError(
                    f"Inference endpoint returned HTTP {exc.code}",
                    detail=detail, status=exc.code,
                )
            except urllib.error.URLError as exc:
                last_error = LLMTransportError(
                    f"Cannot reach inference endpoint {self.config.base_url}",
                    reason=str(exc.reason),
                )
                if attempt < self.config.max_retries:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise last_error
            except TimeoutError:
                last_error = LLMTransportError(
                    "Inference request timed out",
                    timeout_s=self.config.request_timeout_s,
                )
                if attempt < self.config.max_retries:
                    continue
                raise last_error
            except OSError as exc:
                raise LLMTransportError(f"Network error: {exc}")
        raise last_error or LLMTransportError("Unknown transport failure")

    def probe(self) -> dict:
        """Query /models to check reachability and list served model ids."""
        url = self.config.base_url
        if not url.endswith("/v1"):
            url = url + "/v1"
        url = url + "/models"
        headers = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.config.connect_timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = [m.get("id") for m in body.get("data", []) if isinstance(m, dict)]
            return {"reachable": True, "models": models}
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:  # noqa: BLE001
                pass
            return {"reachable": False,
                    "error": f"HTTP {exc.code} {exc.reason}" + (f" — {detail}" if detail else "")}
        except Exception as exc:  # noqa: BLE001
            return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}


class BackgroundLLM:
    """Threaded wrapper: submit() is non-blocking, poll() never blocks.

    Designed to be driven from a Blender main-thread timer. Stream deltas
    are appended to a lock-guarded event queue; the main thread drains it
    with poll_events() — the UI never reads worker state directly.
    """

    _IDLE = 0
    _RUNNING = 1
    _DONE = 2
    _FAILED = 3
    _CANCELLED = 4

    def __init__(self, client: LLMClient):
        self.client = client
        self._lock = threading.Lock()
        self._state = self._IDLE
        self._request: Optional[ChatRequest] = None
        self._completion: Optional[Completion] = None
        self._error: Optional[LLMError] = None
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._events: list = []          # stream deltas for the UI
        self._stream = False
        self.saw_reasoning = False       # did the endpoint expose reasoning?

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._state in (self._RUNNING,)

    def submit(self, request: ChatRequest, stream: Optional[bool] = None) -> None:
        with self._lock:
            if self._state == self._RUNNING:
                raise LLMError("A request is already in flight")
            self._request = request
            self._completion = None
            self._error = None
            self._error_dict = None
            self._cancel.clear()
            self._events = []
            self.saw_reasoning = False
            # tolerate duck-typed clients (tests) without a config object
            default_stream = bool(
                getattr(getattr(self.client, "config", None),
                        "supports_streaming", False))
            self._stream = default_stream if stream is None else bool(stream)
            self._state = self._RUNNING
        self._thread = threading.Thread(
            target=self._run, args=(request,), daemon=True,
            name="artisan-llm-worker",
        )
        self._thread.start()

    def _emit_event(self, event: dict) -> None:
        with self._lock:
            if event.get("type") == "reasoning":
                self.saw_reasoning = True
            self._events.append(event)

    def poll_events(self) -> list:
        """Drain stream deltas since the last call (main thread)."""
        with self._lock:
            events = self._events
            self._events = []
        return events

    def _run(self, request: ChatRequest) -> None:
        try:
            if self._stream:
                completion = self.client.chat_stream(
                    request, on_event=self._emit_event,
                    cancel_event=self._cancel)
            else:
                completion = self.client.chat(request)
            with self._lock:
                if self._cancel.is_set():
                    self._state = self._CANCELLED
                else:
                    self._completion = completion
                    self._state = self._DONE
        except StreamCancelled:
            with self._lock:
                self._state = self._CANCELLED
        except Exception as exc:  # noqa: BLE001
            from ..core.errors import as_error_dict
            with self._lock:
                if self._cancel.is_set():
                    self._state = self._CANCELLED
                else:
                    self._error = exc if isinstance(exc, LLMError) else None
                    self._error_dict = as_error_dict(exc)
                    self._state = self._FAILED

    def poll(self) -> Optional[dict]:
        """Return None while running; a terminal dict once finished."""
        with self._lock:
            state = self._state
            if state == self._RUNNING:
                return None
            if state == self._IDLE:
                return None
            if state == self._CANCELLED:
                self._state = self._IDLE
                return {"status": "cancelled"}
            if state == self._DONE:
                completion = self._completion
                self._state = self._IDLE
                return {"status": "done", "completion": completion}
            if state == self._FAILED:
                err = getattr(self, "_error_dict", {"code": "E_LLM", "message": "unknown"})
                self._state = self._IDLE
                return {"status": "error", "error": err}
        return None

    def cancel(self) -> None:
        self._cancel.set()

    def shutdown(self) -> None:
        self._cancel.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)