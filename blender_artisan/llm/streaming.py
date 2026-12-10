"""Server-Sent Events (SSE) streaming parser and response accumulator.

Pure python — no bpy, no network. Given the raw byte stream of an
OpenAI-compatible ``/chat/completions`` response with ``stream: true``,
this module:

- splits SSE frames incrementally (tolerating arbitrary chunk boundaries),
- normalizes deltas: content text, reasoning text, fragmented tool calls,
  usage, finish reason,
- finalizes into the same ``Completion`` shape as the non-streaming path.

Reasoning honesty: only text the endpoint actually emits in a recognized
reasoning field is collected. Nothing is ever synthesized. Providers seen
in the wild use different field names; all recognized ones are isolated
here (``delta.reasoning_content``, ``delta.reasoning``, and OpenAI's
``delta.reasoning_summary`` parts).

Fragmented tool calls: deltas carry ``tool_calls[].index`` with partial
``function.name`` / ``function.arguments`` strings. The accumulator
re-assembles per index, then parses the argument JSON with the same
recovery helpers as the non-streaming path.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .parsing import Completion, ToolCall, _recover_json, _safe_json


class SSELineParser:
    """Incremental SSE frame splitter.

    Feed arbitrary byte chunks (any boundary alignment); receive complete
    ``data:`` payload strings. Blank lines delimit events per the SSE spec;
    ``[DONE]`` terminates the stream. Comment lines (``: ...``) are ignored.
    """

    def __init__(self) -> None:
        self._buf = ""
        self.done = False

    def feed(self, chunk: str) -> List[str]:
        """Returns zero or more decoded data payloads from this chunk."""
        if self.done:
            return []
        self._buf += chunk
        payloads: List[str] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.rstrip("\r")
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].lstrip(" ")
            if data == "[DONE]":
                self.done = True
                break
            payloads.append(data)
        return payloads


def _reasoning_text_from_delta(delta: Dict[str, Any]) -> Optional[str]:
    """Extract reasoning text from any recognized provider field.

    Returns None when the delta carries no reasoning content — callers must
    never fabricate any.
    """
    for key in ("reasoning_content", "reasoning"):
        val = delta.get(key)
        if isinstance(val, str) and val:
            return val
    # OpenAI reasoning summaries: list of {type: "summary_text", text: ...}
    summary = delta.get("reasoning_summary")
    if isinstance(summary, list):
        parts = [p.get("text", "") for p in summary
                 if isinstance(p, dict) and isinstance(p.get("text"), str)]
        text = "".join(parts)
        if text:
            return text
    return None


class StreamAccumulator:
    """Accumulates SSE chunk payloads into a single normalized Completion.

    Each ``feed(payload_json_dict)`` returns a list of delta events for the
    UI (never blocking):
      {"type": "content",   "text": str}
      {"type": "reasoning", "text": str}
      {"type": "tool_call", "index": int, "name": str|None}
      {"type": "usage",     "usage": dict}
    """

    def __init__(self) -> None:
        self.content_parts: List[str] = []
        self.reasoning_parts: List[str] = []
        self.saw_reasoning = False
        self.usage: Dict[str, Any] = {}
        self.finish_reason: Optional[str] = None
        # index -> {"id": str, "name": str, "args": str}
        self._tool_calls: Dict[int, Dict[str, str]] = {}
        self._last_tool_index = -1

    def feed(self, payload: Dict[str, Any]) -> List[dict]:
        events: List[dict] = []
        if not isinstance(payload, dict):
            return events
        usage = payload.get("usage")
        if isinstance(usage, dict) and usage:
            self.usage = usage
            events.append({"type": "usage", "usage": usage})
        choices = payload.get("choices")
        if not isinstance(choices, list):
            return events
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                # some servers send "message" instead of "delta" per chunk
                delta = choice.get("message") or {}
            text = delta.get("content")
            if isinstance(text, list):  # content parts
                text = "".join(p.get("text", "") for p in text
                               if isinstance(p, dict))
            if isinstance(text, str) and text:
                self.content_parts.append(text)
                events.append({"type": "content", "text": text})
            reasoning = _reasoning_text_from_delta(delta)
            if reasoning:
                self.saw_reasoning = True
                self.reasoning_parts.append(reasoning)
                events.append({"type": "reasoning", "text": reasoning})
            for item in delta.get("tool_calls") or []:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                if not isinstance(idx, int):
                    idx = self._last_tool_index + 1
                self._last_tool_index = idx
                slot = self._tool_calls.setdefault(
                    idx, {"id": "", "name": "", "args": ""})
                if item.get("id"):
                    slot["id"] = str(item["id"])
                fn = item.get("function") or {}
                if isinstance(fn, dict):
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    frag = fn.get("arguments")
                    if isinstance(frag, str):
                        slot["args"] += frag
                events.append({"type": "tool_call", "index": idx,
                               "name": slot["name"] or None})
            reason = choice.get("finish_reason")
            if isinstance(reason, str) and reason:
                self.finish_reason = reason
        return events

    def finalize(self) -> Completion:
        content = "".join(self.content_parts) or None
        reasoning = "".join(self.reasoning_parts) or None
        calls: List[ToolCall] = []
        for idx in sorted(self._tool_calls):
            slot = self._tool_calls[idx]
            if not slot["name"]:
                continue
            args_raw = slot["args"] or "{}"
            args, ok = _safe_json(args_raw)
            if not ok:
                args, ok = _recover_json(args_raw)
            if not ok or not isinstance(args, dict):
                args = {}
            calls.append(ToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments=args,
                raw_arguments=args_raw,
            ))
        return Completion(
            content=content,
            tool_calls=calls,
            finish_reason=self.finish_reason,
            usage=self.usage,
            reasoning=reasoning,
        )


class StreamCancelled(Exception):
    """Raised inside the streaming loop when cancellation is requested."""


def stream_chat_chunks(response, config, on_raw=None):
    """Iterate an HTTP response object as SSE data payloads.

    ``response`` is a file-like object with ``read(n)`` (urllib response).
    ``on_raw(chunk_str)`` is invoked per chunk for cancellation checks and
    should raise ``StreamCancelled`` to abort. Yields parsed JSON payloads
    (dicts); malformed JSON lines are skipped, never fatal.
    """
    parser = SSELineParser()
    buf = b""
    while True:
        if on_raw is not None:
            on_raw(None)  # lets the caller check cancellation between reads
        chunk = response.read(4096)
        if not chunk:
            break
        buf += chunk
        # decode complete lines only; keep partial trailing bytes buffered
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            text = line.decode("utf-8", errors="replace")
            for payload in parser.feed(text + "\n"):
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue  # malformed frame: skip, keep streaming
                if isinstance(data, dict):
                    yield data
        if parser.done:
            break