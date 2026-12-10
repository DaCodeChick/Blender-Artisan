"""Response normalization and recovery from malformed model output.

Local runtimes vary widely: some emit native tool_calls, some dump JSON in
content, some wrap JSON in prose or markdown fences. This module converts
all of that into one normalized shape and recovers structured calls where
practical — otherwise it reports a clean, retryable error.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .config import LLMConfig
from ..core.errors import LLMResponseError

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    raw_arguments: str = ""


@dataclass
class Completion:
    content: Optional[str]
    tool_calls: List[ToolCall] = field(default_factory=list)
    finish_reason: Optional[str] = None
    recovered: bool = False          # True if we had to repair malformed output
    recovery_note: Optional[str] = None
    usage: dict = field(default_factory=dict)
    # Reasoning text only when the endpoint actually exposed it (streaming
    # deltas or message.reasoning_content/reasoning). Never synthesized.
    reasoning: Optional[str] = None


def parse_chat_response(response_json: dict, config: LLMConfig) -> Completion:
    """Normalize a chat.completions response body into a Completion."""
    try:
        choice = response_json["choices"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMResponseError("Malformed chat response: no choices", response=str(exc))

    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        # some runtimes return content parts; keep only text
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        ) or None
    finish_reason = choice.get("finish_reason")

    tool_calls = _parse_native_tool_calls(message.get("tool_calls"))

    # non-streaming reasoning exposure (DeepSeek/OpenRouter style fields)
    reasoning = None
    for key in ("reasoning_content", "reasoning"):
        val = message.get(key)
        if isinstance(val, str) and val:
            reasoning = val
            break
    if reasoning is None:
        summary = message.get("reasoning_summary")
        if isinstance(summary, list):
            parts = [p.get("text", "") for p in summary
                     if isinstance(p, dict) and isinstance(p.get("text"), str)]
            joined = "".join(parts)
            reasoning = joined or None

    if not tool_calls and content:
        recovered_calls, note = _recover_tool_calls_from_content(content)
        if recovered_calls:
            return Completion(
                content=_strip_recovered_json(content),
                tool_calls=recovered_calls,
                finish_reason=finish_reason,
                recovered=True,
                recovery_note=note,
                usage=response_json.get("usage") or {},
                reasoning=reasoning,
            )

    return Completion(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=response_json.get("usage") or {},
        reasoning=reasoning,
    )


def _parse_native_tool_calls(raw: Any) -> List[ToolCall]:
    calls: List[ToolCall] = []
    if not raw:
        return calls
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        args_raw = fn.get("arguments") or "{}"
        args, ok = _safe_json(args_raw)
        if not ok:
            # attempt brace-matching recovery
            args, ok = _recover_json(args_raw)
        if not ok or not isinstance(args, dict):
            args = {}
        calls.append(ToolCall(
            id=item.get("id") or f"call_{i}",
            name=name,
            arguments=args if isinstance(args, dict) else {},
            raw_arguments=args_raw if isinstance(args_raw, str) else str(args_raw),
        ))
    return calls


def _safe_json(text: str):
    try:
        return json.loads(text), True
    except (json.JSONDecodeError, TypeError):
        return None, False


def _recover_json(text: str):
    """Extract the first balanced JSON object from noisy text."""
    if not isinstance(text, str):
        return None, False
    stripped = text.strip()
    # markdown fence first
    m = _FENCE_RE.search(stripped)
    if m:
        val, ok = _safe_json(m.group(1))
        if ok:
            return val, True
    # brace matching, honoring strings
    start = stripped.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for end in range(start, len(stripped)):
            ch = stripped[end]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    val, ok = _safe_json(stripped[start:end + 1])
                    if ok:
                        return val, True
                    # trailing-comma tolerance
                    val = _try_lenient(stripped[start:end + 1])
                    if val is not None:
                        return val, True
                    break
        start = stripped.find("{", start + 1)
    return None, False


def _try_lenient(text: str):
    """Remove trailing commas — a very common local-model JSON slip."""
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    val, ok = _safe_json(cleaned)
    return val if ok else None


def _recover_tool_calls_from_content(content: str):
    """Recover a tool call from JSON dumped into content.

    Accepts shapes like:
      {"tool": "name", "arguments": {...}} / {"operation": ..., "parameters": ...}
      [{"name": ..., "arguments": ...}]
      {"name": ..., "parameters": ...}
    """
    payload, ok = _recover_json(content)
    if not ok:
        return [], None
    candidates: List[tuple] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                candidates.append(item)
    elif isinstance(payload, dict):
        candidates.append(payload)

    calls: List[ToolCall] = []
    for item in candidates:
        name = item.get("tool") or item.get("name") or item.get("operation")
        if not isinstance(name, str) or not name:
            continue
        args = item.get("arguments")
        if not isinstance(args, dict):
            args = item.get("parameters")
        if not isinstance(args, dict):
            # flatten: everything except name/tool keys is the arguments
            args = {k: v for k, v in item.items()
                    if k not in ("tool", "name", "operation", "arguments", "parameters")}
        calls.append(ToolCall(id=f"recovered_{len(calls)}", name=name,
                              arguments=args, raw_arguments=json.dumps(args)))
    if calls:
        return calls, "Recovered structured tool call from model text output"
    return [], None


def _strip_recovered_json(content: str) -> Optional[str]:
    """Remove the recovered JSON blob from the visible content, if obvious."""
    if not content:
        return content
    m = _FENCE_RE.search(content)
    if m and _recover_json(content)[1]:
        cleaned = (content[:m.start()] + content[m.end():]).strip()
        return cleaned or None
    if content.strip().startswith("{") or content.strip().startswith("["):
        return None
    return content


def build_tool_result_message(tool_call_id: str, result_dict: dict,
                              images: Optional[List[dict]] = None) -> dict:
    """Tool message envelope; images (data URLs) ride along for vision models."""
    text = json.dumps(result_dict, ensure_ascii=False)
    if not images:
        return {"role": "tool", "tool_call_id": tool_call_id, "content": text}
    content: List[dict] = [{"type": "text", "text": text}]
    content.extend({"type": "image_url", "image_url": {"url": url}} for url in images)
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}