"""Pure conversation renderer for the Artisan chat workspace.

Takes structured timeline entries (from AgentSession events) plus live
status and returns the full text rendered into the chat Text datablock.
No bpy — fully unit-testable.

Honesty rules encoded here:
- Reasoning is shown only when timeline/live data actually carries it.
  When the endpoint exposed none for the whole conversation, the header
  says so explicitly instead of pretending.
- Tool entries always show name, arguments, status, duration; verbose
  mode adds the full structured payload.
"""

from __future__ import annotations

import json
from typing import List, Optional

RULE_W = 64


def _rule(char: str = "─", width: int = RULE_W) -> str:
    return char * width


def _fmt_json(obj, indent: str = "   ", limit: int = 400) -> str:
    try:
        text = json.dumps(obj, ensure_ascii=False, indent=1)
    except (TypeError, ValueError):
        text = str(obj)
    lines = text.splitlines()
    if len(lines) > 12:
        lines = lines[:12] + ["   … (truncated — enable Verbose Details "
                              "for more)"]
    return ("\n").join(indent + ln for ln in lines)[:4000]


def render_chat(entries: List[dict],
                *,
                model: str = "",
                effort: str = "",
                state: str = "idle",
                activity: str = "",
                elapsed_s: Optional[float] = None,
                iterations: int = 0,
                max_iterations: int = 0,
                context_tokens_est: Optional[int] = None,
                context_window: Optional[int] = None,
                queued_count: int = 0,
                live: Optional[dict] = None,
                reasoning_available: Optional[bool] = None,
                verbose: bool = False,
                restored_note: Optional[str] = None) -> str:
    """Render the full chat text.

    entries: committed timeline items, each {"kind": ...} as emitted by
    AgentSession events (user/assistant/tool/approval/log/error/state).
    live: in-flight buffer {"content": str, "reasoning": str} or None.
    """
    out: List[str] = []
    out.append(_rule("═"))
    out.append(" Artisan Chat")
    status_bits = [f"state: {state}"]
    if elapsed_s is not None and state in ("requesting", "executing"):
        status_bits.append(f"{elapsed_s:.0f}s")
    if model:
        status_bits.append(f"model: {model}")
    if effort:
        status_bits.append(f"effort: {effort}")
    out.append(" · ".join(status_bits))
    usage_bits = []
    if iterations and max_iterations:
        usage_bits.append(f"iter {iterations}/{max_iterations}")
    if context_tokens_est is not None and context_window:
        usage_bits.append(f"ctx ≈{context_tokens_est}/{context_window} tok")
    if queued_count:
        usage_bits.append(f"queued: {queued_count}")
    if activity:
        usage_bits.append(activity)
    if usage_bits:
        out.append(" · ".join(usage_bits))
    if reasoning_available is False:
        out.append("reasoning: endpoint does not expose reasoning content")
    if restored_note:
        out.append(restored_note)
    out.append(_rule("═"))

    for entry in entries:
        out.append("")
        _render_entry(out, entry, verbose=verbose)

    if live and (live.get("content") or live.get("reasoning")):
        out.append("")
        out.append(_render_assistant(live.get("reasoning"),
                                     live.get("content"),
                                     streaming=True, verbose=verbose))

    return "\n".join(out) + "\n"


def _render_entry(out: List[str], entry: dict, verbose: bool) -> None:
    kind = entry.get("kind")
    text = entry.get("message", "")
    data = entry.get("data") or {}
    if kind == "user":
        out.append("▌ You " + _rule("─", max(0, RULE_W - 6)))
        for line in str(text).splitlines() or [""]:
            out.append(f"│ {line}")
    elif kind == "assistant":
        out.append("◆ Assistant " + _rule("─", max(0, RULE_W - 12)))
        out.append(_render_assistant(data.get("reasoning"),
                                     data.get("text") or text,
                                     streaming=False, verbose=verbose,
                                     usage=data.get("usage")))
    elif kind == "tool":
        _render_tool(out, data, verbose=verbose)
    elif kind == "approval":
        out.append("⚠ APPROVAL REQUIRED " + _rule("─", RULE_W - 20))
        out.append(f"  {text}")
        if data:
            out.append(_fmt_json(data))
        out.append("  → use Approve / Reject in the Artisan panel")
    elif kind == "error":
        out.append(f"✗ {text}")
    elif kind == "state":
        out.append(f"  · {text}")
    elif kind == "finish":
        out.append("✔ Finished " + _rule("─", RULE_W - 11))
        out.append(f"  {text}")
    else:  # log and anything else: quiet status line
        out.append(f"  · {text}")


def _render_tool(out: List[str], data: dict, verbose: bool = False) -> None:
    name = data.get("operation") or data.get("tool") or "?"
    ok = data.get("ok")
    mark = "✓" if ok else "✗"
    dur = data.get("duration_s")
    dur_s = f" {dur}s" if dur is not None else ""
    out.append(f"⚙ {name}  {mark}{dur_s}")
    if data.get("arguments"):
        args = {k: v for k, v in data["arguments"].items()
                if k in ("operation", "parameters", "target", "kind",
                         "namespace", "query", "action", "label")}
        out.append("   args: " + _one_line(args or data["arguments"]))
    if not ok:
        err = data.get("error") or {}
        out.append(f"   error: {err.get('code', '?')}: {err.get('message', '')}")
        if err.get("details"):
            out.append(_fmt_json(err["details"]))
    elif data.get("summary"):
        out.append(f"   {data['summary']}")
    if verbose and data.get("payload") is not None:
        out.append("   full payload:")
        out.append(_fmt_json(data["payload"], indent="     "))


def _render_assistant(reasoning: Optional[str], content: Optional[str],
                      streaming: bool, verbose: bool,
                      usage: Optional[dict] = None) -> str:
    parts: List[str] = []
    if reasoning:
        parts.append("  [reasoning — exposed by endpoint]")
        for line in str(reasoning).splitlines():
            parts.append(f"  … {line}")
    body = content or ""
    if streaming and not body:
        parts.append("  …")
    for line in (body.splitlines() or [""]) if body else []:
        parts.append(f"  {line}")
    if not body and not reasoning:
        parts.append("  …")
    if usage:
        parts.append(f"  [usage: {_one_line(usage)}]")
    return "\n".join(parts)


def _one_line(obj) -> str:
    try:
        text = json.dumps(obj, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(obj)
    return text.replace("\n", " ")


def estimate_context_tokens(messages: List[dict]) -> int:
    """Rough token estimate (≈4 chars/token) — advisory only."""
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            total += sum(len(p.get("text", "")) for p in content
                         if isinstance(p, dict))
        total += len(_one_line(msg.get("tool_calls") or []))
    return max(0, total // 4)