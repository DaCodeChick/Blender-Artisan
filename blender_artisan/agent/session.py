"""Agent session state machine — pure python, injectable runners.

Driven externally (Blender timer or test loop) via `step()`. The session
owns the conversation, budgets, compaction, approvals, and cancellation;
the runners own transport (LLM) and side effects (tools).

Injectable interfaces:
  llm_runner.submit(ChatRequest) -> None
  llm_runner.poll() -> None | {"status": "done"|"error"|"cancelled", ...}
  llm_runner.cancel() -> None
  tool_runner(name, arguments) -> {"result": dict, "images": [data_url, ...]}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional

from ..core.project import OpRecord, ProjectState
from ..llm.client import ChatRequest
from ..llm.parsing import build_tool_result_message
from .prompts import build_system_prompt
from .tools import ALL_TOOLS, TOOL_NAMES


class SessionState(str, Enum):
    IDLE = "idle"
    REQUESTING = "requesting"        # waiting on inference worker
    EXECUTING = "executing"          # running a tool on the main thread
    AWAITING_APPROVAL = "awaiting_approval"
    PAUSED = "paused"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATES = {SessionState.DONE, SessionState.FAILED, SessionState.CANCELLED}


@dataclass
class SessionConfig:
    max_iterations: int = 40          # inference requests per task
    max_tool_calls: int = 120         # tool executions per task
    max_messages: int = 48            # conversation window before compaction
    approve_destructive: bool = True  # pause for user approval on destructive ops
    attach_images: bool = False       # send render images (requires vision)
    max_context_tokens: int = 8192    # advisory, used for compaction heuristics


@dataclass
class PendingCall:
    tool_call_id: str
    name: str
    arguments: dict


@dataclass
class SessionEvent:
    kind: str          # log | state | error | approval | image | finish
    message: str = ""
    data: Optional[dict] = None


class AgentSession:
    def __init__(self, llm_runner, tool_runner: Callable[[str, dict], dict],
                 project: ProjectState,
                 namespace_counts: dict,
                 config: Optional[SessionConfig] = None,
                 vision: Optional[bool] = None,
                 destructive_check: Optional[Callable[[str, dict], bool]] = None):
        self.llm = llm_runner
        self.tool_runner = tool_runner
        self.project = project
        self.namespace_counts = namespace_counts
        self.config = config or SessionConfig()
        self.vision = vision
        self.destructive_check = destructive_check or _default_destructive

        self.state = SessionState.IDLE
        self.messages: List[dict] = []
        self.iterations = 0
        self.tool_calls = 0
        self.pending: Optional[PendingCall] = None
        self.result_summary: Optional[str] = None
        self._completion_meta: dict = {}
        self._nudge_pending = False

        self.on_event: Optional[Callable[[SessionEvent], None]] = None
        self.compacted = False

    # -- public control -----------------------------------------------------

    def submit_task(self, task: str, objective: Optional[str] = None) -> None:
        if self.state not in (SessionState.IDLE, SessionState.DONE,
                              SessionState.FAILED, SessionState.CANCELLED):
            raise RuntimeError(f"Cannot submit task in state {self.state.value}")
        self.project.set_objective(objective or task)
        self.messages = [{
            "role": "system",
            "content": build_system_prompt(
                self.namespace_counts,
                objective=objective or task,
                vision=self.vision,
            ),
        }, {
            "role": "user",
            "content": task,
        }]
        self.iterations = 0
        self.tool_calls = 0
        self.pending = None
        self.result_summary = None
        self.compacted = False
        self._state(SessionState.REQUESTING)
        self._submit_request()

    def approve(self) -> None:
        if self.state == SessionState.AWAITING_APPROVAL and self.pending:
            self._emit("log", f"User approved: {self.pending.name}")
            self._state(SessionState.EXECUTING)
            self._run_pending()

    def reject(self, reason: str = "User rejected the operation") -> None:
        if self.state == SessionState.AWAITING_APPROVAL and self.pending:
            call = self.pending
            self.pending = None
            self._emit("log", f"User rejected: {call.name}")
            self._append_tool_result(
                call.tool_call_id,
                {"ok": False, "operation": call.name,
                 "error": {"code": "E_REJECTED", "message": reason}},
            )
            self._state(SessionState.REQUESTING)
            self._submit_request()

    def pause(self) -> None:
        if self.state in (SessionState.REQUESTING, SessionState.EXECUTING):
            self._state(SessionState.PAUSED)

    def resume(self) -> None:
        if self.state == SessionState.PAUSED:
            self._state(SessionState.REQUESTING)

    def cancel(self) -> None:
        if self.state in TERMINAL_STATES:
            return
        try:
            self.llm.cancel()
        except Exception:  # noqa: BLE001
            pass
        self.pending = None
        self._state(SessionState.CANCELLED)

    def step(self) -> bool:
        """Advance the machine. Returns True if more steps may be needed."""
        if self.state in TERMINAL_STATES or self.state == SessionState.PAUSED:
            return self.state not in TERMINAL_STATES
        if self.state == SessionState.REQUESTING:
            self._step_requesting()
        elif self.state == SessionState.AWAITING_APPROVAL:
            pass  # waits for approve()/reject()
        return self.state not in TERMINAL_STATES

    # -- internals -------------------------------------------------------------

    def _step_requesting(self) -> None:
        outcome = self.llm.poll()
        if outcome is None:
            return
        if outcome["status"] == "cancelled":
            self._state(SessionState.CANCELLED)
            return
        if outcome["status"] == "error":
            err = outcome.get("error", {"code": "E_LLM", "message": "inference error"})
            self._emit("error", f"Inference error: {err.get('message', '?')}")
            # one retry allowance for transport hiccups, then fail honestly
            self._llm_errors = getattr(self, "_llm_errors", 0) + 1
            if self._llm_errors <= 2:
                self._submit_request()
                return
            self._state(SessionState.FAILED)
            self.result_summary = f"Inference failed: {err.get('message')}"
            return
        self._llm_errors = 0
        completion = outcome["completion"]
        self._completion_meta = {
            "finish_reason": completion.finish_reason,
            "recovered": completion.recovered,
            "usage": completion.usage,
        }
        if completion.recovered:
            self._emit("log", f"[recovery] {completion.recovery_note}")

        assistant_msg: dict = {"role": "assistant", "content": completion.content}
        if completion.tool_calls:
            assistant_msg["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                for tc in completion.tool_calls
            ]
        self.messages.append(assistant_msg)

        if not completion.tool_calls:
            # Model produced prose without calling finish. Nudge once, then end.
            if not self._nudge_pending:
                self._nudge_pending = True
                self._emit("log", "Model replied without a tool call; nudging once.")
                self.messages.append({
                    "role": "user",
                    "content": ("Continue working: call a tool, or call finish with an "
                                "honest summary when the task is complete."),
                })
                self._state(SessionState.REQUESTING)
                self._submit_request()
                return
            self.result_summary = completion.content or ""
            self._state(SessionState.DONE)
            return

        self._nudge_pending = False
        self._current_calls: List[PendingCall] = [
            PendingCall(tc.id, tc.name, tc.arguments) for tc in completion.tool_calls
        ]
        self._run_next_call()

    def _run_next_call(self) -> None:
        calls = getattr(self, "_current_calls", [])
        if not calls:
            self._state(SessionState.REQUESTING)
            self._maybe_compact()
            self._submit_request()
            return
        call = calls.pop(0)
        self._current_calls = calls
        if call.name not in TOOL_NAMES:
            self._append_tool_result(call.tool_call_id, {
                "ok": False, "operation": call.name,
                "error": {"code": "E_UNKNOWN_TOOL",
                          "message": f"Unknown tool {call.name!r}",
                          "details": {"allowed": sorted(TOOL_NAMES)}},
            })
            self._run_next_call()
            return
        if self.tool_calls >= self.config.max_tool_calls:
            self._fail_budget("tool call budget exhausted")
            return
        if call.name == "finish":
            self.result_summary = call.arguments.get("summary", "")
            self.project.record_op(OpRecord(
                operation="finish", params=call.arguments,
                ok=bool(call.arguments.get("success", False)),
            ))
            self.project.save()
            self._emit("finish", "Task finished by agent", data={"summary": self.result_summary})
            self._state(SessionState.DONE)
            return
        # destructive gating (delegated to an injected checker when provided)
        destructive = self.destructive_check(call.name, call.arguments)
        if destructive and self.config.approve_destructive:
            self.pending = call
            self._emit("approval", f"Approval required: {call.name}", data=call.arguments)
            self._state(SessionState.AWAITING_APPROVAL)
            return
        self.pending = call
        self._run_pending()

    def _run_pending(self) -> None:
        call = self.pending
        if call is None:
            self._run_next_call()
            return
        self.pending = None
        self.tool_calls += 1
        if self.iterations >= 0 and self.tool_calls > self.config.max_tool_calls:
            self._fail_budget("tool call budget exhausted")
            return
        try:
            outcome = self.tool_runner(call.name, call.arguments)
        except Exception as exc:  # noqa: BLE001 — tool failures must not crash loop
            from ..core.errors import as_error_dict
            outcome = {"result": {"ok": False, "operation": call.name,
                                  "error": as_error_dict(exc)}, "images": []}
        result = outcome.get("result", {})
        images = outcome.get("images") or []
        # record into persistent project state
        op_name = call.arguments.get("operation") or call.name
        self.project.record_op(OpRecord(
            operation=op_name, params=call.arguments, ok=bool(result.get("ok", True)),
            error_code=(result.get("error") or {}).get("code"),
        ))
        if call.name == "evaluate" and result.get("ok"):
            self.project.record_evaluation(
                target=call.arguments.get("target", ""), kind=call.arguments.get("kind", ""),
                summary=result.get("data", {}),
            )
        self.project.save()
        # surface every tool call and failure in the UI log
        if result.get("ok"):
            self._emit("log", f"Tool {op_name}: ok")
        else:
            err = result.get("error") or {}
            self._emit("error",
                       f"Tool {op_name} failed: {err.get('code', '?')} "
                       f"{err.get('message', '')}".rstrip())
        self._append_tool_result(call.tool_call_id, result, images)
        self._state(SessionState.EXECUTING)
        self._run_next_call()

    def _append_tool_result(self, tool_call_id: str, result: dict,
                            images: Optional[List[str]] = None) -> None:
        if images and self.config.attach_images and self.vision:
            self.messages.append(build_tool_result_message(tool_call_id, result, images))
            self._emit("image", f"Attached {len(images)} diagnostic image(s)")
        elif images:
            # honest degradation: images exist but must not be silently dropped
            note = dict(result)
            note["data"] = dict(result.get("data") or {})
            note["data"]["images_withheld"] = {
                "count": len(images),
                "reason": "vision disabled or model lacks vision capability; "
                          "renders were written to disk but not sent to the model",
            }
            self.messages.append(build_tool_result_message(tool_call_id, note))
            self._emit("log", f"Vision unavailable — {len(images)} render(s) saved to disk, "
                              "not sent to model. Using geometric diagnostics.")
        else:
            self.messages.append(build_tool_result_message(tool_call_id, result))

    def _submit_request(self) -> None:
        self.iterations += 1
        if self.iterations > self.config.max_iterations:
            self._fail_budget("iteration budget exhausted")
            return
        self._maybe_compact()
        request = ChatRequest(messages=self.messages, tools=ALL_TOOLS, tool_choice="auto")
        self._emit("log", f"Iteration {self.iterations}/{self.config.max_iterations}: "
                          f"{len(self.messages)} messages in context")
        self.llm.submit(request)

    def _maybe_compact(self) -> None:
        limit = self.config.max_messages
        if len(self.messages) <= limit:
            return
        system = self.messages[0]
        task = self.messages[1] if len(self.messages) > 1 else None
        recent_count = limit - 3
        recent = self.messages[-recent_count:] if recent_count > 0 else []
        dropped = len(self.messages) - 2 - len(recent)
        self.messages = [system] + ([task] if task else []) + [{
            "role": "system",
            "content": (f"[context compacted: {dropped} earlier messages removed. "
                        "Authoritative state lives in the project database — use "
                        "inspect/checkpoint tools to recover context.]"),
        }] + recent
        self.compacted = True
        self._emit("log", f"Context compacted ({dropped} messages dropped)")

    def _fail_budget(self, reason: str) -> None:
        self._emit("error", f"Budget exceeded: {reason}")
        self.result_summary = f"Halted: {reason}"
        self._state(SessionState.FAILED)

    def _state(self, new_state: SessionState) -> None:
        if new_state != self.state:
            self._emit("state", f"State: {self.state.value} -> {new_state.value}")
            self.state = new_state

    def _emit(self, kind: str, message: str, data: Optional[dict] = None) -> None:
        if self.on_event:
            self.on_event(SessionEvent(kind=kind, message=message, data=data))


def _default_destructive(name: str, arguments: dict) -> bool:
    if name == "checkpoint":
        return arguments.get("action") == "restore"
    if name == "execute":
        return bool(arguments.get("_destructive", False))
    return False