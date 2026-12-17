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

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional

from ..core.project import OpRecord, ProjectState
from ..llm.client import ChatRequest
from ..llm.parsing import build_tool_result_message
from .prompts import build_system_prompt
from .tools import ALL_TOOLS, TOOL_NAMES

# Termination taxonomy (§8). Exactly one is recorded per terminal transition;
# "completed" only via an explicit finish tool call — never inferred.
TERMINATION_COMPLETED = "completed"
TERMINATION_USER = "user_stopped"
TERMINATION_BUDGET = "budget_exhausted"
TERMINATION_TOOL_BUDGET = "tool_budget_exhausted"
TERMINATION_VALIDATION = "validation_failure"
TERMINATION_RUNTIME = "runtime_failure"
TERMINATION_PROSE = "prose_without_finish"
TERMINATION_STALL = "reasoning_stall"

# Registry ops that observe rather than change anything: a successful call
# is not construction progress (§7).
READ_ONLY_OPS = frozenset({
    "scene.list_objects", "mesh.inspect", "mesh.measure", "mesh.topology",
    "plan.get", "reference.get", "landmark.list", "checkpoint.list",
    "silhouette.project",
})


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
    # §7 reliability policy (documented semantics: max_iterations counts
    # model requests — including reasoning-only turns, nudge turns and
    # recovery attempts; tool executions count against max_tool_calls)
    max_reasoning_only_turns: int = 2  # consecutive no-tool-call turns allowed
    budget_warning_at: int = 5         # warn once this many requests remain
    max_tool_result_chars: int = 24000  # model-facing tool message cap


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
                 destructive_check: Optional[Callable[[str, dict], bool]] = None,
                 scene_context: Optional[Callable[[], Optional[str]]] = None,
                 progress_probe: Optional[Callable[[], Optional[dict]]] = None):
        self.llm = llm_runner
        self.tool_runner = tool_runner
        self.project = project
        self.namespace_counts = namespace_counts
        self.config = config or SessionConfig()
        self.vision = vision
        self.destructive_check = destructive_check or _default_destructive
        # injected by the bridge: short description of the live Blender
        # selection/scene, appended to user follow-ups so the model can
        # reference "the selected object" conversationally
        self.scene_context = scene_context
        # injected by the bridge: best-effort live scene/plan probe used only
        # for the termination report (never for control flow)
        self.progress_probe = progress_probe

        self.state = SessionState.IDLE
        self.messages: List[dict] = []
        self.iterations = 0
        self.tool_calls = 0
        self.pending: Optional[PendingCall] = None
        self.result_summary: Optional[str] = None
        self._completion_meta: dict = {}
        self._nudge_pending = False
        self._queued_messages: List[str] = []
        self.restored = False
        # §7/§8 reliability state
        self.termination_reason: Optional[str] = None
        self.termination_report: Optional[dict] = None
        self.progress_events: List[dict] = []
        self._stall_turns = 0
        self._budget_warned = False
        self._validation_recovery: dict = {}
        self._last_plan_check: Optional[dict] = None
        self._started_at: Optional[float] = None
        self._first_success_at: Optional[float] = None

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
        self._queued_messages = []
        self.restored = False
        self.termination_reason = None
        self.termination_report = None
        self.progress_events = []
        self._stall_turns = 0
        self._budget_warned = False
        self._validation_recovery = {}
        self._last_plan_check = None
        self._started_at = time.monotonic()
        self._first_success_at = None
        self._state(SessionState.REQUESTING)
        self._submit_request()

    # -- conversational follow-ups -----------------------------------------

    def send_message(self, text: str) -> str:
        """Add a user message to the *same* conversation.

        Returns 'queued' when inference/tool work is in flight (the message
        is injected at the next request boundary), or 'submitted' when this
        call resumed/continued the conversation immediately.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("Empty message")
        if self.state in (SessionState.REQUESTING, SessionState.EXECUTING,
                          SessionState.AWAITING_APPROVAL, SessionState.PAUSED):
            self._queued_messages.append(text)
            self._emit("log", f"Message queued ({len(self._queued_messages)} "
                              "pending) — will be sent at the next request")
            return "queued"
        # idle / terminal: continue the conversation with the same context
        if not self.messages:
            raise RuntimeError("No conversation to continue")
        self.result_summary = None
        self._nudge_pending = False
        # fresh iteration budget per conversation turn (previous task budget
        # must not block follow-ups), but tool-call totals stay honest
        self.iterations = 0
        self._stall_turns = 0
        self._append_user_message(text)
        self._state(SessionState.REQUESTING)
        self._drain_queued()
        self._submit_request()
        return "submitted"

    def interrupt(self, text: str = "") -> str:
        """Cancel the in-flight request and immediately submit `text` (if
        any) as the next user turn. The cancelled partial completion is
        discarded by the runner; the conversation continues from the last
        complete assistant/tool state.
        """
        if self.state in TERMINAL_STATES:
            return self.send_message(text) if text else "cancelled"
        try:
            self.llm.cancel()
        except Exception:  # noqa: BLE001
            pass
        self.pending = None
        self._queued_messages = []
        self._state(SessionState.CANCELLED)
        if text:
            # reopening a cancelled conversation for the next turn
            self.result_summary = None
            self._nudge_pending = False
            self.iterations = 0
            self._stall_turns = 0
            self._append_user_message(text)
            self._state(SessionState.REQUESTING)
            self._submit_request()
            return "submitted"
        return "cancelled"

    @property
    def queued_count(self) -> int:
        return len(self._queued_messages)

    def _append_user_message(self, text: str) -> None:
        context = None
        if self.scene_context is not None:
            try:
                context = self.scene_context()
            except Exception:  # noqa: BLE001 — context is best-effort
                context = None
        content = f"{text}\n\n[Scene context: {context}]" if context else text
        self.messages.append({"role": "user", "content": content})
        self._emit("user", text)

    def _drain_queued(self) -> None:
        while self._queued_messages:
            text = self._queued_messages.pop(0)
            self._append_user_message(text)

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
            self._drain_queued()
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
        if self.termination_reason is None:
            self.termination_reason = TERMINATION_USER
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

        # surface the assistant message (text + usage + reasoning honesty)
        if completion.content:
            self._emit("assistant", completion.content,
                       data={"text": completion.content,
                             "usage": completion.usage or None,
                             "reasoning": completion.reasoning})
        elif not completion.tool_calls:
            self._emit("assistant", "(empty assistant message)",
                       data={"text": None, "usage": completion.usage or None,
                             "reasoning": completion.reasoning})

        assistant_msg: dict = {"role": "assistant", "content": completion.content}
        if completion.tool_calls:
            assistant_msg["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                for tc in completion.tool_calls
            ]
        self.messages.append(assistant_msg)

        if completion.tool_calls:
            # a tool-calling turn is not deliberation: reset the stall counter
            self._stall_turns = 0
        else:
            self._stall_turns += 1
            if self._stall_turns >= self.config.max_reasoning_only_turns:
                # §7: repeated reasoning-only turns without actions or plan
                # change are a stall, not progress — stop gracefully
                self._terminate(TERMINATION_STALL,
                                "Model produced "
                                f"{self._stall_turns} consecutive turns without "
                                "a tool call or observable progress.")
                return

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
            self.termination_reason = TERMINATION_PROSE
            self.result_summary = (
                "[ended without a finish call — not verified complete] "
                + (self.result_summary or "")
            ).strip()
            self._emit("log", "Session ended without finish(); summary is "
                              "marked as unverified.")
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
            self._drain_queued()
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
            self._fail_budget("tool call budget exhausted",
                              TERMINATION_TOOL_BUDGET)
            return
        if call.name == "finish":
            self.result_summary = call.arguments.get("summary", "")
            self.termination_reason = TERMINATION_COMPLETED
            self.project.record_op(OpRecord(
                operation="finish", params=call.arguments,
                ok=bool(call.arguments.get("success", False)),
            ))
            self.project.save()
            self._emit("finish", "Task finished by agent", data={"summary": self.result_summary})
            self._state(SessionState.DONE)
            return
        # §5: identical resubmission of a rejected call is refused without
        # dispatch — the model must change the arguments it corrects
        if call.name == "execute":
            op_name = call.arguments.get("operation", "")
            digest = _args_digest(call.arguments.get("parameters") or {})
            rec = self._validation_recovery.get(op_name)
            if rec and rec.get("last_digest") == digest:
                self._emit("error", f"Identical rejected arguments resubmitted "
                                    f"for {op_name}; refusing blind retry.")
                self._append_tool_result(call.tool_call_id, {
                    "ok": False, "operation": op_name,
                    "error": {
                        "code": "E_IDENTICAL_RETRY",
                        "message": "These exact arguments already failed "
                                   "validation; submit corrected parameters "
                                   "instead of resubmitting them.",
                        "details": {"phase": "lookup", "executed": False,
                                    "operation": op_name,
                                    "previous_error": rec.get("last_error")},
                    },
                })
                self._run_next_call()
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
            self._fail_budget("tool call budget exhausted",
                              TERMINATION_TOOL_BUDGET)
            return
        import time as _time
        _t0 = _time.monotonic()
        try:
            outcome = self.tool_runner(call.name, call.arguments)
        except Exception as exc:  # noqa: BLE001 — tool failures must not crash loop
            from ..core.errors import as_error_dict
            outcome = {"result": {"ok": False, "operation": call.name,
                                  "error": as_error_dict(exc)}, "images": []}
        duration_s = round(_time.monotonic() - _t0, 3)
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
        # §7 progress: observable events only — successful mutating ops,
        # checkpoints, satisfied constraints, plan passes, measurements.
        # Plan restatements and reasoning never count.
        data = result.get("data") or {}
        if result.get("ok"):
            if call.name == "execute":
                if op_name not in READ_ONLY_OPS:
                    self._record_progress("op_success", op_name)
                if op_name == "plan.check":
                    self._last_plan_check = data
                    if data.get("passed"):
                        self._record_progress("plan_criteria", "plan.check passed")
                elif op_name == "landmark.check" and data.get("passed"):
                    self._record_progress("constraints", "landmark constraints satisfied")
                elif op_name == "silhouette.compare":
                    self._record_progress("measurement",
                                          f"iou={data.get('iou')}")
            elif call.name == "checkpoint" \
                    and call.arguments.get("action") == "save":
                self._record_progress("checkpoint", call.arguments.get("label", ""))
        elif call.name == "execute":
            err = result.get("error") or {}
            if err.get("code") == "E_VALIDATION":
                self._note_validation_failure(op_name,
                                              call.arguments.get("parameters") or {},
                                              err)
        # structured tool event for the chat timeline: name, args, status,
        # duration, error/result summary, and the full payload for verbose
        if result.get("ok"):
            summary = _summarize_result(result.get("data"))
            self._emit("log", f"Tool {op_name}: ok ({duration_s}s)")
            self._emit("tool", f"{op_name}", data={
                "tool": call.name, "operation": op_name,
                "arguments": call.arguments, "ok": True,
                "duration_s": duration_s, "summary": summary,
                "payload": result.get("data"),
            })
        else:
            err = result.get("error") or {}
            line = (f"Tool {op_name} failed: {err.get('code', '?')} "
                    f"{err.get('message', '')}").rstrip()
            # surface the first field-level discrepancy in the human-readable
            # line, not only inside the payload (§4)
            first = ((err.get("details") or {}).get("errors") or [None])[0]
            if first:
                line += f" [{first.get('path')}: {first.get('error')}]"
            self._emit("error", line)
            self._emit("tool", op_name, data={
                "tool": call.name, "operation": op_name,
                "arguments": call.arguments, "ok": False,
                "duration_s": duration_s, "error": err,
                "payload": result,
            })
        self._append_tool_result(call.tool_call_id, result, images)
        self.project.save()
        self._state(SessionState.EXECUTING)
        self._run_next_call()

    # -- progress / recovery / termination (M3.1 §5-§8) --------------------

    def _record_progress(self, kind: str, detail: str) -> None:
        """Append an observable progress event and reset the stall counter.

        Progress is never inferred from model prose: only tool outcomes,
        checkpoints, constraint satisfaction, plan passes and measurements
        reach this path.
        """
        self.progress_events.append({"kind": kind, "detail": str(detail)})
        self._stall_turns = 0
        if self._first_success_at is None:
            self._first_success_at = time.monotonic()

    def _note_validation_failure(self, op_name: str, params: dict,
                                 err: dict) -> None:
        """Bounded recovery bookkeeping (§5): arm exactly one corrected
        attempt, refuse identical resubmissions, stop after a second
        failure. All of it stays visible through events."""
        rec = self._validation_recovery.setdefault(
            op_name, {"failures": 0, "last_digest": None, "last_error": None,
                      "exhausted": False})
        rec["failures"] += 1
        rec["last_digest"] = _args_digest(params)
        rec["last_error"] = err
        firsts = (err.get("details") or {}).get("errors") or []
        if rec["failures"] == 1:
            if self.iterations < self.config.max_iterations:
                self._emit(
                    "log",
                    f"Validation recovery armed for {op_name}: one corrected "
                    "attempt allowed. Fix exactly the reported field paths "
                    f"({'; '.join(f.get('path', '?') for f in firsts[:3]) or 'see error'}) "
                    "and resubmit once.")
            else:
                rec["exhausted"] = True
                self._emit("error", "No iteration budget left for a corrected "
                                    f"attempt at {op_name}.")
        else:
            rec["exhausted"] = True
            self._emit("error", f"Validation recovery exhausted for "
                                f"{op_name}: automatic retries stopped after "
                                f"{rec['failures']} failures.")

    def _terminate(self, reason: str, note: str) -> None:
        report = self._termination_report(reason)
        report["note"] = note
        self.termination_reason = reason
        self.termination_report = report
        self.result_summary = _format_report(report)
        self._emit("error", f"Session stopped ({reason}): {note}")
        self._emit("report", "Termination report", data={"report": report})
        self._state(SessionState.FAILED)

    def _termination_report(self, reason: str) -> dict:
        """Local, truthful partial-progress report (§8). No inference calls.

        Combines persistent op history, session progress events, the last
        observed plan.check, and (when injected) the bridge's live probe.
        """
        history = getattr(self.project, "history", []) or []
        completed, last_failed = [], None
        for rec in history:
            if rec.ok:
                name = rec.operation
                if name and name not in completed and name != "finish":
                    completed.append(name)
            else:
                last_failed = {"operation": rec.operation,
                               "code": rec.error_code,
                               "params": rec.params}
        probe = None
        if self.progress_probe is not None:
            try:
                probe = self.progress_probe()
            except Exception:  # noqa: BLE001 — report stays truthful, best-effort
                probe = None
        unmet = []
        if self._last_plan_check:
            for c in self._last_plan_check.get("criteria", []) or []:
                if not c.get("passed"):
                    unmet.append({"metric": c.get("metric"),
                                  "status": c.get("status", "unmeasured")})
        checkpoints = []
        try:
            checkpoints = [c.get("id") for c in
                           (getattr(self.project, "checkpoints", []) or [])]
        except Exception:  # noqa: BLE001
            checkpoints = []
        report = {
            "reason": reason,
            "iterations_used": self.iterations,
            "iteration_budget": self.config.max_iterations,
            "tool_calls_used": self.tool_calls,
            "tool_call_budget": self.config.max_tool_calls,
            "completed_operations": completed,
            "last_successful_operation": completed[-1] if completed else None,
            "last_failed_operation": last_failed,
            "unmet_criteria": unmet,
            "current_checkpoint": checkpoints[-1] if checkpoints else None,
            "scene_probe": probe,
            "progress_events": self.progress_events[-12:],
            "elapsed_s": (round(time.monotonic() - self._started_at, 2)
                          if self._started_at else None),
            "first_successful_operation_at_s": (
                round(self._first_success_at - self._started_at, 2)
                if self._first_success_at and self._started_at else None),
        }
        report["suggested_next_action"] = _suggest_next(report, self)
        return report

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
            payload = dict(result)
            try:
                size = len(json.dumps(payload, ensure_ascii=False))
            except (TypeError, ValueError):
                size = 0
            if size > self.config.max_tool_result_chars:
                # §9: bound the model-facing message; full diagnostics stay
                # in the chat Debug timeline and project state
                payload = dict(result)
                payload["data"] = {
                    "truncated": True,
                    "full_result_chars": size,
                    "note": "result exceeded the model-facing cap; full "
                            "payload is in the chat Debug timeline and the "
                            "project record — re-inspect for specifics",
                }
            self.messages.append(build_tool_result_message(tool_call_id, payload))

    def _submit_request(self) -> None:
        if self.iterations >= self.config.max_iterations:
            # budget check before the request so the report never claims a
            # request that was never sent
            self._fail_budget("iteration budget exhausted",
                              TERMINATION_BUDGET)
            return
        self.iterations += 1
        remaining = self.config.max_iterations - self.iterations
        if (not self._budget_warned and remaining <= self.config.budget_warning_at
                and remaining > 0):
            self._budget_warned = True
            self._emit("log", f"Budget warning: {remaining} model request(s) "
                              "left in this turn's iteration budget.")
            self.messages.append({
                "role": "user",
                "content": (f"[Budget policy] {remaining} model requests remain "
                            "this turn. If the plan cannot complete within that, "
                            "checkpoint and call finish with an honest partial "
                            "summary instead of deliberating further."),
            })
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

    def _fail_budget(self, reason: str, code: str) -> None:
        self._emit("error", f"Budget exceeded: {reason}")
        report = self._termination_report(code)
        self.termination_report = report
        self.result_summary = _format_report(report)
        self._emit("report", "Termination report",
                   data={"report": report})
        self._state(SessionState.FAILED)

    def retry(self) -> bool:
        """Re-issue the last inference request (after an error or cancel).

        Does not duplicate user messages; the model sees the same context.
        Returns False when there is nothing to retry.
        """
        if not self.messages or self.state not in (
                SessionState.FAILED, SessionState.CANCELLED, SessionState.IDLE):
            return False
        self.result_summary = None
        self._nudge_pending = False
        self._state(SessionState.REQUESTING)
        self._submit_request()
        return True

    # -- persistence --------------------------------------------------------

    def to_dict(self) -> dict:
        """Serializable conversation snapshot (no secrets — messages only)."""
        return {
            "messages": self.messages,
            "state": self.state.value,
            "iterations": self.iterations,
            "tool_calls": self.tool_calls,
            "result_summary": self.result_summary,
            "termination_reason": self.termination_reason,
            "termination_report": self.termination_report,
            "progress_events": self.progress_events[-50:],
        }

    @classmethod
    def from_saved(cls, saved: dict, llm_runner, tool_runner,
                   project: ProjectState, namespace_counts: dict,
                   config: Optional[SessionConfig] = None,
                   vision: Optional[bool] = None,
                   destructive_check=None,
                   scene_context=None) -> "AgentSession":
        """Restore a session from a persisted snapshot. The restored session
        sits in IDLE with its full history; the next send_message() continues
        it. Malformed snapshots raise ValueError rather than half-loading."""
        messages = saved.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Saved conversation has no messages")
        session = cls(llm_runner=llm_runner, tool_runner=tool_runner,
                      project=project, namespace_counts=namespace_counts,
                      config=config, vision=vision,
                      destructive_check=destructive_check,
                      scene_context=scene_context)
        session.messages = list(messages)
        session.iterations = int(saved.get("iterations", 0))
        session.tool_calls = int(saved.get("tool_calls", 0))
        session.result_summary = saved.get("result_summary")
        session.termination_reason = saved.get("termination_reason")
        session.termination_report = saved.get("termination_report")
        session.progress_events = list(saved.get("progress_events") or [])
        session.restored = True
        return session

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


def _args_digest(params: dict) -> str:
    try:
        blob = json.dumps(params, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        blob = repr(params)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _suggest_next(report: dict, session: "AgentSession") -> str:
    rec = session._validation_recovery
    exhausted = [op for op, r in rec.items() if r.get("exhausted")]
    if exhausted:
        return (f"Validation recovery is exhausted for {exhausted[0]}; fix the "
                "reported parameter paths by hand or choose a different "
                "operation.")
    failed = report.get("last_failed_operation") or {}
    if failed.get("operation"):
        return (f"Address or route around the last failure "
                f"({failed.get('operation')}: {failed.get('code')}).")
    if report.get("unmet_criteria"):
        return "Run plan.check and address the unmet acceptance criteria."
    if not report.get("current_checkpoint"):
        return "Save a checkpoint before making further changes."
    return "Continue the next construction step; checkpoint before risky ops."


def _format_report(report: dict) -> str:
    """Human-readable one-block summary of the termination report."""
    lines = [f"Task stopped: {report.get('reason')}"]
    done = report.get("completed_operations") or []
    lines.append(f"Completed ops: {', '.join(done) if done else 'none'}")
    failed = report.get("last_failed_operation")
    if failed:
        lines.append(f"Last failure: {failed.get('operation')} "
                     f"({failed.get('code')})")
    unmet = report.get("unmet_criteria") or []
    if unmet:
        lines.append("Unmet criteria: "
                     + ", ".join(str(c.get("metric")) for c in unmet))
    if report.get("current_checkpoint"):
        lines.append(f"Checkpoint: {report['current_checkpoint']}")
    if report.get("suggested_next_action"):
        lines.append(f"Next: {report['suggested_next_action']}")
    lines.append(f"Budget: {report.get('iterations_used')}/"
                 f"{report.get('iteration_budget')} requests, "
                 f"{report.get('tool_calls_used')}/"
                 f"{report.get('tool_call_budget')} tool calls")
    return "\n".join(lines)


def _summarize_result(data, limit: int = 160) -> str:
    """Short one-line summary of an operation result for the timeline."""
    import json as _json
    if data is None:
        return ""
    try:
        text = _json.dumps(data, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(data)
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[:limit - 1] + "…"