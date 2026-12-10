"""Main-thread bridge: drives the AgentSession from a bpy.app.timers tick.

- Inference runs on the BackgroundLLM worker thread; this bridge only polls.
- Tool execution happens on Blender's main thread, one tool per tick, so
  cancellation and approval checks occur at cooperative boundaries.
- On shutdown/unload the timer, worker, and session are torn down safely.
"""

from __future__ import annotations

import time
import traceback
from typing import Callable, Optional

import bpy

from ..agent.session import AgentSession, SessionConfig, SessionState
from ..core.project import ProjectState
from ..llm.client import BackgroundLLM, LLMClient
from . import addon_prefs, register_ops, ui_log
from .services import (BlenderContext, CheckpointService, RenderService,
                       SceneService, default_project_dir)

_session: Optional[AgentSession] = None
_background: Optional[BackgroundLLM] = None
_timer_registered = False
_on_state_change: Optional[Callable[[], None]] = None
_request_started_at: float = 0.0
_tick_errors = 0
_last_redraw = 0.0
_MAX_TICK_ERRORS = 5


# ---------------------------------------------------------------------------
# tool dispatch (main thread)
# ---------------------------------------------------------------------------

def _make_tool_runner(ctx: BlenderContext) -> Callable[[str, dict], dict]:
    registry = ctx.registry

    def run(name: str, args: dict) -> dict:
        if name == "discover":
            return {"result": {
                "ok": True, "operation": "discover",
                "data": {
                    "namespaces": registry.namespaces(),
                    "operations": registry.discover(
                        namespace=args.get("namespace"), query=args.get("query")),
                },
            }}
        if name == "describe":
            try:
                schema = registry.describe(args["operation"])
                return {"result": {"ok": True, "operation": "describe", "data": schema}}
            except Exception as exc:  # noqa: BLE001
                from ..core.errors import as_error_dict
                return {"result": {"ok": False, "operation": "describe",
                                   "error": as_error_dict(exc)}}
        if name == "execute":
            op_name = args.get("operation", "")
            op_result = registry.execute(ctx, op_name, args.get("parameters") or {})
            return {"result": op_result.to_dict()}
        if name == "inspect":
            target = args.get("target")
            try:
                if target:
                    data = ctx.scene.object_info(target)
                else:
                    data = ctx.scene.inventory()
                return {"result": {"ok": True, "operation": "inspect", "data": data}}
            except Exception as exc:  # noqa: BLE001
                from ..core.errors import as_error_dict
                return {"result": {"ok": False, "operation": "inspect",
                                   "error": as_error_dict(exc)}}
        if name == "evaluate":
            return _run_evaluate(ctx, args)
        if name == "checkpoint":
            return _run_checkpoint(ctx, args)
        return {"result": {"ok": False, "operation": name,
                           "error": {"code": "E_UNKNOWN_TOOL", "message": f"unknown tool {name}"}}}

    return run


def _run_evaluate(ctx: BlenderContext, args: dict) -> dict:
    from ..engine import metrics as gm
    target = args.get("target", "")
    kind = args.get("kind", "metrics")
    try:
        if kind == "metrics":
            info = ctx.scene.object_info(target)
            obj = ctx.scene.get_mesh(target)
            positions = [c for v in obj.data.vertices for c in v.co]
            data = {
                "target": target,
                "measurements": info,
                "symmetry_x": gm.mirror_symmetry(positions, axis="x"),
                "note": "geometric diagnostics only — no visual evaluation performed",
            }
            return {"result": {"ok": True, "operation": "evaluate", "data": data},
                    "images": []}
        # renders — images are always produced; the session decides whether
        # they may be attached (vision on) or must be honestly withheld
        views = args.get("views") or ["front", "side", "three_quarter"]
        rendered = ctx.render.render_views(target, list(views), resolution=512)
        images = RenderService.attach_images(rendered["renders"])
        data = {
            "target": target,
            "kind": "renders",
            "renders": rendered["renders"],
            "vision_evaluation": bool(images) and bool(ctx.config.get("vision")),
        }
        if not ctx.config.get("vision"):
            data["note"] = (
                "Renders were written to disk but will NOT be sent to the model "
                "(vision disabled or unsupported). Do not claim visual "
                "evaluation; use kind='metrics' for measurable diagnostics."
            )
        return {"result": {"ok": True, "operation": "evaluate", "data": data},
                "images": images}
    except Exception as exc:  # noqa: BLE001
        from ..core.errors import as_error_dict
        return {"result": {"ok": False, "operation": "evaluate",
                           "error": as_error_dict(exc)}, "images": []}


def _run_checkpoint(ctx: BlenderContext, args: dict) -> dict:
    action = args.get("action")
    try:
        if action == "save":
            data = ctx.checkpoints.save(args.get("label", "checkpoint"))
        elif action == "list":
            data = ctx.checkpoints.list()
        elif action == "restore":
            data = ctx.checkpoints.restore(args["checkpoint_id"])
        else:
            raise ValueError(f"unknown checkpoint action {action!r}")
        return {"result": {"ok": True, "operation": "checkpoint", "data": data}}
    except Exception as exc:  # noqa: BLE001
        from ..core.errors import as_error_dict
        return {"result": {"ok": False, "operation": "checkpoint",
                           "error": as_error_dict(exc)}}


# ---------------------------------------------------------------------------
# session lifecycle
# ---------------------------------------------------------------------------

def set_state_listener(cb: Callable[[], None]) -> None:
    global _on_state_change
    _on_state_change = cb


def get_session() -> Optional[AgentSession]:
    return _session


def request_started_at() -> float:
    """Monotonic-free wall-clock time of the last state transition, used by
    the sidebar to show elapsed time while the session is requesting."""
    return _request_started_at


def start_session(task: str, objective: Optional[str] = None) -> AgentSession:
    global _session, _background, _tick_errors
    _tick_errors = 0
    if _session is not None and _session.state not in (
            SessionState.DONE, SessionState.FAILED, SessionState.CANCELLED):
        raise RuntimeError("A session is already running; cancel or finish it first")

    prefs = addon_prefs.get_prefs()
    config = prefs.to_llm_config()
    if not config.model:
        raise RuntimeError("No model configured — set Model in Artisan preferences")

    project_dir = prefs.project_dir or default_project_dir()
    project = ProjectState.load(project_dir)

    client = LLMClient(config)
    _background = BackgroundLLM(client)

    scene_svc = SceneService()
    render_svc = RenderService(project_dir)
    cp_svc = CheckpointService(project, project_dir)
    registry = register_ops.get_registry()
    ctx = BlenderContext(
        scene=scene_svc, render=render_svc, checkpoints=cp_svc,
        project=project, registry=registry, project_dir=project_dir,
        config={"attach_images": prefs.supports_vision, "vision": prefs.supports_vision},
    )

    session_config = SessionConfig(
        approve_destructive=prefs.approve_destructive,
        attach_images=prefs.supports_vision,
        max_context_tokens=config.context_window,
    )

    def destructive_check(name: str, arguments: dict) -> bool:
        if name == "execute":
            try:
                op = registry.get(arguments.get("operation", ""))
                return op.destructive
            except Exception:  # noqa: BLE001
                return False
        return name == "checkpoint" and arguments.get("action") == "restore"

    session = AgentSession(
        llm_runner=_background,
        tool_runner=_make_tool_runner(ctx),
        project=project,
        namespace_counts=registry.namespaces(),
        config=session_config,
        vision=prefs.supports_vision if prefs.supports_vision else False,
        destructive_check=destructive_check,
    )
    session.project.new_revision(label=f"task:{task[:40]}")
    session.project.save()

    def on_event(event) -> None:
        global _request_started_at
        if event.kind == "state":
            _request_started_at = time.time()
        _log_to_ui(event.message, event.kind)
        if _on_state_change:
            try:
                _on_state_change()
            except Exception:  # noqa: BLE001 — surfaced, never swallowed
                tb = traceback.format_exc(limit=3)
                print(f"[Blender Artisan] UI state sync failed:\n{tb}", flush=True)
                ui_log.push(f"UI state sync failed: {tb}", "error")

    session.on_event = on_event
    _session = session
    session.submit_task(task, objective=objective)
    _ensure_timer()
    return session


def _log_to_ui(message: str, kind: str = "log") -> None:
    """All UI log writes funnel through ui_log (thread-safe, bounded,
    CollectionProperty-correct). No silent exception swallowing here."""
    ui_log.push(message, kind)


def _tick() -> float | None:
    """Timer callback: advance session one step on the main thread."""
    global _timer_registered, _tick_errors
    session = _session
    if session is None:
        _timer_registered = False
        return None
    try:
        more = session.step()
        _tick_errors = 0
    except Exception as exc:  # noqa: BLE001
        # A single bad tick must not silently kill the session loop; log
        # it, back off, and only give up after repeated failures.
        _tick_errors += 1
        traceback.print_exc()
        ui_log.push(f"session tick error: {exc}", "error")
        if _tick_errors >= _MAX_TICK_ERRORS:
            ui_log.push(
                "Too many consecutive session tick errors — stopping the "
                "session timer to avoid an error loop", "error")
            _finish_session(session)
            _timer_registered = False
            return None
        return 0.5
    if session.state in (SessionState.DONE, SessionState.FAILED, SessionState.CANCELLED):
        _finish_session(session)
        _timer_registered = False
        return None  # stop timer; session object stays for inspection
    if not more:
        # the timer is removed by Blender; clear the flag so a future
        # resume/reject can re-register it (stale flag = stalled agent)
        _timer_registered = False
        return None
    _maybe_redraw_while_requesting(session)
    return 0.05


def _finish_session(session: AgentSession) -> None:
    _log_to_ui(f"Session {session.state.value}: {session.result_summary or ''}", "state")
    try:
        session.project.save()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    if _background is not None:
        _background.shutdown()
    if _on_state_change:
        try:
            _on_state_change()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            ui_log.push(f"UI state sync failed: {traceback.format_exc(limit=3)}", "error")


def _maybe_redraw_while_requesting(session: AgentSession) -> None:
    """Throttled redraw so the elapsed-time label keeps ticking while the
    session waits on inference (a stalled request must be visible)."""
    global _last_redraw
    if session.state != SessionState.REQUESTING:
        return
    now = time.monotonic()
    if now - _last_redraw < 0.5:
        return
    _last_redraw = now
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception:  # noqa: BLE001
        traceback.print_exc()


def _ensure_timer() -> None:
    global _timer_registered
    if not _timer_registered:
        bpy.app.timers.register(_tick, first_interval=0.05)
        _timer_registered = True


# -- control passthroughs (used by UI) ----------------------------------------

def pause() -> None:
    if _session:
        _session.pause()


def resume() -> None:
    if _session:
        _session.resume()
        _ensure_timer()


def cancel() -> None:
    if _session:
        _session.cancel()


def approve() -> None:
    if _session:
        _session.approve()
        _ensure_timer()


def reject(reason: str = "User rejected the operation") -> None:
    if _session:
        _session.reject(reason)
        _ensure_timer()


def shutdown() -> None:
    global _session, _background, _timer_registered
    if _session is not None:
        _session.cancel()
    if _background is not None:
        _background.shutdown()
        _background = None
    _timer_registered = False
    _session = None


def register():
    pass


def unregister():
    shutdown()