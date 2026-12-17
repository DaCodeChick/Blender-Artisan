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
_on_event: Optional[Callable[[object], None]] = None
_on_stream_event: Optional[Callable[[dict], None]] = None
_request_started_at: float = 0.0
_tick_errors = 0
_last_redraw = 0.0
_last_persist = 0.0
_MAX_TICK_ERRORS = 5


# ---------------------------------------------------------------------------
# tool dispatch (main thread)
# ---------------------------------------------------------------------------

def _make_tool_runner(ctx: BlenderContext) -> Callable[[str, dict], dict]:
    registry = ctx.registry
    from ..agent.schema_cache import SchemaCache
    schema_cache = SchemaCache(registry)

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
                schema, cached = schema_cache.get(args["operation"])
                data = dict(schema)
                data["cached"] = cached
                data["schema_cache"] = schema_cache.stats()
                return {"result": {"ok": True, "operation": "describe",
                                   "data": data}}
            except Exception as exc:  # noqa: BLE001
                from ..core.errors import as_error_dict
                return {"result": {"ok": False, "operation": "describe",
                                   "error": as_error_dict(exc)}}
        if name == "execute":
            op_name = args.get("operation", "")
            op_result = registry.execute(ctx, op_name, args.get("parameters") or {})
            payload = op_result.to_dict()
            if not payload.get("ok"):
                err = payload.get("error") or {}
                if err.get("code") == "E_VALIDATION":
                    # authoritative compact schema so the model can correct
                    # the named fields without a redundant describe (§3)
                    hint = registry.schema_summary(op_name)
                    if hint:
                        payload["schema_hint"] = hint
            return {"result": payload}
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


def set_event_listener(cb: Optional[Callable[[object], None]]) -> None:
    """Structured session events (chat timeline). Main thread only."""
    global _on_event
    _on_event = cb


def set_stream_listener(cb: Optional[Callable[[dict], None]]) -> None:
    """Streaming deltas drained from the inference worker (main thread)."""
    global _on_stream_event
    _on_stream_event = cb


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

    session = _build_session()
    session.project.new_revision(label=f"task:{task[:40]}")
    session.project.save()
    _wire_session(session)
    _session = session
    session.submit_task(task, objective=objective)
    _ensure_timer()
    return session


def _build_session() -> AgentSession:
    """Create a fresh AgentSession wired to live Blender services."""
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

    def progress_probe() -> dict:
        """Best-effort live probe for the termination report (§8). Never
        raises into the session; never drives control flow."""
        try:
            meshes = [o for o in bpy.data.objects if o.type == "MESH"]
            return {"scene_objects": len(bpy.context.scene.objects),
                    "mesh_objects": len(meshes),
                    "scene_valid": True}
        except Exception:  # noqa: BLE001
            return {"scene_valid": None}

    return AgentSession(
        llm_runner=_background,
        tool_runner=_make_tool_runner(ctx),
        project=project,
        namespace_counts=registry.namespaces(),
        config=session_config,
        vision=prefs.supports_vision if prefs.supports_vision else False,
        destructive_check=destructive_check,
        scene_context=scene_svc.selection_summary,
        progress_probe=progress_probe,
    )


def send_user_message(text: str) -> str:
    """Chat entry point: follow-up in the same session, or start a new one.

    Returns 'queued' | 'submitted' | 'started'.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("Empty message")
    if _session is None:
        start_session(text)
        return "started"
    if _session.state in (SessionState.DONE, SessionState.FAILED,
                          SessionState.CANCELLED):
        # continue the same conversation — context, objects, history intact
        result = _session.send_message(text)
        _ensure_timer()
        return result
    # running: the session itself queues it for the next request boundary
    return _session.send_message(text)


def interrupt_and_send(text: str) -> str:
    """Cancel the in-flight request and send `text` as the next turn."""
    text = (text or "").strip()
    if _session is None:
        return send_user_message(text)
    result = _session.interrupt(text or None)
    _ensure_timer()
    return result


def retry_last() -> bool:
    if _session is None:
        return False
    ok = _session.retry()
    if ok:
        _ensure_timer()
    return ok


def restore_saved_session() -> Optional[AgentSession]:
    """Recover the last conversation from project state (IDLE, history
    intact). Refuses to clobber a live session."""
    global _session, _tick_errors
    if _session is not None and _session.state not in (
            SessionState.DONE, SessionState.FAILED, SessionState.CANCELLED):
        raise RuntimeError("A session is already running")
    prefs = addon_prefs.get_prefs()
    project_dir = prefs.project_dir or default_project_dir()
    project = ProjectState.load(project_dir)
    saved = project.conversation
    if not saved or not saved.get("messages"):
        return None
    _tick_errors = 0
    try:
        session = _build_session()
    except RuntimeError:
        # no model configured — can't continue a conversation anyway
        return None
    try:
        session = AgentSession.from_saved(
            saved, llm_runner=_background, tool_runner=session.tool_runner,
            project=session.project, namespace_counts=session.namespace_counts,
            config=session.config, vision=session.vision,
            destructive_check=session.destructive_check,
            scene_context=session.scene_context)
    except (ValueError, KeyError, TypeError):
        return None  # malformed snapshot: keep state, nothing restored
    _wire_session(session)
    _session = session
    return session


def _log_to_ui(message: str, kind: str = "log") -> None:
    """All UI log writes funnel through ui_log (thread-safe, bounded,
    CollectionProperty-correct). No silent exception swallowing here."""
    ui_log.push(message, kind)


def _wire_session(session: AgentSession) -> None:
    """Attach event plumbing: UI log, state listener, chat timeline, and
    conversation persistence (throttled)."""
    global _request_started_at, _last_persist

    def on_event(event) -> None:
        global _request_started_at, _last_persist
        if event.kind == "state":
            _request_started_at = time.time()
        _log_to_ui(event.message, event.kind)
        if _on_state_change is not None:
            try:
                _on_state_change()
            except Exception:  # noqa: BLE001 — surfaced, never swallowed
                tb = traceback.format_exc(limit=3)
                print(f"[Blender Artisan] UI state sync failed:\n{tb}", flush=True)
                ui_log.push(f"UI state sync failed: {tb}", "error")
        if _on_event is not None:
            try:
                _on_event(event)
            except Exception:  # noqa: BLE001
                tb = traceback.format_exc(limit=3)
                print(f"[Blender Artisan] chat listener failed:\n{tb}", flush=True)
                ui_log.push(f"Chat listener failed: {tb}", "error")
        # persist conversation for recovery (throttled; always on boundaries)
        if event.kind in ("user", "assistant", "tool", "error", "finish") \
                or event.kind == "state":
            now = time.time()
            terminal = event.kind in ("finish", "error")
            if terminal or now - _last_persist > 2.0:
                _last_persist = now
                try:
                    session.project.save_conversation(
                        session.messages, session.state.value,
                        extra={"iterations": session.iterations,
                               "tool_calls": session.tool_calls,
                               "result_summary": session.result_summary})
                    session.project.save()
                except Exception:  # noqa: BLE001
                    traceback.print_exc()

    session.on_event = on_event


def _tick() -> float | None:
    """Timer callback: advance session one step on the main thread."""
    global _timer_registered, _tick_errors
    session = _session
    if session is None:
        _timer_registered = False
        return None
    try:
        _drain_stream_events()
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


def _drain_stream_events() -> None:
    """Move streaming deltas from the worker thread's queue to the UI
    (main thread only). Never raises into the timer."""
    if _background is None or _on_stream_event is None:
        return
    try:
        for event in _background.poll_events():
            _on_stream_event(event)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        ui_log.push(f"stream UI update failed: {traceback.format_exc(limit=3)}",
                    "error")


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


def get_background() -> Optional[BackgroundLLM]:
    return _background


def register():
    pass


def unregister():
    shutdown()
    global _on_event, _on_stream_event
    _on_event = None
    _on_stream_event = None