"""Artisan Chat — a Blender-native conversational workspace.

Honesty note on the UI approach: Blender's Python API cannot register a
genuinely new editor space type (that lives in C). The closest practical
native alternative is used here: the conversation is rendered into a Text
datablock displayed in a Text Editor area, with a control panel in that
area's sidebar. This gives native scrolling, native multiline input (the
input Text datablock), and zero third-party dependencies.

Threading: streaming deltas arrive from the inference worker through
session_bridge's main-thread drains; this module never touches worker
state directly. Rendering is throttled by a persistent main-thread timer
and only rewrites the Text datablock when content actually changed.
"""

from __future__ import annotations

import time
import traceback
from typing import List, Optional

import bpy

from ..agent import chat_render
from ..agent.session import SessionState
from ..core import placement as placement_rules
from . import addon_prefs, session_bridge

LOG_TEXT_NAME = "ArtisanChatLog"
INPUT_TEXT_NAME = "ArtisanChatInput"
MAX_ENTRIES = 500
_RENDER_INTERVAL = 0.4

# ---------------------------------------------------------------------------
# bridge state (main thread)
# ---------------------------------------------------------------------------

_entries: List[dict] = []
_live: dict = {"content": "", "reasoning": ""}
_last_usage: Optional[dict] = None
_dirty = False
_last_rendered = ""
_timer_running = False
_streaming = False
_last_request_at = 0.0
_last_presence: Optional[bool] = None


def mark_dirty() -> None:
    global _dirty
    _dirty = True


def reset_timeline() -> None:
    global _last_usage, _streaming
    _entries.clear()
    _live["content"] = ""
    _live["reasoning"] = ""
    _last_usage = None
    _streaming = False
    _scroll_state["last_top"] = None
    mark_dirty()


def seed_from_messages(messages: List[dict]) -> None:
    """Rebuild a readable timeline from a restored conversation."""
    reset_timeline()
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user" and isinstance(content, str):
            # strip the injected scene-context suffix for display
            text = content.split("\n\n[Scene context:")[0]
            _entries.append({"kind": "user", "message": text})
        elif role == "assistant" and isinstance(content, str) and content:
            _entries.append({"kind": "assistant", "message": content,
                             "data": {"text": content, "usage": None,
                                      "reasoning": None}})
    mark_dirty()


# ---------------------------------------------------------------------------
# event ingestion (main thread; called by session_bridge)
# ---------------------------------------------------------------------------

def on_session_event(event) -> None:
    global _streaming
    kind = event.kind
    if kind == "stream":
        return  # raw stream deltas go through on_stream_event
    if kind == "state":
        _entries.append({"kind": "state", "message": event.message})
    elif kind in ("user", "assistant", "tool", "approval", "error",
                  "finish", "log"):
        _entries.append({"kind": kind, "message": event.message,
                         "data": event.data})
        if kind == "assistant":
            _live["content"] = ""
            _live["reasoning"] = ""
            _streaming = False
    else:
        _entries.append({"kind": "log", "message": event.message,
                         "data": event.data})
    while len(_entries) > MAX_ENTRIES:
        del _entries[0]
    mark_dirty()


def on_stream_event(ev: dict) -> None:
    global _streaming, _last_usage
    etype = ev.get("type")
    if etype == "content":
        _live["content"] += ev.get("text", "")
        _streaming = True
    elif etype == "reasoning":
        _live["reasoning"] += ev.get("text", "")
        _streaming = True
    elif etype == "usage":
        _last_usage = ev.get("usage")
    mark_dirty()


# ---------------------------------------------------------------------------
# text datablocks
# ---------------------------------------------------------------------------

def get_log_text() -> bpy.types.Text:
    txt = bpy.data.texts.get(LOG_TEXT_NAME)
    if txt is None:
        txt = bpy.data.texts.new(LOG_TEXT_NAME)
    txt.use_fake_user = True
    return txt


def get_input_text() -> bpy.types.Text:
    txt = bpy.data.texts.get(INPUT_TEXT_NAME)
    if txt is None:
        txt = bpy.data.texts.new(INPUT_TEXT_NAME)
    txt.use_fake_user = True
    return txt


# ---------------------------------------------------------------------------
# rendering (main-thread timer)
# ---------------------------------------------------------------------------

def _iter_windows():
    try:
        return list(bpy.context.window_manager.windows)
    except Exception:  # noqa: BLE001
        return []


def find_chat_area():
    """Find an existing Artisan Chat area in any open window.

    A chat area is a Text Editor whose active text datablock is the
    conversation log or the message input. Returns ``(area, space)`` or
    ``(None, None)``. This is what prevents duplicate chat editors: every
    entry point (button, operator, restore) reuses the first chat area
    it finds instead of creating another one.
    """
    for window in _iter_windows():
        for area in window.screen.areas:
            if area.type != "TEXT_EDITOR":
                continue
            space = area.spaces.active
            if space is not None and space.text is not None \
                    and space.text.name in (LOG_TEXT_NAME, INPUT_TEXT_NAME):
                return area, space
    return None, None


def _find_log_area():
    """Backwards-compatible alias: the area showing the log text."""
    for window in _iter_windows():
        for area in window.screen.areas:
            if area.type != "TEXT_EDITOR":
                continue
            space = area.spaces.active
            if space is not None and space.text is not None \
                    and space.text.name == LOG_TEXT_NAME:
                return area, space
    return None, None


def _find_visible_text_area():
    """A Text Editor the user is looking at — but only ever a chat area.

    Unrelated Text Editors showing user work are never adopted by the
    chat; ``None`` means "no chat area visible".
    """
    area, space = find_chat_area()
    return area, space


# scroll state: the last ``top`` line we set ourselves. If the user
# scrolls, ``space.top`` diverges from it and we stop following until the
# view is back near the bottom.
_scroll_state = {"last_top": None}


def _autoscroll(area, space) -> None:
    """Scroll to the newest line unless the user scrolled back.

    Blender 5.3 gotcha: the text editor only redraws its body when
    ``SpaceTextEditor.top`` is *assigned* (writing the Text datablock
    alone leaves a stale, visually blank view, and there is no
    ``Text.cursor`` API). Assigning ``top`` also gives us real
    scrollback detection: ``top`` is the view offset the user sees.
    """
    txt = space.text
    if txt is None or not txt.lines:
        return
    try:
        visible = max(1, int(space.visible_lines))
        end_top = max(0, len(txt.lines) - visible)
        last = _scroll_state["last_top"]
        # follow when first rendering, when we were already following,
        # or when the user scrolled back down near the end
        if last is None or space.top >= last or space.top >= end_top - visible:
            space.top = end_top
            _scroll_state["last_top"] = end_top
        else:
            _scroll_state["last_top"] = int(space.top)
    except Exception:  # noqa: BLE001
        pass


def render() -> None:
    """Render the timeline into the log Text datablock (main thread)."""
    global _last_rendered
    session = session_bridge.get_session()
    background = session_bridge.get_background()
    try:
        prefs = addon_prefs.get_prefs()
        model = prefs.model
        effort = prefs.reasoning_effort if prefs.supports_reasoning_effort else ""
        context_window = prefs.context_window
    except RuntimeError:
        model = effort = ""
        context_window = 0

    state = session.state.value if session else "idle"
    elapsed = None
    if session is not None and state in ("requesting", "executing"):
        started = session_bridge.request_started_at()
        if started:
            elapsed = time.time() - started
    entries = list(_entries)
    live = dict(_live) if (_live["content"] or _live["reasoning"]) else None
    usage = _last_usage

    reasoning_available = None
    if background is not None and session is not None:
        # only claim availability from actual endpoint output
        saw = bool(background.saw_reasoning)
        any_reasoning = saw or any(
            e.get("kind") == "assistant"
            and (e.get("data") or {}).get("reasoning")
            for e in entries)
        reasoning_available = True if any_reasoning else False

    verbose = bool(getattr(bpy.context.scene, "artisan", None)
                   and bpy.context.scene.artisan.chat_verbose)
    try:
        mode = addon_prefs.get_prefs().chat_display_mode
    except RuntimeError:
        mode = chat_render.DEFAULT_MODE

    text = chat_render.render_chat(
        entries,
        mode=mode,
        model=model, effort=effort, state=state,
        elapsed_s=elapsed,
        iterations=session.iterations if session else 0,
        max_iterations=session.config.max_iterations if session else 0,
        context_tokens_est=chat_render.estimate_context_tokens(
            session.messages) if session else None,
        context_window=context_window or None,
        queued_count=session.queued_count if session else 0,
        live=live,
        reasoning_available=reasoning_available,
        verbose=verbose,
        restored_note=("Restored from saved conversation — send a message "
                       "to continue."
                       if session is not None and session.restored else None),
    )
    if usage and mode == "DEBUG":
        text += f"\nlast reported usage: {chat_render._one_line(usage)}\n"

    if text == _last_rendered:
        # still refresh the view: the body may be blank until ``top``
        # is assigned once after the area was created/repointed
        area, space = _find_log_area()
        if area is not None:
            _autoscroll(area, space)
        return
    _last_rendered = text
    txt = get_log_text()
    txt.clear()
    txt.write(text)
    area, space = _find_log_area()
    if area is not None:
        _autoscroll(area, space)
    mark_dirty()


def _render_tick() -> Optional[float]:
    global _dirty, _last_presence
    # keep Open/Close Chat toggle labels current even when the user
    # closed the chat manually or changed its editor type
    presence = find_chat_area()[0] is not None
    if presence != _last_presence:
        _last_presence = presence
        for window in _iter_windows():
            for area in window.screen.areas:
                if area.type in ("VIEW_3D", "TEXT_EDITOR"):
                    area.tag_redraw()
    if _dirty:
        _dirty = False
        try:
            render()
        except Exception:  # noqa: BLE001 — never kill the timer
            traceback.print_exc()
            from . import ui_log
            ui_log.push(f"chat render failed: {traceback.format_exc(limit=3)}",
                        "error")
    return _RENDER_INTERVAL


def start() -> None:
    global _timer_running
    if _timer_running:
        return
    try:
        if not bpy.app.timers.is_registered(_render_tick):
            bpy.app.timers.register(_render_tick, first_interval=_RENDER_INTERVAL)
        _timer_running = True
    except Exception:  # noqa: BLE001
        traceback.print_exc()


def stop() -> None:
    global _timer_running
    _timer_running = False
    try:
        if bpy.app.timers.is_registered(_render_tick):
            bpy.app.timers.unregister(_render_tick)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# panel
# ---------------------------------------------------------------------------

class TEXT_EDITOR_PT_artisan_chat(bpy.types.Panel):
    bl_label = "Artisan Chat"
    bl_idname = "TEXT_EDITOR_PT_artisan_chat"
    bl_space_type = "TEXT_EDITOR"
    bl_region_type = "UI"
    bl_category = "Artisan"

    def draw(self, context):
        layout = self.layout
        session = session_bridge.get_session()
        state = session.state.value if session else "idle"

        col = layout.column(align=True)
        col.label(text=f"State: {state}", icon="MOD_SIMPLEDEFORM")
        if session is not None and session.queued_count:
            box = col.box()
            box.label(text=f"{session.queued_count} message(s) queued",
                      icon="TIME")
        if state == "awaiting_approval":
            box = col.box()
            box.alert = True
            box.label(text="Approval required", icon="ERROR")
            row = box.row(align=True)
            row.operator("artisan.approve", icon="CHECKMARK", text="Approve")
            row.operator("artisan.reject", icon="X", text="Reject")

        row = col.row(align=True)
        row.operator("artisan.chat_write", icon="GREASEPENCIL",
                     text="Write")
        row.operator("artisan.chat_send", icon="PLAY", text="Send")

        row = col.row(align=True)
        row.operator("artisan.chat_interrupt", icon="LOOP_BACK",
                     text="Interrupt")

        layout.separator()
        row = layout.row(align=True)
        row.operator("artisan.chat_retry", icon="FILE_REFRESH", text="Retry")
        if state == "paused":
            row.operator("artisan.resume_task", icon="PLAY", text="Resume")
        else:
            row.operator("artisan.pause_task", icon="PAUSE", text="Pause")
        if state not in ("idle", "done", "failed", "cancelled"):
            row.operator("artisan.cancel_task", icon="CANCEL", text="Cancel")

        layout.separator()
        try:
            prefs = addon_prefs.get_prefs()
            row = layout.row()
            row.prop(prefs, "chat_display_mode", text="View")
        except RuntimeError:
            pass
        row = layout.row()
        row.prop(context.scene.artisan, "chat_verbose",
                 toggle=True, icon="CONSOLE")
        row.operator("artisan.chat_restore", icon="RECOVER_LAST",
                     text="Restore")
        col.operator("artisan.close_chat", icon="X", text="Close Chat")


# ---------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------

def _text_areas():
    out = []
    for window in _iter_windows():
        out.extend(a for a in window.screen.areas if a.type == "TEXT_EDITOR")
    return out


# ---------------------------------------------------------------------------
# placement (area_split semantics verified against Blender 5.3.1 source
# and empirically across three layouts — see core/placement.py; note
# Area rects use a bottom-left origin, y grows upward)
# ---------------------------------------------------------------------------

_PLACEMENT_TICK_INTERVAL = 0.1
_PLACEMENT_TIMEOUT_S = 5.0
_PLACEMENT_MAX_ATTEMPTS = 2
_pending_placement: Optional[dict] = None


def _find_viewport():
    """The 'active' 3D Viewport: the largest VIEW_3D area of any window."""
    best, best_window = None, None
    for window in _iter_windows():
        for area in window.screen.areas:
            if area.type == "VIEW_3D" and area.width * area.height > 0:
                if best is None or area.width * area.height > \
                        best.width * best.height:
                    best, best_window = area, window
    return best, best_window


def _area_by_pointer(window, pointer):
    for area in window.screen.areas:
        if area.as_pointer() == pointer:
            return area
    return None


def _remove_area(window, victim, keeper):
    """Remove ``victim`` by joining it into ``keeper`` (supported op).

    ``screen.area_join`` keeps the area under ``source_xy`` and deletes
    the one under ``target_xy`` (verified in screen_ops.cc); both points
    share the bottom-left-origin coordinate system of ``Area`` rects.
    """
    with bpy.context.temp_override(window=window,
                                   screen=window.screen, area=keeper):
        return bpy.ops.screen.area_join(
            source_xy=(keeper.x + keeper.width // 2,
                       keeper.y + keeper.height // 2),
            target_xy=(victim.x + victim.width // 2,
                       victim.y + victim.height // 2))


def _placement_tick():
    """Main-thread verification tick.

    ``area_split`` reports the new area's rect as (0, 0, 0, 0) until the
    layout settles asynchronously, so the conversion + side verification
    happens here, on later ticks, using real geometry — never area-list
    ordering or hardcoded coordinates, and never the split factor alone.

    If the split landed on the wrong side, the misplaced area is removed
    with ``area_join`` (restoring the original layout) and the split is
    retried once with the reciprocal factor. A second failure removes
    the area again and reports an explicit error instead of silently
    accepting an incorrect placement.
    """
    global _pending_placement
    p = _pending_placement
    if p is None:
        return None
    from . import ui_log

    window = bpy.context.window_manager.windows[p["window_index"]] \
        if p["window_index"] < len(bpy.context.window_manager.windows) \
        else None
    if window is None:
        ui_log.push("chat placement failed: window closed", "error")
        _pending_placement = None
        return None
    area = _area_by_pointer(window, p["area_ptr"])
    if area is None or area.width <= 0 or area.height <= 0:
        if time.time() - p["started_at"] > _PLACEMENT_TIMEOUT_S:
            ui_log.push("chat placement failed: Blender did not settle "
                        "the new area layout", "error")
            _pending_placement = None
            return None
        return _PLACEMENT_TICK_INTERVAL

    # geometry has settled — verify the actual side from real rects
    viewport = _area_by_pointer(window, p["viewport_ptr"])
    side = None
    if viewport is not None and viewport.width > 0:
        side = placement_rules.classify_side(
            (area.x, area.y, area.width, area.height),
            (viewport.x, viewport.y, viewport.width, viewport.height))

    if side != p["side"]:
        from . import ui_log as _ul
        if p["attempt"] < _PLACEMENT_MAX_ATTEMPTS:
            # remove the misplaced area, restoring the original layout,
            # then retry with the reciprocal split factor
            _ul.push(f"chat landed {side or 'nowhere'} instead of "
                     f"{p['side'].lower()}; retrying placement",
                     "warn")
            if viewport is not None:
                try:
                    _remove_area(window, area, viewport)
                except Exception as exc:  # noqa: BLE001
                    _ul.push(f"chat placement repair failed: {exc}",
                             "error")
                    _pending_placement = None
                    return None
            p["attempt"] += 1
            direction, factor = placement_rules.split_params(
                p["side"], p["width_pct"], p["height_pct"],
                inverse=True)
            before = {a.as_pointer() for a in window.screen.areas}
            try:
                with bpy.context.temp_override(
                        window=window, screen=window.screen,
                        area=viewport,
                        region=viewport.regions[0]):
                    bpy.ops.screen.area_split(
                        direction=direction, factor=factor,
                        cursor=(0, 0))
            except Exception as exc:  # noqa: BLE001
                _ul.push(f"chat placement retry failed: {exc}", "error")
                _pending_placement = None
                return None
            retry_area = next((a for a in window.screen.areas
                               if a.as_pointer() not in before), None)
            if retry_area is None:
                _ul.push("chat placement retry failed: Blender refused "
                         "to re-split the viewport", "error")
                _pending_placement = None
                return None
            p["area_ptr"] = retry_area.as_pointer()
            p["started_at"] = time.time()
            return _PLACEMENT_TICK_INTERVAL
        # out of attempts — remove the misplaced area and report clearly
        if viewport is not None:
            try:
                _remove_area(window, area, viewport)
            except Exception:  # noqa: BLE001
                pass
        _ul.push(f"chat placement failed: Blender placed the new area "
                 f"{side or 'nowhere'} instead of {p['side'].lower()} "
                 f"twice; the layout was left unchanged", "error")
        _pending_placement = None
        return None

    # correct side — convert the area and hand it to the chat
    area.type = "TEXT_EDITOR"
    space = area.spaces.active
    space.text = get_log_text()
    space.show_region_ui = True
    mark_dirty()
    ui_log.push(f"Artisan Chat opened {p['side'].lower()} of the "
                f"viewport", "info")
    _pending_placement = None
    return None


class ARTISAN_OT_open_chat(bpy.types.Operator):
    bl_idname = "artisan.open_chat"
    bl_label = "Open Artisan Chat"
    bl_description = ("Open (or reuse) the Artisan Chat editor, placed "
                      "according to the Chat Placement preference")

    placement: bpy.props.EnumProperty(
        name="Placement", default="DEFAULT",
        description="Override the Chat Placement preference for this open",
        items=[("DEFAULT", "Use Preference", "", 0),
               ("LEFT", "Left of Viewport", "", 1),
               ("RIGHT", "Right of Viewport", "", 2),
               ("TOP", "Top of Viewport", "", 3),
               ("BOTTOM", "Bottom of Viewport", "", 4),
               ("REUSE", "Reuse Existing",
                "Only reuse an already-open chat", 5)])

    def execute(self, context):
        global _pending_placement
        from . import ui_log

        windows = list(bpy.context.window_manager.windows)
        if not windows:
            self.report({"ERROR"}, "No Blender window is open")
            return {"CANCELLED"}
        window = windows[0]

        # 1. prefer reusing an existing chat — never duplicate
        area, space = find_chat_area()
        if area is not None:
            space.text = get_log_text()
            space.show_region_ui = True
            mark_dirty()
            return {"FINISHED"}

        # 2. resolve placement (operator prop > scene override > preference)
        want = self.placement
        if want == "DEFAULT":
            override = getattr(getattr(context.scene, "artisan", None),
                               "chat_placement_override", "DEFAULT")
            want = override if override != "DEFAULT" else "DEFAULT"
        if want == "DEFAULT":
            try:
                want = addon_prefs.get_prefs().chat_placement
            except RuntimeError:
                want = "LEFT"
        if want == "REUSE":
            self.report({"INFO"},
                        "No open Artisan Chat to reuse — opening with the "
                        "default Left placement")
            want = "LEFT"

        # 3. create a new area next to the 3D viewport
        viewport, vp_window = _find_viewport()
        if viewport is None:
            self.report({"ERROR"},
                        "No 3D Viewport area found to place the chat next "
                        "to; open one manually or move an existing Text "
                        "Editor area")
            return {"CANCELLED"}
        try:
            width_pct = addon_prefs.get_prefs().chat_width_pct
            height_pct = addon_prefs.get_prefs().chat_height_pct
        except RuntimeError:
            width_pct = placement_rules.DEFAULT_WIDTH_PCT
            height_pct = placement_rules.DEFAULT_HEIGHT_PCT
        direction, factor = placement_rules.split_params(
            want, width_pct, height_pct)

        window_index = windows.index(vp_window)
        vp_window = windows[window_index]
        before = {a.as_pointer() for a in vp_window.screen.areas}
        try:
            with bpy.context.temp_override(
                    window=vp_window, screen=vp_window.screen,
                    area=viewport, region=viewport.regions[0]):
                result = bpy.ops.screen.area_split(
                    direction=direction, factor=factor, cursor=(0, 0))
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, f"area_split failed: {exc}")
            return {"CANCELLED"}
        # area_split returns FINISHED even when the split is refused, so
        # the only reliable success signal is a genuinely new area
        new_area = next((a for a in vp_window.screen.areas
                         if a.as_pointer() not in before), None)
        if result != {"FINISHED"} or new_area is None:
            self.report(
                {"ERROR"},
                "Blender refused to split the viewport (it may be too "
                "small to divide); enlarge it or rearrange the layout, "
                "then try again")
            ui_log.push("chat placement failed: viewport split refused",
                        "error")
            return {"CANCELLED"}

        _pending_placement = {
            "area_ptr": new_area.as_pointer(),
            "viewport_ptr": viewport.as_pointer(),
            "window_index": window_index,
            "side": want,
            "width_pct": width_pct,
            "height_pct": height_pct,
            "attempt": 1,
            "started_at": time.time(),
        }
        if not bpy.app.timers.is_registered(_placement_tick):
            bpy.app.timers.register(_placement_tick,
                                    first_interval=_PLACEMENT_TICK_INTERVAL)
        return {"FINISHED"}


class ARTISAN_OT_close_chat(bpy.types.Operator):
    bl_idname = "artisan.close_chat"
    bl_label = "Close Artisan Chat"
    bl_description = ("Close only the Artisan-managed chat area — the "
                      "session, conversation history, and scene are "
                      "preserved; reopening reconnects")

    def execute(self, context):
        from . import ui_log
        area, _space = find_chat_area()
        if area is None:
            self.report({"INFO"}, "No Artisan Chat area is open")
            return {"CANCELLED"}
        window = next((w for w in _iter_windows()
                       if any(a.as_pointer() == area.as_pointer()
                              for a in w.screen.areas)), None)
        if window is None:
            self.report({"ERROR"}, "Chat area is no longer on any screen")
            return {"CANCELLED"}
        region = area.regions[0] if area.regions else None
        result = None
        try:
            with bpy.context.temp_override(window=window,
                                           screen=window.screen,
                                           area=area, region=region):
                result = bpy.ops.screen.area_close("EXEC_DEFAULT")
        except Exception as exc:  # noqa: BLE001
            ui_log.push(f"chat close failed: {exc}", "error")
        if result != {"FINISHED"}:
            # fallback: join the chat area into the viewport (join deletes
            # the target area and keeps the source, verified in 5.3 source)
            viewport = _find_viewport()[0]
            if viewport is not None:
                try:
                    with bpy.context.temp_override(window=window,
                                                   screen=window.screen):
                        result = bpy.ops.screen.area_join(
                            "EXEC_DEFAULT",
                            source_xy=(viewport.x + viewport.width // 2,
                                       viewport.y + viewport.height // 2),
                            target_xy=(area.x + area.width // 2,
                                       area.y + area.height // 2))
                except Exception as exc:  # noqa: BLE001
                    ui_log.push(f"chat close fallback failed: {exc}",
                                "error")
        if result != {"FINISHED"}:
            self.report(
                {"ERROR"},
                "Could not close the chat area automatically; close the "
                "editor manually (right-click header → Close)")
            return {"CANCELLED"}
        ui_log.push("Artisan Chat closed — session, history and scene "
                    "are preserved", "info")
        mark_dirty()
        return {"FINISHED"}


class ARTISAN_OT_toggle_chat(bpy.types.Operator):
    bl_idname = "artisan.toggle_chat"
    bl_label = "Toggle Artisan Chat"
    bl_description = "Open the Artisan Chat, or close it if already open"

    def execute(self, context):
        area, _space = find_chat_area()
        if area is not None:
            return bpy.ops.artisan.close_chat("EXEC_DEFAULT")
        return bpy.ops.artisan.open_chat("EXEC_DEFAULT")


class ARTISAN_OT_chat_write(bpy.types.Operator):
    bl_idname = "artisan.chat_write"
    bl_label = "Write Message"
    bl_description = "Show the multiline message input in the Text Editor"

    def execute(self, context):
        area, space = _find_visible_text_area()
        if area is None:
            bpy.ops.artisan.open_chat()
            area, space = _find_visible_text_area()
        if area is None:
            # placement is asynchronous: retry shortly so the user sees the
            # input box as soon as the area settles
            if not bpy.app.timers.is_registered(_deferred_show_input):
                bpy.app.timers.register(_deferred_show_input,
                                        first_interval=0.5)
            return {"FINISHED"}
        space.text = get_input_text()
        return {"FINISHED"}


def _deferred_show_input():
    """Show the input box once an asynchronously created chat settles."""
    area, space = _find_visible_text_area()
    if space is not None:
        space.text = get_input_text()
        return None
    return 0.5


class ARTISAN_OT_chat_send(bpy.types.Operator):
    bl_idname = "artisan.chat_send"
    bl_label = "Send Message"

    def execute(self, context):
        text = get_input_text().as_string().strip()
        if not text:
            self.report({"WARNING"}, "Message is empty — write one first")
            return {"CANCELLED"}
        get_input_text().clear()
        try:
            result = session_bridge.send_user_message(text)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if result == "started":
            reset_timeline()
        if result == "queued":
            self.report({"INFO"},
                        "Message queued — sent at the next request boundary")
        # show the conversation after sending
        area, space = _find_visible_text_area()
        if space is not None:
            space.text = get_log_text()
        mark_dirty()
        return {"FINISHED"}


class ARTISAN_OT_chat_interrupt(bpy.types.Operator):
    bl_idname = "artisan.chat_interrupt"
    bl_label = "Interrupt & Send"
    bl_description = ("Cancel the in-flight inference and send the written "
                      "message as the next turn")

    def execute(self, context):
        text = get_input_text().as_string().strip()
        if not text:
            self.report({"WARNING"}, "Write a message first")
            return {"CANCELLED"}
        get_input_text().clear()
        try:
            session_bridge.interrupt_and_send(text)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        area, space = _find_visible_text_area()
        if space is not None:
            space.text = get_log_text()
        mark_dirty()
        return {"FINISHED"}


class ARTISAN_OT_chat_retry(bpy.types.Operator):
    bl_idname = "artisan.chat_retry"
    bl_label = "Retry Last Request"

    def execute(self, context):
        if not session_bridge.retry_last():
            self.report({"WARNING"}, "Nothing to retry")
            return {"CANCELLED"}
        mark_dirty()
        return {"FINISHED"}


class ARTISAN_OT_chat_restore(bpy.types.Operator):
    bl_idname = "artisan.chat_restore"
    bl_label = "Restore Saved Conversation"

    def execute(self, context):
        try:
            session = session_bridge.restore_saved_session()
        except RuntimeError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if session is None:
            self.report({"INFO"}, "No saved conversation in project state")
            return {"CANCELLED"}
        seed_from_messages(session.messages)
        area, space = _find_log_area()
        if space is not None:
            space.text = get_log_text()
        mark_dirty()
        return {"FINISHED"}


_CLASSES = (
    TEXT_EDITOR_PT_artisan_chat,
    ARTISAN_OT_open_chat,
    ARTISAN_OT_close_chat,
    ARTISAN_OT_toggle_chat,
    ARTISAN_OT_chat_write,
    ARTISAN_OT_chat_send,
    ARTISAN_OT_chat_interrupt,
    ARTISAN_OT_chat_retry,
    ARTISAN_OT_chat_restore,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    session_bridge.set_event_listener(on_session_event)
    session_bridge.set_stream_listener(on_stream_event)
    start()


def unregister():
    stop()
    session_bridge.set_event_listener(None)
    session_bridge.set_stream_listener(None)
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass