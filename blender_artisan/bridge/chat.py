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

def _find_log_area():
    window = (bpy.context.window_manager.windows[0]
              if bpy.context.window_manager.windows else None)
    if window is None:
        return None, None
    for area in window.screen.areas:
        if area.type == "TEXT_EDITOR":
            space = area.spaces.active
            if space.text is not None and space.text.name == LOG_TEXT_NAME:
                return area, space
    return None, None


def _find_visible_text_area():
    window = (bpy.context.window_manager.windows[0]
              if bpy.context.window_manager.windows else None)
    if window is None:
        return None, None
    for area in window.screen.areas:
        if area.type == "TEXT_EDITOR":
            return area, area.spaces.active
    return None, None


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

    text = chat_render.render_chat(
        entries,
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
    if usage:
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
    global _dirty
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
        row.operator("artisan.chat_write", icon="GREP_PENCIL",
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
        row = layout.row()
        row.prop(context.scene.artisan, "chat_verbose",
                 toggle=True, icon="CONSOLE")
        row.operator("artisan.chat_restore", icon="RECOVER_LAST",
                     text="Restore")
        col.operator("artisan.open_chat", icon="TEXT", text="Show Chat")


# ---------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------

def _text_areas():
    window = (bpy.context.window_manager.windows[0]
              if bpy.context.window_manager.windows else None)
    if window is None:
        return []
    return [a for a in window.screen.areas if a.type == "TEXT_EDITOR"]


class ARTISAN_OT_open_chat(bpy.types.Operator):
    bl_idname = "artisan.open_chat"
    bl_label = "Open Artisan Chat"
    bl_description = ("Open (or create) a Text Editor area showing the "
                      "Artisan Chat conversation")

    def execute(self, context):
        window = context.window_manager.windows[0]
        area, space = _find_log_area()
        if area is None:
            areas = _text_areas()
            if areas:
                area = areas[0]
                space = area.spaces.active
            else:
                area = self._create_text_area(context, window)
                if area is None:
                    self.report({"ERROR"},
                                "Could not create a Text Editor area; "
                                "split a window manually and rerun")
                    return {"CANCELLED"}
                space = area.spaces.active
        space.text = get_log_text()
        area.spaces.active.show_region_ui = True
        mark_dirty()
        return {"FINISHED"}

    @staticmethod
    def _create_text_area(context, window):
        """Split an existing area and convert the new one to a Text Editor.

        Blender's Python API cannot register new editor space types, so the
        chat workspace rides on the native Text Editor.
        """
        screen = window.screen
        # prefer splitting the timeline/dopesheet strip; else the 3D view
        target = None
        for a in screen.areas:
            if a.type in ("DOPESHEET_EDITOR", "TIMELINE"):
                target = a
                break
        if target is None:
            target = next((a for a in screen.areas
                           if a.type == "VIEW_3D"), None)
        if target is None or not target.regions:
            return None
        before = len(screen.areas)
        with bpy.context.temp_override(window=window, screen=screen,
                                       area=target, region=target.regions[0]):
            result = bpy.ops.screen.area_split(direction="VERTICAL",
                                               factor=0.6, cursor=(0, 0))
        if result != {"FINISHED"} or len(screen.areas) <= before:
            return None
        new_area = screen.areas[-1]
        new_area.type = "TEXT_EDITOR"
        return new_area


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
            self.report({"ERROR"}, "No Text Editor area available")
            return {"CANCELLED"}
        space.text = get_input_text()
        return {"FINISHED"}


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