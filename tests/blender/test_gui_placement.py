"""GUI verification for Artisan Chat *placement*.

Runs inside a REAL Blender GUI instance (isolated user config), like
tests/blender/test_gui_ui.py, but focused on where the chat area lands:

  1. LEFT placement: Open Chat produces a chat column genuinely on the
     LEFT of the 3D viewport (verified from real area rectangles, with
     the requested ~28% width) — not beneath it.
  2. RIGHT placement: chat column on the right of the viewport.
  3. BOTTOM placement: chat area beneath the viewport.
  4. TOP placement: chat area above the viewport.
  5. BOTTOM placement in a nonstandard layout (viewport pre-split, so
     the placement target touches neither window edge).
  6. Reuse: repeated Open Chat calls never create duplicate editors.
  7. Unrelated Text Editors showing user work are never adopted or
     overwritten; no duplicate chat appears next to one.
  8. Addon reload: after disable+enable, the existing chat area is
     detected and reused, not duplicated.
  9. Project reopen: the chat area and its log survive saving/reopening
     the .blend; Open Chat reconnects instead of duplicating.

Geometry is asserted with blender_artisan.core.placement.classify_side
against the actual Area rects — never area-list ordering or hardcoded
window coordinates. Area rects use a bottom-left origin (y grows
upward); the earlier y-down assumption inverted TOP/BOTTOM, which the
Top/Bottom geometry steps here now catch. Screenshots are captured for
each placement.

Headless tests cannot verify positioning; the failure/fallback path
(no window / refused split) is covered in tests/blender/test_ops_blender.py.
"""

import json
import os
import shutil
import sys
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from blender_artisan.core import placement as pl  # noqa: E402

REPORT_PATH = os.environ.get("ARTISAN_GUI_REPORT",
                             "/tmp/artisan_gui_placement_report.json")
SHOT_DIR = os.environ.get("ARTISAN_GUI_SHOTS", "/tmp/artisan_gui_place_shots")
os.makedirs(SHOT_DIR, exist_ok=True)

report = {"steps": [], "notes": []}
state = {}


def record(name, fn):
    try:
        fn()
        report["steps"].append({"step": name, "ok": True})
        print(f"[gui-place] PASS {name}")
    except Exception:
        report["steps"].append({"step": name, "ok": False,
                                "error": traceback.format_exc()})
        print(f"[gui-place] FAIL {name}")


def flush():
    with open(REPORT_PATH, "w") as fh:
        json.dump(report, fh, indent=1)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _window():
    return bpy.context.window_manager.windows[0]


def _prefs():
    return bpy.context.preferences.addons["blender_artisan"].preferences


def _areas():
    return list(_window().screen.areas)


def _chat_areas():
    out = []
    for a in _areas():
        if a.type != "TEXT_EDITOR":
            continue
        sp = a.spaces.active
        if sp is not None and sp.text is not None and sp.text.name in (
                "ArtisanChatLog", "ArtisanChatInput"):
            out.append(a)
    return out


def _viewport():
    best = None
    for a in _areas():
        if a.type == "VIEW_3D" and a.width * a.height > 0:
            if best is None or a.width * a.height > best.width * best.height:
                best = a
    return best


def _rect(a):
    return (a.x, a.y, a.width, a.height)


def _force_ui_redraw():
    with bpy.context.temp_override(window=_window()):
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=3)


def _close_chat():
    """Remove the chat area by joining it into the viewport.

    screen_area_join keeps the area under source_xy and deletes the one
    under target_xy (verified in screen_edit.cc), so the viewport is the
    source and the chat is the target.
    """
    chat = _chat_areas()
    vp = _viewport()
    assert chat and vp, "no chat area or viewport to clean up"
    chat = chat[0]
    with bpy.context.temp_override(window=_window(),
                                   screen=_window().screen):
        result = bpy.ops.screen.area_join(
            "EXEC_DEFAULT",
            source_xy=(vp.x + vp.width // 2, vp.y + vp.height // 2),
            target_xy=(chat.x + chat.width // 2, chat.y + chat.height // 2))
    assert result == {"FINISHED"}, result
    assert not _chat_areas(), "chat area survived the join"


def _assert_placed(side, want_fraction, axis, screenshot_name):
    chats = _chat_areas()
    assert len(chats) == 1, f"expected exactly one chat area, got {len(chats)}"
    chat = chats[0]
    vp = _viewport()
    assert vp is not None, "viewport vanished"
    got = pl.classify_side(_rect(chat), _rect(vp))
    assert got == side, (
        f"chat rect {_rect(chat)} vs viewport rect {_rect(vp)} "
        f"classified as {got}, expected {side}")
    # requested size check: chat takes `axis` of the combined span
    if axis == "width":
        fraction = chat.width / float(chat.width + vp.width)
    else:
        fraction = chat.height / float(chat.height + vp.height)
    assert abs(fraction - want_fraction) < 0.07, (
        f"chat {axis} fraction {fraction:.2f} far from requested "
        f"{want_fraction:.2f}")
    state[f"rect_{side}"] = _rect(chat)
    _force_ui_redraw()
    path = os.path.join(SHOT_DIR, screenshot_name)
    bpy.ops.screen.screenshot(filepath=path)
    assert os.path.exists(path) and os.path.getsize(path) > 10000, path
    report["notes"].append(
        f"{side}: chat rect={_rect(chat)} viewport rect={_rect(vp)} "
        f"fraction={fraction:.2f} screenshot={path}")


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------

def step_enable_addon():
    import addon_utils
    addons_dir = bpy.utils.user_resource("SCRIPTS", path="addons",
                                         create=True)
    src = os.path.join(REPO_ROOT, "blender_artisan")
    dst = os.path.join(addons_dir, "blender_artisan")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    result = addon_utils.enable("blender_artisan", default_set=True,
                                persistent=False)
    assert result is not None, "addon failed to enable"
    assert bpy.context.preferences.addons.get("blender_artisan") is not None


def step_open_left():
    # LEFT is the default preference — no configuration needed
    assert _prefs().chat_placement == "LEFT"
    assert _prefs().chat_width_pct == 28
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result


def step_assert_left():
    _assert_placed("LEFT", 0.28, "width", "placement_left.png")


def step_close_for_right():
    _close_chat()


def step_open_right():
    _prefs().chat_placement = "RIGHT"
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result


def step_assert_right():
    _assert_placed("RIGHT", 0.28, "width", "placement_right.png")


def step_close_for_bottom():
    _close_chat()


def step_open_bottom():
    _prefs().chat_placement = "BOTTOM"
    _prefs().chat_height_pct = 30
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result


def step_assert_bottom():
    _assert_placed("BOTTOM", 0.30, "height", "placement_bottom.png")


def step_close_for_top():
    _close_chat()


def step_open_top():
    _prefs().chat_placement = "TOP"
    _prefs().chat_height_pct = 30
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result


def step_assert_top():
    # chat must sit ABOVE the viewport: with the bottom-left-origin Area
    # rects (y grows upward) that means the chat's y is higher than the
    # viewport's — the old y-down assumption inverted exactly this case
    _assert_placed("TOP", 0.30, "height", "placement_top.png")


def step_close_for_nonstandard():
    """The nonstandard phase must test *creation*, so close the chat
    first — an open chat would (correctly) be reused instead."""
    _close_chat()


def step_make_nonstandard_layout():
    """Split the viewport into two side-by-side viewports so placement
    happens against a rect that touches neither the window's left nor
    right edge."""
    vp = _viewport()
    assert vp is not None
    with bpy.context.temp_override(window=_window(),
                                   screen=_window().screen, area=vp,
                                   region=vp.regions[0]):
        r = bpy.ops.screen.area_split(direction="VERTICAL", factor=0.3,
                                      cursor=(0, 0))
    assert r == {"FINISHED"}, r


def step_assert_nonstandard_split():
    """The split from the previous stage must have settled into two real
    viewports (rects are asynchronous)."""
    viewports = [a for a in _areas()
                 if a.type == "VIEW_3D" and a.width > 10]
    assert len(viewports) >= 2, (
        f"pre-split did not produce two viewports: "
        f"{[(_rect(a), a.type) for a in _areas()]}")
    report["notes"].append(
        "nonstandard layout: " + str([_rect(v) for v in viewports]))


def step_open_bottom_nonstandard():
    _prefs().chat_placement = "BOTTOM"
    _prefs().chat_height_pct = 30
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result


def step_assert_bottom_nonstandard():
    chat_mod = _chat_mod()
    chats = _chat_areas()
    assert len(chats) == 1, f"expected one chat, got {len(chats)}"
    chat = chats[0]
    vp = _viewport()
    assert vp is not None
    got = pl.classify_side(_rect(chat), _rect(vp))
    assert got == "BOTTOM", (
        f"chat {_rect(chat)} vs largest viewport {_rect(vp)} "
        f"classified as {got}, expected BOTTOM")
    fraction = chat.height / float(chat.height + vp.height)
    assert abs(fraction - 0.30) < 0.07, (
        f"chat height fraction {fraction:.2f} far from 0.30")
    _force_ui_redraw()
    path = os.path.join(SHOT_DIR, "placement_nonstandard.png")
    bpy.ops.screen.screenshot(filepath=path)
    assert os.path.exists(path) and os.path.getsize(path) > 10000, path
    report["notes"].append(
        f"BOTTOM in nonstandard layout: chat={_rect(chat)} "
        f"viewport={_rect(vp)} fraction={fraction:.2f}")


def step_restore_nonstandard_layout():
    """Close the chat, rejoin the second viewport away, and reopen a chat
    in the restored layout so later stages have one to work with."""
    _close_chat()
    viewports = sorted((a for a in _areas() if a.type == "VIEW_3D"
                        and a.width * a.height > 0),
                       key=lambda a: a.width * a.height, reverse=True)
    assert len(viewports) >= 2
    keeper, victim = viewports[0], viewports[1]
    with bpy.context.temp_override(window=_window(),
                                   screen=_window().screen, area=keeper):
        r = bpy.ops.screen.area_join(
            source_xy=(keeper.x + keeper.width // 2,
                       keeper.y + keeper.height // 2),
            target_xy=(victim.x + victim.width // 2,
                       victim.y + victim.height // 2))
    assert r == {"FINISHED"}, r
    report["notes"].append("nonstandard layout restored to one viewport")


def step_mark_restore_rect():
    viewports = [a for a in _areas()
                 if a.type == "VIEW_3D" and a.width * a.height > 0]
    assert len(viewports) == 1, "second viewport survived the rejoin"
    state["restore_rect"] = _rect(viewports[0])


def step_assert_restore_settled():
    """Join geometry settles asynchronously — the viewport rect must be
    stable before anything splits it again."""
    viewports = [a for a in _areas()
                 if a.type == "VIEW_3D" and a.width * a.height > 0]
    assert len(viewports) == 1
    now = _rect(viewports[0])
    assert now == state["restore_rect"], (
        f"viewport rect still moving: {state['restore_rect']} -> {now}")


def step_reopen_after_restore():
    """Reopen the chat in the restored (single-viewport) layout."""
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result


def step_assert_after_restore():
    """Placement works again after the nonstandard layout was undone."""
    chats = _chat_areas()
    assert len(chats) == 1, f"expected one chat, got {len(chats)}"
    vp = _viewport()
    got = pl.classify_side(_rect(chats[0]), _rect(vp))
    assert got == "BOTTOM", (
        f"chat {_rect(chats[0])} vs viewport {_rect(vp)} "
        f"classified {got}, expected BOTTOM")


def step_reuse_and_repeat():
    """Repeated Open Chat must reuse, never duplicate or move."""
    before = [(_rect(a), a.as_pointer()) for a in _chat_areas()]
    assert len(before) == 1
    for _ in range(3):
        result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
        assert result == {"FINISHED"}, result
    _force_ui_redraw()
    after = [(_rect(a), a.as_pointer()) for a in _chat_areas()]
    assert len(after) == 1, f"duplicate chats after repeat: {after}"
    assert after[0][1] == before[0][1], "chat area was replaced"
    assert after[0][0] == before[0][0], \
        f"chat geometry changed on reuse: {before[0][0]} -> {after[0][0]}"
    report["notes"].append("3x Open Chat reused the single existing area")


def step_user_textarea_preserved():
    """An unrelated Text Editor with user work must be left alone."""
    notes = bpy.data.texts.get("UserNotes") or bpy.data.texts.new("UserNotes")
    notes.clear()
    notes.write("MY IMPORTANT USER NOTES — do not touch\nline two\n")
    # give the user a Text Editor showing their notes
    vp = _viewport()
    before = {a.as_pointer() for a in _areas()}
    with bpy.context.temp_override(window=_window(),
                                   screen=_window().screen, area=vp,
                                   region=vp.regions[0]):
        bpy.ops.screen.area_split(direction="VERTICAL", factor=0.35,
                                  cursor=(0, 0))
    _force_ui_redraw()
    new_area = next((a for a in _areas()
                     if a.as_pointer() not in before), None)
    assert new_area is not None, "no area appeared for user notes"
    new_area.type = "TEXT_EDITOR"
    new_area.spaces.active.text = notes
    notes_area_id = new_area.as_pointer()

    areas_before = {a.as_pointer() for a in _areas()}
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")  # reuse mode default
    assert result == {"FINISHED"}, result
    _force_ui_redraw()
    areas_after = {a.as_pointer() for a in _areas()}
    assert areas_before == areas_after, \
        "open_chat created/removed areas while a chat already exists"
    # the user's editor is untouched
    user_area = next((a for a in _areas()
                      if a.as_pointer() == notes_area_id), None)
    assert user_area is not None, "user's Text Editor area disappeared"
    assert user_area.spaces.active.text is not None
    assert user_area.spaces.active.text.name == "UserNotes"
    assert "MY IMPORTANT USER NOTES" in user_area.spaces.active.text.as_string()
    # and it was not adopted as the chat
    assert not any(a.as_pointer() == notes_area_id
                   for a in _chat_areas()), "user editor adopted as chat"
    report["notes"].append("user Text Editor preserved; chat reused elsewhere")


def step_addon_reload():
    import addon_utils
    chats_before = [a.as_pointer() for a in _chat_areas()]
    addon_utils.disable("blender_artisan")
    result = addon_utils.enable("blender_artisan", default_set=True,
                                persistent=False)
    assert result is not None
    _force_ui_redraw()
    # the area survives the reload (it is plain Blender layout + a
    # fake-user Text datablock); Open Chat must reconnect, not duplicate
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result
    _force_ui_redraw()
    chats_after = [a.as_pointer() for a in _chat_areas()]
    assert len(chats_after) == 1, \
        f"expected one chat after reload, got {chats_after}"
    assert chats_after[0] in chats_before, "chat area was replaced on reload"
    assert bpy.data.texts.get("ArtisanChatLog") is not None, \
        "chat log datablock lost across addon reload"
    report["notes"].append("addon reload reconnected the existing chat")


def _chat_mod():
    return sys.modules["blender_artisan.bridge.chat"]


def _render_mode(mode):
    """Force a full re-render in the given display mode; return the text."""
    chat_mod = _chat_mod()
    _prefs().chat_display_mode = mode
    chat_mod._last_rendered = ""  # force rewrite
    chat_mod.render()
    return bpy.data.texts["ArtisanChatLog"].as_string()


def _seed_marker_timeline():
    """Seed one distinctive entry per structured event kind."""
    from types import SimpleNamespace
    chat_mod = _chat_mod()
    chat_mod.reset_timeline()
    events = [
        SimpleNamespace(kind="user", message="MARK_USER narrow the jaw",
                        data=None),
        SimpleNamespace(kind="assistant", message="ok",
                        data={"text": "MARK_REPLY jaw narrowed",
                              "reasoning": "MARK_REASON thinking",
                              "usage": {"total_tokens": 5}}),
        SimpleNamespace(kind="tool", message="fake.op",
                        data={"tool": "execute", "operation": "fake.op",
                              "arguments": {"operation": "fake.op",
                                            "parameters":
                                                {"p": "MARK_ARGS"}},
                              "ok": True, "duration_s": 0.2,
                              "summary": '{"m": "MARK_SUMMARY"}',
                              "payload": {"raw": "MARK_PAYLOAD"}}),
        SimpleNamespace(kind="state", message="MARK_STATE idle->requesting",
                        data=None),
        SimpleNamespace(kind="log",
                        message="MARK_DIAG namespace inventory", data=None),
        SimpleNamespace(kind="error", message="MARK_ERROR transport blip",
                        data=None),
        SimpleNamespace(kind="approval", message="MARK_APPROVAL delete?",
                        data={"operation": "mesh.delete"}),
    ]
    for ev in events:
        chat_mod.on_session_event(ev)
    chat_mod.on_stream_event({"type": "reasoning",
                              "text": "MARK_LIVE_REASON"})
    chat_mod.on_stream_event({"type": "content", "text": "MARK_LIVE_TEXT"})


def step_display_modes():
    """Clean/Balanced/Debug filter the structured history at render time;
    Clean and Balanced never show raw tool JSON; switching modes restores
    full detail immediately."""
    _seed_marker_timeline()

    clean = _render_mode("CLEAN")
    for m in ("MARK_USER", "MARK_REPLY", "MARK_ERROR", "MARK_APPROVAL",
              "MARK_LIVE_TEXT"):
        assert m in clean, f"CLEAN must show {m}"
    for m in ("MARK_REASON", "⚙", "MARK_ARGS", "MARK_PAYLOAD",
              "MARK_SUMMARY", "MARK_STATE", "MARK_DIAG",
              "MARK_LIVE_REASON", "args:", "full payload:"):
        assert m not in clean, f"CLEAN must hide {m}"

    balanced = _render_mode("BALANCED")
    for m in ("MARK_REASON", "⚙ fake.op", "✓", "MARK_ERROR",
              "MARK_APPROVAL", "MARK_USER"):
        assert m in balanced, f"BALANCED must show {m}"
    for m in ("MARK_ARGS", "MARK_PAYLOAD", "MARK_SUMMARY", "MARK_STATE",
              "MARK_DIAG", "args:", "full payload:"):
        assert m not in balanced, f"BALANCED must hide {m}"

    debug = _render_mode("DEBUG")
    for m in ("MARK_REASON", "⚙ fake.op", "MARK_ARGS", "MARK_SUMMARY",
              "MARK_STATE", "MARK_DIAG", "MARK_LIVE_REASON", "MARK_ERROR",
              "MARK_APPROVAL"):
        assert m in debug, f"DEBUG must show {m}"
    assert "MARK_PAYLOAD" not in debug  # payload needs the verbose toggle
    bpy.context.scene.artisan.chat_verbose = True
    debug = _render_mode("DEBUG")
    assert "MARK_PAYLOAD" in debug and "full payload:" in debug

    # switching away from Clean and back loses nothing
    again = _render_mode("DEBUG")
    assert "MARK_PAYLOAD" in again and "MARK_ARGS" in again
    bpy.context.scene.artisan.chat_verbose = False
    # clear the live-stream buffer so later steps start clean
    chat_mod = _chat_mod()
    chat_mod._live["content"] = ""
    chat_mod._live["reasoning"] = ""
    chat_mod._streaming = False
    report["notes"].append("display modes filter/restore correctly "
                           "(clean hides tool JSON in both quiet modes)")


def step_toggle_close():
    """Close Chat closes only the chat area; session, history, viewport,
    and unrelated editors survive."""
    chat_mod = _chat_mod()
    sb = sys.modules["blender_artisan.bridge.session_bridge"]
    # sentinel proves close/reopen never touch the session object;
    # shaped like an in-flight session so the renderer can read it
    from types import SimpleNamespace
    sentinel = SimpleNamespace(
        state=SimpleNamespace(value="requesting"),
        iterations=1, config=SimpleNamespace(max_iterations=25),
        messages=[{"role": "user", "content": "MARK_USER narrow the jaw"}],
        queued_count=0, restored=False)
    old_session = sb._session
    sb._session = sentinel
    state["sentinel"] = sentinel
    state["old_session"] = old_session

    assert chat_mod.find_chat_area()[0] is not None, "no chat to close"
    result = bpy.ops.artisan.toggle_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result
    assert chat_mod.find_chat_area()[0] is None, "chat still open"
    # viewport and unrelated editors preserved
    assert _viewport() is not None, "viewport destroyed by close"
    assert any(a.type == "TEXT_EDITOR"
               for a in _areas()), "user Text Editor destroyed"
    # session and conversation preserved
    assert sb.get_session() is sentinel, "session object changed on close"
    body = bpy.data.texts["ArtisanChatLog"].as_string()
    assert "MARK_USER" in body, "conversation history lost on close"
    report["notes"].append("toggle-close preserved session/history/viewport")


def step_toggle_reopen():
    """Reopen via the toggle (asynchronous placement)."""
    # earlier stages left the preference on BOTTOM; the reopen must
    # honor whatever placement is configured
    _prefs().chat_placement = "LEFT"
    result = bpy.ops.artisan.toggle_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result


def step_toggle_reopen_verified():
    chat_mod = _chat_mod()
    sb = sys.modules["blender_artisan.bridge.session_bridge"]
    area, _space = chat_mod.find_chat_area()
    assert area is not None, "chat did not reappear after reopen"
    vp = _viewport()
    side = pl.classify_side(_rect(area), _rect(vp))
    assert side == "LEFT", f"reopened chat placed {side}, expected LEFT"
    assert sb.get_session() is state["sentinel"], \
        "session object changed across close/reopen"
    # conversation reconnected: the render timer refills the area
    chat_mod._last_rendered = ""
    chat_mod.render()
    body = bpy.data.texts["ArtisanChatLog"].as_string()
    assert "MARK_USER" in body, "reopened chat lost the conversation"
    assert "MARK_REPLY" in body
    _force_ui_redraw()
    path = os.path.join(SHOT_DIR, "chat_reopened.png")
    bpy.ops.screen.screenshot(filepath=path)
    assert os.path.exists(path) and os.path.getsize(path) > 10000
    # restore the real session reference
    sb._session = state.pop("old_session", None)
    report["notes"].append(
        f"reopened chat reconnected at {side} placement; "
        f"screenshot={path}")


def step_manual_close():
    """If the user manually changes the chat editor's type, chat detection
    drops it and the toggle opens a fresh chat instead."""
    chat_mod = _chat_mod()
    area, _space = chat_mod.find_chat_area()
    assert area is not None
    area.type = "CONSOLE"  # manual editor-type change
    _force_ui_redraw()
    assert chat_mod.find_chat_area()[0] is None, \
        "chat detection ignored the manual editor-type change"
    state["console_area_id"] = None
    result = bpy.ops.artisan.toggle_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result


def step_manual_reopen_verified():
    chat_mod = _chat_mod()
    areas = _chat_areas()
    assert len(areas) == 1, f"expected one fresh chat, got {len(areas)}"
    # the manually changed editor was left alone (not reused/overwritten)
    console = [a for a in _areas() if a.type == "CONSOLE"]
    assert console, "manually changed editor vanished"
    report["notes"].append("manual editor-type change detected; fresh "
                           "chat opened; unrelated editor untouched")


def step_save_for_reopen():
    """Save the project; the reopen half of this test runs in a FRESH
    Blender process (see run_gui_placement_tests.sh) — reloading a file
    from inside a running scripted session crashes Blender's area system,
    while a fresh process is exactly what a user experiences."""
    assert len(_chat_areas()) == 1
    blend_path = os.path.join(SHOT_DIR, "reopen_test.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    assert os.path.exists(blend_path)
    report["notes"].append(f"saved project for reopen test: {blend_path}")


def step_reopen_reconnected():
    """Runs in the fresh process that opened the saved .blend."""
    import addon_utils
    result = addon_utils.enable("blender_artisan", default_set=True,
                                persistent=False)
    assert result is not None
    _force_ui_redraw()
    chats = _chat_areas()
    assert len(chats) == 1, \
        f"saved chat area not detected after reopen: {len(chats)} found"
    assert bpy.data.texts.get("ArtisanChatLog") is not None, \
        "chat log datablock did not survive the .blend round-trip"
    # reconnection: Open Chat must reuse the restored area, not duplicate
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result
    _force_ui_redraw()
    assert len(_chat_areas()) == 1, "open_chat duplicated after reopen"
    path = os.path.join(SHOT_DIR, "reopen_reconnected.png")
    bpy.ops.screen.screenshot(filepath=path)
    assert os.path.exists(path) and os.path.getsize(path) > 10000, path
    report["notes"].append("project reopened in a fresh Blender process; "
                           "chat area reconnected without duplication")


STAGES = [
    (1.0, [("enable_addon", step_enable_addon)]),
    (0.5, [("open_left", step_open_left)]),
    (2.0, [("assert_left", step_assert_left)]),
    (0.5, [("close_for_right", step_close_for_right)]),
    (0.5, [("open_right", step_open_right)]),
    (2.0, [("assert_right", step_assert_right)]),
    (0.5, [("close_for_bottom", step_close_for_bottom)]),
    (0.5, [("open_bottom", step_open_bottom)]),
    (2.0, [("assert_bottom", step_assert_bottom)]),
    (0.5, [("close_for_top", step_close_for_top)]),
    (0.5, [("open_top", step_open_top)]),
    (2.0, [("assert_top", step_assert_top)]),
    (0.5, [("close_for_nonstandard", step_close_for_nonstandard)]),
    (0.5, [("make_nonstandard_layout",
            step_make_nonstandard_layout)]),
    (1.0, [("assert_nonstandard_split",
            step_assert_nonstandard_split)]),
    (0.5, [("open_bottom_nonstandard",
            step_open_bottom_nonstandard)]),
    (2.0, [("assert_bottom_nonstandard",
            step_assert_bottom_nonstandard)]),
    (0.5, [("restore_nonstandard_layout",
            step_restore_nonstandard_layout)]),
    (1.5, [("mark_restore_rect", step_mark_restore_rect)]),
    (1.0, [("assert_restore_settled", step_assert_restore_settled)]),
    (0.5, [("reopen_after_restore", step_reopen_after_restore)]),
    (2.0, [("assert_after_restore", step_assert_after_restore)]),
    (0.5, [("reuse_and_repeat", step_reuse_and_repeat)]),
    (1.0, [("user_textarea_preserved", step_user_textarea_preserved)]),
    (0.5, [("addon_reload", step_addon_reload)]),
    (0.5, [("display_modes", step_display_modes)]),
    (0.3, [("toggle_close", step_toggle_close)]),
    (0.5, [("toggle_reopen", step_toggle_reopen)]),
    (2.0, [("toggle_reopen_verified", step_toggle_reopen_verified)]),
    (0.5, [("manual_close", step_manual_close)]),
    (2.0, [("manual_reopen_verified", step_manual_reopen_verified)]),
    (0.5, [("save_for_reopen", step_save_for_reopen)]),
]

# second half of the placement suite: runs in the fresh Blender process
# that opens the saved .blend (ARTISAN_REOPEN_BLEND set by the runner)
REOPEN_STAGES = [
    (1.0, [("reopen_reconnected", step_reopen_reconnected)]),
]


def main():
    import time as _time
    ns = bpy.app.driver_namespace

    def _beat():
        ns["heartbeat"] = ns.get("heartbeat", 0) + 1
        return 0.1
    bpy.app.timers.register(_beat, first_interval=0.1)

    # stage watchdog: a reliable FAILURE exit path. bpy.app.timers
    # callbacks must return a float interval (True/False silently kills
    # the driver), so any hung stage — a blocked operator, a dead driver
    # timer — is caught here by wall clock, the report is finalized with
    # an explicit failure, and Blender quits instead of idling until the
    # runner's external timeout.
    t0 = _time.monotonic()
    LIMIT_S = 150.0

    def _watchdog():
        elapsed = _time.monotonic() - t0
        if elapsed > LIMIT_S:
            report["steps"].append({
                "step": ns.get("artisan_stage", "<unknown>"),
                "ok": False,
                "error": (f"stage watchdog: no progress for "
                          f"{elapsed:.0f}s (limit {LIMIT_S:.0f}s)")})
            flush()
            print(f"[gui-place] WATCHDOG firing at {elapsed:.0f}s",
                  flush=True)
            bpy.ops.wm.quit_blender()
            return None
        return 2.0
    bpy.app.timers.register(_watchdog, first_interval=2.0)

    stages = REOPEN_STAGES if os.environ.get("ARTISAN_REOPEN_BLEND") else STAGES

    def _make_stage(idx):
        _delay, steps = stages[idx]

        def _run():
            for name, fn in steps:
                ns["artisan_stage"] = name
                record(name, fn)
            flush()
            if idx + 1 < len(stages):
                nxt = _make_stage(idx + 1)
                bpy.app.timers.register(nxt,
                                        first_interval=stages[idx + 1][0])
            else:
                finish()
            return None
        return _run

    def finish():
        flush()
        bpy.ops.wm.quit_blender()

    bpy.app.timers.register(_make_stage(0),
                            first_interval=stages[0][0])


main()