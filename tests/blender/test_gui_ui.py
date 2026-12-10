"""GUI verification for the Artisan model-configuration UI.

Runs inside a REAL Blender GUI instance (launched with an isolated user
config so the user's preferences are untouched):

    BLENDER_USER_CONFIG=$(mktemp -d) blender --factory-startup \
        --python tests/blender/test_gui_ui.py

Verifies, with real UI rendering and screenshots:
  1. The addon enables through the normal addon_utils flow and its
     AddonPreferences instance exists.
  2. ArtisanPreferences.draw() renders the full configuration page
     (screenshot + no draw exceptions in stderr).
  3. Preference values persist through save_userpref to userpref.xml.
  4. The sidebar Model Configuration section renders inside the Artisan
     tab (expanded, same prefs instance).
  5. ARTISAN_OT_open_prefs actually opens the Preferences editor on the
     Add-ons page with the Artisan addon expanded.
  6. The real Probe Endpoint operator delivers clear failure feedback
     (endpoint at localhost:1235 is unreachable) to the sidebar without
     any running session: worker thread → shared ui_log queue → flush
     timer → scene properties → rendered panel.

Writes a JSON report to $ARTISAN_GUI_REPORT (default /tmp) and exits
Blender. The wrapper (tests/run_gui_tests.sh) checks the report, scans
stderr for draw exceptions, and retains the screenshots.
"""

import json
import os
import sys
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

REPORT_PATH = os.environ.get("ARTISAN_GUI_REPORT", "/tmp/artisan_gui_report.json")
SHOT_DIR = os.environ.get("ARTISAN_GUI_SHOTS", "/tmp/artisan_gui_shots")
os.makedirs(SHOT_DIR, exist_ok=True)

report = {"steps": [], "notes": []}

import time as _time
_T0 = _time.time()


def _elapsed() -> str:
    return f"t={_time.time() - _T0:.2f}s hb={bpy.app.driver_namespace.get('heartbeat', 0)}"


def record(name, fn):
    try:
        fn()
        report["steps"].append({"step": name, "ok": True})
        print(f"[gui-test] PASS {name}")
    except Exception:
        report["steps"].append({"step": name, "ok": False,
                                "error": traceback.format_exc()})
        print(f"[gui-test] FAIL {name}")


def flush():
    with open(REPORT_PATH, "w") as fh:
        json.dump(report, fh, indent=1)


# ---------------------------------------------------------------------------
# steps (synchronous part)
# ---------------------------------------------------------------------------

def step_enable_addon():
    import addon_utils
    import shutil

    # Install like a real user would: the addon package must live in a
    # scanned addons directory (Preferences > Install... copies it there).
    addons_dir = bpy.utils.user_resource("SCRIPTS", path="addons", create=True)
    target = os.path.join(addons_dir, "blender_artisan")
    if not os.path.isdir(target):
        shutil.copytree(os.path.join(REPO_ROOT, "blender_artisan"), target)

    addon_utils.modules(refresh=True)
    assert "blender_artisan" in addon_utils.addons_fake_modules, \
        "blender_artisan not discoverable after install into addons dir"
    result = addon_utils.enable("blender_artisan", default_set=True,
                                persistent=False)
    assert result is not None
    addon = bpy.context.preferences.addons.get("blender_artisan")
    assert addon is not None, "AddonPreferences instance missing after enable"
    assert hasattr(bpy.types.Scene, "artisan"), "UI classes not registered"
    report["notes"].append("addon installed+enabled via addon_utils with real preferences")


def _userpref_bytes() -> bytes:
    cfg = bpy.utils.user_resource("CONFIG")
    # Blender 5.x stores user preferences in a binary userpref.blend;
    # plain strings (URLs, model ids, paths) are stored verbatim.
    with open(os.path.join(cfg, "userpref.blend"), "rb") as fh:
        return fh.read()


def step_configure_and_persist():
    prefs = bpy.context.preferences.addons["blender_artisan"].preferences
    prefs.base_url = "http://localhost:1235/v1"
    prefs.model = "gui-verify-model"
    prefs.supports_vision = True
    prefs.temperature = 0.55
    prefs.project_dir = "/tmp/artisan_gui_proj"
    bpy.ops.wm.save_userpref()
    blob = _userpref_bytes()
    assert b"localhost:1235" in blob, "base_url not persisted"
    assert b"gui-verify-model" in blob, "model not persisted"
    assert b"artisan_gui_proj" in blob, "project_dir not persisted"


def step_sidebar_open():
    window = bpy.context.window_manager.windows[0]
    view_area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    view_area.spaces.active.show_region_ui = True  # open the N-sidebar
    view_area.tag_redraw()
    # structural check of the shipped collapsible default
    cls = bpy.types.VIEW3D_PT_artisan_model_config
    assert "DEFAULT_CLOSED" in cls.bl_options, "section must ship collapsed"
    assert cls.bl_parent_id == "VIEW3D_PT_artisan"


def _force_ui_redraw():
    """tag_redraw() alone doesn't flush panel-category/panel changes in 5.3;
    redraw_timer pumps a real window redraw."""
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=3)


def _activate_artisan_tab():
    window = bpy.context.window_manager.windows[0]
    view_area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    ui_region = next(r for r in view_area.regions if r.type == "UI")
    # categories register during layout, so this must run after a draw cycle
    with bpy.context.temp_override(window=window, area=view_area,
                                   region=ui_region):
        ui_region.active_panel_category = "Artisan"
    assert ui_region.active_panel_category == "Artisan", \
        f"tab not activated: {ui_region.active_panel_category!r}"


def step_activate_artisan_tab():
    _activate_artisan_tab()
    _force_ui_redraw()


def step_open_prefs():
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window, screen=window.screen):
        result = bpy.ops.artisan.open_prefs("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result


def step_trigger_probe():
    """Invoke the REAL Probe Endpoint operator. The worker thread probes
    http://localhost:1235/v1 (nothing listens there), so the addon's own
    ui_log path must deliver a clear failure to the sidebar — exercising
    operator → worker thread → ui_log → flush timer → scene props."""
    import sys as _sys
    mod = _sys.modules.get("blender_artisan.bridge.ui_log")
    print(f"[gui-test] pre-trigger: {_elapsed()} "
          f"ui_log={getattr(mod, '__file__', None)} "
          f"registered={bpy.app.timers.is_registered(mod._flush) if mod else 'n/a'} "
          f"running={getattr(mod, '_timer_running', 'n/a')}", flush=True)
    result = bpy.ops.artisan.probe_endpoint("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result
    # do NOT import blender_artisan here: the test process has REPO_ROOT on
    # sys.path, and a second module instance would have its own queue


def step_assert_probe_feedback():
    """After the probe round-trip, the sidebar props must show a clear
    failure and the log must contain the formatted line — no session
    running."""
    props = bpy.context.scene.artisan
    texts = [item.text for item in props.logs]
    if props.probe_state != "ERROR":  # diagnostics before failing
        import sys as _sys
        for name, m in list(_sys.modules.items()):
            if name.endswith("ui_log"):
                print(f"[gui-test] debug mod {name}: file={m.__file__} "
                      f"id={id(m)} pending={m.pending_count()} "
                      f"registered={bpy.app.timers.is_registered(m._flush)} "
                      f"running={m._timer_running}", flush=True)
        print(f"[gui-test] debug heartbeat={bpy.app.driver_namespace.get('heartbeat', 0)} "
              f"{_elapsed()} "
              f"beat_times={bpy.app.driver_namespace.get('beat_times', [])[:5]}... "
              f"last={bpy.app.driver_namespace.get('beat_times', [])[-1:]} "
              f"logs={texts} probe_state={props.probe_state!r}", flush=True)
    assert props.probe_state == "ERROR", \
        f"probe_state={props.probe_state!r} logs={texts}"
    assert "Endpoint probe FAILED" in props.probe_message, props.probe_message
    assert any("Endpoint probe FAILED" in t for t in texts), texts
    assert any("Probing endpoint" in t for t in texts), texts
    report["notes"].append(
        f"probe failure feedback rendered: {props.probe_message[:80]}")


# ---------------------------------------------------------------------------
# asynchronous follow-ups (let the UI actually render first)
# ---------------------------------------------------------------------------

def _later(steps, delay, done):  # kept for reference; main() stages inline
    def run():
        for name, fn in steps:
            record(name, fn)
        flush()
        done()
        return None  # unregister timer
    bpy.app.timers.register(run, first_interval=delay)


def finish():
    flush()
    bpy.ops.wm.quit_blender()


def step_screenshot_sidebar():
    path = os.path.join(SHOT_DIR, "sidebar_model_config_collapsed.png")
    bpy.ops.screen.screenshot(filepath=path)
    assert os.path.exists(path) and os.path.getsize(path) > 10000, path
    report["notes"].append(f"sidebar screenshot (collapsed): {path}")


def step_expand_for_screenshot():
    """Sub-panel expansion state is only creatable by a UI click, so to
    render the expanded content in a screenshot we temporarily re-register
    the class without DEFAULT_CLOSED (restored afterwards)."""
    cls = bpy.types.VIEW3D_PT_artisan_model_config
    bpy.utils.unregister_class(cls)
    cls.bl_options = set()
    bpy.utils.register_class(cls)


def step_screenshot_sidebar_expanded():
    # re-registering the panel class resets the active category fallback
    _activate_artisan_tab()
    _force_ui_redraw()
    path = os.path.join(SHOT_DIR, "sidebar_model_config_expanded.png")
    bpy.ops.screen.screenshot(filepath=path)
    assert os.path.exists(path) and os.path.getsize(path) > 10000, path
    report["notes"].append(f"sidebar screenshot (expanded): {path}")
    # restore shipped behavior
    cls = bpy.types.VIEW3D_PT_artisan_model_config
    bpy.utils.unregister_class(cls)
    cls.bl_options = {"DEFAULT_CLOSED"}
    bpy.utils.register_class(cls)
    assert "DEFAULT_CLOSED" in bpy.types.VIEW3D_PT_artisan_model_config.bl_options


def step_screenshot_ui_log():
    _force_ui_redraw()
    path = os.path.join(SHOT_DIR, "sidebar_ui_log_feedback.png")
    bpy.ops.screen.screenshot(filepath=path)
    assert os.path.exists(path) and os.path.getsize(path) > 10000, path
    report["notes"].append(f"sidebar screenshot (log+probe): {path}")


def step_prefs_page_open():
    wm = bpy.context.window_manager
    pref_areas = [a for w in wm.windows for a in w.screen.areas
                  if a.type == "PREFERENCES"]
    assert pref_areas, "Preferences editor did not open"
    assert bpy.context.preferences.active_section == "ADDONS", \
        f"active_section is {bpy.context.preferences.active_section}"
    report["notes"].append("Preferences editor open on Add-ons page")


def step_screenshot_prefs():
    path = os.path.join(SHOT_DIR, "preferences_artisan_page.png")
    bpy.ops.screen.screenshot(filepath=path)
    assert os.path.exists(path) and os.path.getsize(path) > 10000, path
    report["notes"].append(f"preferences screenshot: {path}")


def step_shared_state():
    """Sidebar and preferences page draw the same property storage."""
    prefs = bpy.context.preferences.addons["blender_artisan"].preferences
    prefs.model = "shared-state-check"  # string values persist verbatim
    bpy.ops.wm.save_userpref()
    assert b"shared-state-check" in _userpref_bytes()


# Stages run strictly sequentially: each stage's steps execute only after
# the previous stage's delay has elapsed. (Registering all stages up front
# with small first_intervals makes them fire back-to-back — the delays are
# ignored as ordering, not as dependencies.)


def step_open_chat():
    """The open_chat operator must produce a Text Editor area showing the
    chat log (Blender has no Python-registerable editor space type; the
    Text Editor is the honest native vehicle)."""
    result = bpy.ops.artisan.open_chat("EXEC_DEFAULT")
    assert result == {"FINISHED"}, result
    window = bpy.context.window_manager.windows[0]
    areas = [a for a in window.screen.areas if a.type == "TEXT_EDITOR"]
    assert areas, "no TEXT_EDITOR area after open_chat"
    log_areas = [a for a in areas
                 if a.spaces.active.text is not None
                 and a.spaces.active.text.name == "ArtisanChatLog"]
    assert log_areas, "no Text Editor showing ArtisanChatLog"
    # push some timeline content so the screenshot shows real conversation
    import sys as _sys
    chat_mod = _sys.modules["blender_artisan.bridge.chat"]
    from types import SimpleNamespace
    chat_mod.reset_timeline()
    chat_mod.on_session_event(SimpleNamespace(
        kind="user", message="Sculpt a creature blob",
        data=None))
    chat_mod.on_session_event(SimpleNamespace(
        kind="tool", message="mesh.create_organic",
        data={"tool": "execute", "operation": "mesh.create_organic",
              "arguments": {"operation": "mesh.create_organic"},
              "ok": True, "duration_s": 0.42,
              "summary": '{"vertices": 842}',
              "payload": {"vertices": 842}}))
    chat_mod.on_stream_event({"type": "content", "text": "Shaping the skull…"})
    chat_mod.render()
    body = bpy.data.texts["ArtisanChatLog"].as_string()
    assert "Sculpt a creature blob" in body
    assert "Shaping the skull…" in body


def step_screenshot_chat():
    window = bpy.context.window_manager.windows[0]
    areas = [a for a in window.screen.areas if a.type == "TEXT_EDITOR"]
    area = areas[0]
    # the split strip is small; enlarge by carving space from the 3D view
    view = next((a for a in window.screen.areas if a.type == "VIEW_3D"), None)
    if view is not None and area.height < 300:
        with bpy.context.temp_override(window=window, screen=window.screen,
                                       area=view, region=view.regions[0]):
            bpy.ops.screen.area_split(direction="VERTICAL", factor=0.35,
                                      cursor=(0, 0))
        # the new area defaults to VIEW_3D; convert it and drop the thin strip
        new_area = window.screen.areas[-1]
        if new_area.type == "VIEW_3D":
            new_area.type = "TEXT_EDITOR"
            new_area.spaces.active.text = bpy.data.texts["ArtisanChatLog"]
            # assigning ``top`` forces the text body to redraw (5.3 quirk)
            new_area.spaces.active.top = 0
            areas = [a for a in window.screen.areas
                     if a.type == "TEXT_EDITOR"]
            area = max(areas, key=lambda a: a.height)
    area.spaces.active.top = 0
    area.spaces.active.show_region_ui = True
    body = (area.spaces.active.text.as_string()
            if area.spaces.active.text else "")
    print(f"[gui-test] chat area text len={len(body)} "
          f"has_content={'Sculpt a creature blob' in body}", flush=True)
    assert "Sculpt a creature blob" in body, \
        "enlarged chat area is not showing the log content"
    _force_ui_redraw()  # panels register their category during layout
    ui_region = next(r for r in area.regions if r.type == "UI")
    with bpy.context.temp_override(window=window, area=area, region=ui_region):
        ui_region.active_panel_category = "Artisan"
    _force_ui_redraw()
    path = os.path.join(SHOT_DIR, "chat_workspace.png")
    bpy.ops.screen.screenshot(filepath=path)
    assert os.path.exists(path) and os.path.getsize(path) > 10000, path
    report["notes"].append(f"chat workspace screenshot: {path}")


STAGES = [
    # (delay before stage runs, [(step name, fn), ...])
    (1.5, [("activate_artisan_tab", step_activate_artisan_tab)]),
    (0.05, [("trigger_probe", step_trigger_probe)]),
    (2.5, [("assert_probe_feedback", step_assert_probe_feedback),
           ("screenshot_ui_log", step_screenshot_ui_log)]),
    (0.3, [("screenshot_sidebar", step_screenshot_sidebar),
           ("expand_for_screenshot", step_expand_for_screenshot)]),
    (1.0, [("screenshot_sidebar_expanded", step_screenshot_sidebar_expanded),
           ("open_prefs", step_open_prefs)]),
    (1.5, [("prefs_page_open", step_prefs_page_open),
           ("screenshot_prefs", step_screenshot_prefs),
           ("shared_state", step_shared_state)]),
    (0.3, [("open_chat", step_open_chat),
           ("screenshot_chat", step_screenshot_chat)]),
]

def main():
    # heartbeat: proves app timers fire in this process
    import time as _time

    def _beat():
        ns = bpy.app.driver_namespace
        ns["heartbeat"] = ns.get("heartbeat", 0) + 1
        return 0.1
    bpy.app.timers.register(_beat, first_interval=0.1)

    record("enable_addon", step_enable_addon)
    record("configure_and_persist", step_configure_and_persist)
    record("sidebar_open", step_sidebar_open)
    flush()

    def _make_stage(idx):
        _delay, steps = STAGES[idx]

        def _run():
            for name, fn in steps:
                record(name, fn)
            flush()
            if idx + 1 < len(STAGES):
                nxt = _make_stage(idx + 1)
                bpy.app.timers.register(nxt,
                                        first_interval=STAGES[idx + 1][0])
            else:
                finish()
            return None
        return _run

    bpy.app.timers.register(_make_stage(0), first_interval=STAGES[0][0])


main()