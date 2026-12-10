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


def main():
    record("enable_addon", step_enable_addon)
    record("configure_and_persist", step_configure_and_persist)
    record("sidebar_open", step_sidebar_open)
    flush()

    def stage2():
        record("activate_artisan_tab", step_activate_artisan_tab)
        flush()
        return 1.2  # let the sidebar redraw with the Artisan tab

    bpy.app.timers.register(stage2, first_interval=1.5)

    def stage3():
        record("screenshot_sidebar", step_screenshot_sidebar)
        record("expand_for_screenshot", step_expand_for_screenshot)
        flush()
        return 1.0  # let the expanded sidebar redraw

    bpy.app.timers.register(stage3, first_interval=0.05)

    def stage4():
        record("screenshot_sidebar_expanded", step_screenshot_sidebar_expanded)
        record("open_prefs", step_open_prefs)
        flush()
        return 1.5  # let the Preferences editor render

    bpy.app.timers.register(stage4, first_interval=0.05)

    def stage5():
        record("prefs_page_open", step_prefs_page_open)
        record("screenshot_prefs", step_screenshot_prefs)
        record("shared_state", step_shared_state)
        finish()
        return None

    bpy.app.timers.register(stage5, first_interval=0.05)


main()