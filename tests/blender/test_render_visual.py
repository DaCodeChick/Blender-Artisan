"""Blender integration tests for the diagnostic render rig's visual checks.

Run headlessly:
    blender --background --python tests/blender/test_render_visual.py
or via the wrapper:
    ./tests/run_render_visual_tests.sh

Regression target: the original defect where the diagnostic sun kept its
default rotation (straight down) with no ambient fill, so vertical walls
rendered pure black against the transparent film and the renders hid the
geometry they were meant to show (measured dark-foreground fraction 1.0
on the head base). The rig now uses a camera-relative aimed key light plus
uniform ambient fill, bounds-based framing, and per-render measured visual
checks (presence / framing / alignment / illumination / connectivity).

These tests assert mechanical properties only. A passing test does NOT
claim anatomical likeness or artistic quality.
"""

import math
import os
import sys
import tempfile
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.errors import PreconditionsError  # noqa: E402
from blender_artisan.core.project import ProjectState  # noqa: E402

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print(f"PASS  {name}")
    except Exception:
        RESULTS.append((name, False, traceback.format_exc()))
        print(f"FAIL  {name}\n{traceback.format_exc()}")


def make_ctx():
    project_dir = tempfile.mkdtemp(prefix="artisan_render_")
    project = ProjectState.load(project_dir)
    registry = register_ops.get_registry()
    return BlenderContext(
        scene=SceneService(),
        render=RenderService(project_dir),
        checkpoints=CheckpointService(project, project_dir),
        project=project,
        registry=registry,
        project_dir=project_dir,
        config={},
    )


def add_cube(name, size=2.0, location=(0, 0, 0), rotation=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location,
                                    rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def assert_visuals_ok(result, views):
    assert result["visual_ok"], f"visual_ok false: {result['renders']}"
    by_view = {r["view"]: r for r in result["renders"]}
    for view in views:
        entry = by_view[view]
        v = entry["visual"]
        assert v["ok"], f"{view}: checks failed: {v['checks']}"
        assert v["foreground_fraction"] > 0.02, f"{view}: empty render"
        assert v["dark_foreground_fraction"] <= 0.15, \
            f"{view}: too much unlit foreground ({v['dark_foreground_fraction']})"
        assert v["components"] == 1, f"{view}: silhouette split"
        assert not v["touches_border"], f"{view}: silhouette touches border"


VIEWS = ["front", "side", "three_quarter"]


def test_cube_three_views():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    add_cube("Cube")
    ctx = make_ctx()
    result = ctx.render.render_views("Cube", VIEWS)
    assert_visuals_ok(result, VIEWS)


def test_lighting_regression_dark_fraction():
    """The original defect: unlit black surfaces. With the fixed rig the
    front view of a cube must be almost fully lit (key light is
    camera-relative, so the camera-facing side is always the lit side)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    add_cube("Cube")
    ctx = make_ctx()
    result = ctx.render.render_views("Cube", ["front"])
    v = result["renders"][0]["visual"]
    assert v["dark_foreground_fraction"] <= 0.05, \
        f"camera-facing side still unlit: {v}"


def test_scale_invariance():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    add_cube("Tiny", size=0.2)
    add_cube("Huge", size=20.0, location=(50, 0, 0))
    ctx = make_ctx()
    for name in ("Tiny", "Huge"):
        result = ctx.render.render_views(name, ["front", "three_quarter"])
        assert_visuals_ok(result, ["front", "three_quarter"])


def test_orientation_invariance():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    add_cube("Tilted", size=2.0, rotation=(math.radians(35),
                                              math.radians(20), 0.0))
    ctx = make_ctx()
    result = ctx.render.render_views("Tilted", VIEWS)
    assert_visuals_ok(result, VIEWS)


def test_head_base_loft_visuals():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()

    def ring(rx, ry, z, n=16):
        return [[rx * math.cos(2 * math.pi * k / n),
                 ry * math.sin(2 * math.pi * k / n), z] for k in range(n)]

    profiles = [ring(0.32, 0.30, 0.00), ring(0.52, 0.55, 0.45),
                ring(0.66, 0.68, 0.95), ring(0.72, 0.74, 1.55),
                ring(0.40, 0.42, 2.15)]
    r = ctx.registry.execute(ctx, "mesh.loft",
                             {"profiles": profiles, "name": "HeadBase",
                              "cap_end": True})
    assert r.ok, r.to_dict()
    result = ctx.render.render_views("HeadBase", VIEWS)
    assert_visuals_ok(result, VIEWS)


def test_scene_settings_restored():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    add_cube("Cube")
    ctx = make_ctx()
    scene = bpy.context.scene
    old_engine = scene.render.engine
    old_transform = scene.view_settings.view_transform
    old_world = scene.world
    old_camera = scene.camera
    old_res = scene.render.resolution_x
    ctx.render.render_views("Cube", ["front"], resolution=256)
    assert scene.render.engine == old_engine
    assert scene.view_settings.view_transform == old_transform
    assert scene.world is old_world
    assert scene.camera is old_camera
    assert scene.render.resolution_x == old_res


def test_analyze_missing_file_raises():
    ctx = make_ctx()
    try:
        ctx.render._analyze_render("/nonexistent/render.png",
                                   bpy.context.scene, None, [], 512)
    except PreconditionsError:
        return
    raise AssertionError("expected PreconditionsError for missing render")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            check(name, fn)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} render visual tests passed")
    if failed:
        print("FAILED:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()