"""Headless regression tests for the M7 contour-driven construction op.

Covers mesh.loft_contour on a SYNTHETIC auxiliary sheet (drawn in code —
never a stand-in for the M6 benchmark):
  * closed component with front+side evidence (measured depth, caps,
    closed-manifold topology, diagnostics on disk)
  * open garment sheet (open polylines, manifold with boundary)
  * depth fallback to depth_ratio without side evidence (flagged)
  * feature vs uniform ring spacing
  * bad-parameter rejection
  * mesh.loft open/closed regression (additive `closed` param)

Run headlessly:
    blender --background --python tests/blender/test_contour_ops.py
or via ./tests/run_m7_ops_tests.sh
"""

import os
import sys
import tempfile
import traceback

REPO_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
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
    project_dir = tempfile.mkdtemp(prefix="artisan_m7ops_")
    project = ProjectState.load(project_dir)
    return BlenderContext(
        scene=SceneService(),
        render=RenderService(project_dir),
        checkpoints=CheckpointService(project, project_dir),
        project=project,
        registry=register_ops.get_registry(),
        project_dir=project_dir,
        config={})


W, H = 800, 600
BG = (0.78, 0.78, 0.78)
FRONT = [60, 40, 140, 380]   # x, y, w, h
SIDE = [260, 40, 60, 380]
HAT_BBOX = [85, 40, 90, 120]  # trapezoid band inside the front region


def _half_width(y):
    """Trapezoid hat band (wide top -> narrow bottom), then torso."""
    if 40 <= y < 160:
        t = (y - 40) / 119.0
        return 45 - 20 * t
    if 160 <= y < 260:
        return 25
    return 35


def _side_half_width(y):
    if 40 <= y < 160:
        return 20
    if 160 <= y < 260:
        return 12
    return 16


def sheet_painter(x, y):
    # front blob
    if FRONT[0] <= x < FRONT[0] + FRONT[2] and FRONT[1] <= y < FRONT[1] + FRONT[3]:
        if abs(x - 130) <= _half_width(y):
            return (0.75, 0.10, 0.10, 1.0)
    # side blob
    if SIDE[0] <= x < SIDE[0] + SIDE[2] and SIDE[1] <= y < SIDE[1] + SIDE[3]:
        if abs(x - 290) <= _side_half_width(y):
            return (0.10, 0.20, 0.70, 1.0)
    return (*BG, 1.0)


def make_png(path, w, h, painter):
    img = bpy.data.images.new("tmp", w, h, alpha=True)
    buf = [0.0] * (w * h * 4)
    for y in range(h):
        for x in range(w):
            r, g, b, a = painter(x, y)
            i = 4 * ((h - 1 - y) * w + x)
            buf[i:i + 4] = [r, g, b, a]
    img.pixels = buf
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def ex(ctx, name, params):
    r = ctx.registry.execute(ctx, name, params)
    assert r.ok, f"{name} failed: {r.error}"
    return r.data


def _sheet():
    src = os.path.join(tempfile.mkdtemp(), "synth_contour_sheet.png")
    make_png(src, W, H, sheet_painter)
    return src


def base_params():
    return {
        "image_path": _sheet(),
        "front_region": FRONT,
        "side_region": SIDE,
        "component_bbox": HAT_BBOX,
        "world_units_per_pixel": 0.01,
        "ring_count": 6,
        "ring_points": 10,
        "name": "ContourHat",
    }


def test_loft_contour_closed_with_side_evidence():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    res = ex(ctx, "mesh.loft_contour",
             dict(base_params(), cap_start=True, cap_end=True))
    assert res["depth_source"] == "measured"
    assert res["topology"]["closed_manifold"] is True
    assert res["topology"]["non_manifold_edges"] == 0
    assert res["structure_verified"] is True
    # 6 rings x 10 points, caps add faces not vertices
    assert res["vertices"] == 60
    assert res["topology"]["faces"] == 5 * 10 + 2
    # trapezoid fill ~0.78 -> exponent near the ellipse value
    assert 1.5 < res["exponent"] < 2.5, res["exponent"]
    # diagnostics on disk
    assert os.path.isfile(res["diagnostics"]["mask"])
    assert os.path.isfile(res["diagnostics"]["rings"])
    # object lives in the scene
    assert bpy.data.objects.get("ContourHat") is not None


def test_loft_contour_open_sheet():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    res = ex(ctx, "mesh.loft_contour",
             dict(base_params(), name="ContourCape", open_sheet=True,
                  ring_count=4, ring_points=8))
    topo = res["topology"]
    assert topo["closed_manifold"] is False
    assert topo["boundary_edges"] > 0
    assert topo["non_manifold_edges"] == 0
    assert topo["degenerate_faces"] == 0
    # open tube: (rings-1) * (points-1) quads, no caps
    assert topo["faces"] == 3 * 7


def test_loft_contour_depth_fallback_without_side():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    params = dict(base_params(), name="ContourNoSide", ring_points=12)
    params.pop("side_region")
    res = ex(ctx, "mesh.loft_contour", params)
    assert res["depth_source"] == "assumed_ratio"
    obj = bpy.data.objects.get("ContourNoSide")
    # Y extent = 0.7 * X extent at the widest ring (fallback ratio);
    # ring_points=12 hits the exact +-rx / +-ry extremes
    ratio = obj.dimensions.y / obj.dimensions.x
    assert abs(ratio - 0.7) < 0.02, ratio


def test_loft_contour_feature_vs_uniform_spacing():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    feat = ex(ctx, "mesh.loft_contour",
              dict(base_params(), name="SpacingFeature", spacing="feature",
                   cap_start=True, cap_end=True))
    unif = ex(ctx, "mesh.loft_contour",
              dict(base_params(), name="SpacingUniform", spacing="uniform",
                   cap_start=True, cap_end=True))
    assert feat["topology"]["closed_manifold"] is True
    assert unif["topology"]["closed_manifold"] is True
    # the trapezoid has an extremum at its bottom; feature spacing must
    # place a ring there, uniform spacing need not
    assert 0.9 in feat["ring_rows"] or any(
        r >= 0.85 for r in feat["ring_rows"]), feat["ring_rows"]
    assert feat["ring_rows"] != unif["ring_rows"] or \
        feat["spacing"] == unif["spacing"]


def test_loft_contour_rejects_bad_params():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    # missing component_bbox
    p = base_params()
    p.pop("component_bbox")
    assert not ctx.registry.execute(ctx, "mesh.loft_contour", p).ok
    # open sheet with caps is contradictory
    assert not ctx.registry.execute(
        ctx, "mesh.loft_contour",
        dict(base_params(), open_sheet=True, cap_start=True)).ok
    # non-positive scale
    assert not ctx.registry.execute(
        ctx, "mesh.loft_contour",
        dict(base_params(), world_units_per_pixel=0.0)).ok
    # component box on empty background
    assert not ctx.registry.execute(
        ctx, "mesh.loft_contour",
        dict(base_params(), component_bbox=[400, 400, 40, 40])).ok
    # unknown region label
    assert not ctx.registry.execute(
        ctx, "mesh.loft_contour",
        dict(base_params(), front_region=None, front_region_label=9999)).ok


def test_mesh_loft_open_and_closed_regression():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    open_a = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0]]
    open_b = [[0, 0.2, 1], [1, 0.2, 1], [2, 0.2, 1], [2, 1.2, 1]]
    res = ex(ctx, "mesh.loft", {"profiles": [open_a, open_b],
                                "name": "OpenSheet", "closed": False})
    assert res["topology"]["boundary_edges"] > 0
    assert res["topology"]["non_manifold_edges"] == 0
    # closed default unchanged
    res2 = ex(ctx, "mesh.loft", {
        "profiles": [[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                     [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]],
        "name": "ClosedBox", "cap_start": True, "cap_end": True})
    assert res2["topology"]["closed_manifold"] is True
    # open chain with identical ends is rejected
    r = ctx.registry.execute(ctx, "mesh.loft", {
        "profiles": [open_a, [[0, 0, 1], [1, 0, 1], [2, 0, 1], [0, 0, 1]]],
        "name": "BadOpen", "closed": False})
    assert not r.ok


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    register_ops.register_all()
    tests = [
        ("loft_contour_closed_with_side_evidence",
         test_loft_contour_closed_with_side_evidence),
        ("loft_contour_open_sheet", test_loft_contour_open_sheet),
        ("loft_contour_depth_fallback_without_side",
         test_loft_contour_depth_fallback_without_side),
        ("loft_contour_feature_vs_uniform_spacing",
         test_loft_contour_feature_vs_uniform_spacing),
        ("loft_contour_rejects_bad_params",
         test_loft_contour_rejects_bad_params),
        ("mesh_loft_open_and_closed_regression",
         test_mesh_loft_open_and_closed_regression),
    ]
    for name, fn in tests:
        check(name, fn)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} "
          f"contour op tests passed")
    if failed:
        for n, ok, tb in RESULTS:
            if not ok:
                print(f"--- {n} ---\n{tb}")
        sys.exit(1)


if __name__ == "__main__":
    main()
