"""Regression tests for the M5 production changes.

Covers:
  * silhouette.compare union projection (`objects` parameter) — the op's
    union mask must equal a manual OR of per-object projections;
  * landmark verification by SURFACE distance (center-of-face landmarks
    must verify; vertex-only distance produced false violations);
  * landmark component filtering (component field, empty-component, and
    "A/B interface" landmarks);
  * landmark.check without an object reports its unverified state.

Run headlessly:
    blender --background --python tests/blender/test_m5_ops.py
or via ./tests/run_m5_ops_tests.sh
"""

import os
import sys
import tempfile
import traceback

REPO_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402
import bmesh  # noqa: E402

from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402
from blender_artisan.engine import silhouette as sil  # noqa: E402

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
    project_dir = tempfile.mkdtemp(prefix="artisan_m5ops_")
    project = ProjectState.load(project_dir)
    return BlenderContext(
        scene=SceneService(),
        render=RenderService(project_dir),
        checkpoints=CheckpointService(project, project_dir),
        project=project,
        registry=register_ops.get_registry(),
        project_dir=project_dir,
        config={})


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


def add_box(name, size=(2, 2, 2), location=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = v.co.x * size[0] + location[0]
        v.co.y = v.co.y * size[1] + location[1]
        v.co.z = v.co.z * size[2] + location[2]
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def ex(ctx, name, params):
    r = ctx.registry.execute(ctx, name, params)
    assert r.ok, f"{name} failed: {r.error}"
    return r.data


# front view axes: u=+X, d=-Z (camera looks along +Y). origin_world is the
# world point mapping to pixel (0,0): base_u=-3.2, base_d=-1, so the boxes
# at x=±2 project to px_u∈[2,22]∪[42,62], px_v∈[43,63] (bottom-up rows).
CALIB = {"projection": "orthographic", "u_axis": [1.0, 0.0, 0.0],
         "d_axis": [0.0, 0.0, -1.0], "origin_world": [-3.2, 0.0, 1.0],
         "origin_px": [0, 0], "world_per_pixel": 0.1}


def test_union_silhouette_compare_matches_manual_union():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("A", size=(2, 2, 2), location=(-2, 0, 0))
    add_box("B", size=(2, 2, 2), location=(2, 0, 0))
    src = os.path.join(tempfile.mkdtemp(), "ref.png")
    # opaque reference with a known solid background: white exactly where
    # the union of both boxes projects (projected bbox per box is
    # [2,21]×[43,62] / [42,61]×[43,62], bottom-up; painter rows are
    # top-down), dark elsewhere
    make_png(src, 64, 64,
             lambda x, y: (1.0, 1.0, 1.0, 1.0)
             if (2 <= x <= 21 or 42 <= x <= 61) and 1 <= y <= 20
             else (0.1, 0.1, 0.1, 1.0))
    ex(ctx, "reference.set", {"id": "uf", "target_name": "AB",
                              "role": "front", "projection": "orthographic",
                              "source_path": src, "calibration": CALIB})
    cmp_params = {"reference_id": "uf", "role": "front",
                  "normalized": False, "background_rgb": [0.1, 0.1, 0.1]}
    single = ex(ctx, "silhouette.compare", dict(cmp_params, object="A"))
    union = ex(ctx, "silhouette.compare", dict(cmp_params,
                                               objects=["A", "B"]))
    assert union["comparison"] == "union_projection"
    assert union["objects"] == ["A", "B"]
    # the union fills the reference; the single box leaves B's region
    # missing, so the union must score strictly higher
    assert union["iou"] > single["iou"], (union["iou"], single["iou"])
    assert union["iou"] > 0.99, union["iou"]
    # the op's union must equal a manual OR of per-object projections
    ref_mask = bytearray(64 * 64)
    img = bpy.data.images.load(src)
    px = list(img.pixels)
    bpy.data.images.remove(img)
    for i in range(64 * 64):
        # solid-background foreground: pixel differs from (0.1, 0.1, 0.1)
        if abs(px[4 * i] - 0.1) > 0.08 or abs(px[4 * i + 1] - 0.1) > 0.08:
            ref_mask[i] = 1
    manual = bytearray(64 * 64)
    for name in ("A", "B"):
        obj = bpy.data.objects[name]
        pos = [c for v in obj.data.vertices for c in v.co]
        faces = [list(p.vertices) for p in obj.data.polygons]
        m = sil.project_mesh_silhouette(pos, faces,
                                        projection="orthographic",
                                        resolution=64, calib=CALIB,
                                        margin=0.08)
        for i, v in enumerate(m):
            if v:
                manual[i] = 1
    expected = sil.compare_silhouettes(ref_mask, manual, 64, 64,
                                       normalized=False)
    assert abs(union["iou"] - expected["iou"]) < 1e-9, (
        union["iou"], expected["iou"])


def test_landmark_center_of_face_verified_by_surface_distance():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("Box", size=(2, 2, 2))
    # centre of the top face: NO vertex exists there (nearest corner is
    # sqrt(2) away), so vertex-distance verification would falsely report
    # a violation; surface distance must verify it.
    ex(ctx, "landmark.set", {"name": "top_center", "provenance": "user",
                             "world": [0.0, 0.0, 1.0], "tolerance": 0.01})
    d = ex(ctx, "landmark.check", {"object": "Box"})
    by = {v["name"]: v for v in d["verification"]}
    assert by["top_center"]["status"] == "verified", by["top_center"]
    assert by["top_center"]["distance"] < 0.01


def test_landmark_component_filter():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("A", size=(2, 2, 2), location=(-3, 0, 0))
    add_box("B", size=(2, 2, 2), location=(3, 0, 0))
    # all three landmarks sit on A's top face (z=1)
    ex(ctx, "landmark.set", {"name": "on_a", "provenance": "user",
                             "world": [-3.0, 0.0, 1.0], "tolerance": 0.01,
                             "component": "A"})
    ex(ctx, "landmark.set", {"name": "any_obj", "provenance": "user",
                             "world": [-3.0, 0.0, 1.0], "tolerance": 0.01,
                             "component": ""})
    ex(ctx, "landmark.set", {"name": "interface", "provenance": "user",
                             "world": [-2.5, 0.0, 1.0], "tolerance": 0.01,
                             "component": "A/B interface"})
    da = ex(ctx, "landmark.check", {"object": "A"})
    by_a = {v["name"]: v for v in da["verification"]}
    assert by_a["on_a"]["status"] == "verified"
    assert by_a["any_obj"]["status"] == "verified"
    assert by_a["interface"]["status"] == "verified"
    db = ex(ctx, "landmark.check", {"object": "B"})
    by_b = {v["name"]: v for v in db["verification"]}
    # component-qualified landmarks are skipped against other objects...
    assert by_b["on_a"]["status"] == "not_applicable"
    # ..."A/B interface" applies to A (first named component), not to B
    assert by_b["interface"]["status"] == "not_applicable"
    # an empty component applies to ANY object: it is verified against B
    # too (and violated there, because the landmark sits on A — proving it
    # was checked rather than skipped)
    assert by_b["any_obj"]["status"] == "violated"


def test_landmark_check_without_object_reports_unverified():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("Box", size=(2, 2, 2))
    ex(ctx, "landmark.set", {"name": "top", "provenance": "user",
                             "world": [0.0, 0.0, 1.0], "tolerance": 0.01})
    d = ex(ctx, "landmark.check", {})
    assert "verification_note" in d
    by = {v["name"]: v for v in d["verification"]}
    assert by["top"]["status"] == "unverified"


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            check(name, fn)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} M5 op tests passed")
    if failed:
        print("FAILED:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()