"""Blender integration tests for Milestone-3 reference operations.

Run headlessly:
    blender --background --python tests/blender/test_reference_ops.py
or via the wrapper:
    ./tests/run_reference_tests.sh

Covers reference registration/persistence/ownership, calibration
(including perspective refusal and conflicting-view detection), landmark
provenance/verification/constraints, silhouette extraction (alpha vs
explicit background vs ambiguous), projected-silhouette comparison with
measured improvement, wireframe/overlay diagnostic renders with scene
restore, and checkpoint rollback of a constraint-violating correction.
"""

import os
import sys
import tempfile
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402
import bmesh  # noqa: E402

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
    project_dir = tempfile.mkdtemp(prefix="artisan_ref_")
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


def make_png(path, w, h, painter):
    """Write a test PNG; painter(x, y) -> (r,g,b,a) floats 0..1."""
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
        v.co.x *= size[0]
        v.co.y *= size[1]
        v.co.z *= size[2]
        v.co.z += location[2]
        v.co.x += location[0]
        v.co.y += location[1]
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


def test_reference_register_persist_and_ownership():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    # source OUTSIDE the project dir -> must be copied (owned)
    outside = tempfile.mkdtemp(prefix="artisan_refsrc_")
    src = os.path.join(outside, "img.png")
    make_png(src, 32, 32, lambda x, y: (0.5, 0.5, 0.5, 1.0))
    d = ex(ctx, "reference.set", {
        "id": "r_front", "target_name": "Box", "role": "front",
        "projection": "orthographic", "source_path": src})
    ref = d["reference"]
    assert ref["owned_copy"] is True
    assert ref["width_px"] == 32 and ref["height_px"] == 32
    managed = os.path.join(ctx.project_dir, ref["managed_path"])
    assert os.path.exists(managed)
    # persistence across reload
    project2 = ProjectState.load(ctx.project_dir)
    assert any(r["id"] == "r_front" for r in project2.references)
    # removal deletes the managed copy only
    d2 = ex(ctx, "reference.remove", {"id": "r_front"})
    assert d2["managed_file_deleted"] is True
    assert not os.path.exists(managed)
    assert os.path.exists(src)  # user file untouched


def test_reference_missing_file_actionable():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    r = ctx.registry.execute(ctx, "reference.set", {
        "target_name": "Box", "source_path": "/no/such/file.png"})
    assert not r.ok
    assert "not found" in r.error["message"]


def test_reference_invalid_image():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    bad = os.path.join(tempfile.mkdtemp(), "bad.png")
    with open(bad, "wb") as fh:
        fh.write(b"not an image at all")
    r = ctx.registry.execute(ctx, "reference.set", {
        "target_name": "Box", "source_path": bad})
    assert not r.ok


def test_calibration_known_dimension_and_conflict():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    src = os.path.join(tempfile.mkdtemp(), "f.png")
    make_png(src, 200, 300, lambda x, y: (1, 1, 1, 1))
    ex(ctx, "reference.set", {"id": "cf", "target_name": "Box",
                              "role": "front", "projection": "orthographic",
                              "source_path": src})
    d = ex(ctx, "reference.calibrate", {
        "id": "cf", "known_dimension": {"axis": "x", "world_length": 2.0,
                                        "pixel_length": 200},
        "dimensions": {"x": 2.0, "y": 2.0, "z": 3.0}})
    assert d["calibrated"] is True
    assert d["calibration"]["world_per_pixel"] == 0.01
    assert d["consistency"]["consistent"] is True
    # a second view claiming a different x span must conflict
    src2 = os.path.join(tempfile.mkdtemp(), "s.png")
    make_png(src2, 100, 300, lambda x, y: (1, 1, 1, 1))
    ex(ctx, "reference.set", {"id": "cr", "target_name": "Box",
                              "role": "right", "projection": "orthographic",
                              "source_path": src2})
    d = ex(ctx, "reference.calibrate", {
        "id": "cr", "known_dimension": {"axis": "y", "world_length": 5.0,
                                        "pixel_length": 100},
        "dimensions": {"x": 2.0, "y": 2.0, "z": 3.0}})
    assert d["consistency"]["consistent"] is False
    assert d["consistency"]["conflicts"]


def test_perspective_reference_not_calibrated_orthographically():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    src = os.path.join(tempfile.mkdtemp(), "p.png")
    make_png(src, 64, 64, lambda x, y: (1, 1, 1, 1))
    ex(ctx, "reference.set", {"id": "pp", "target_name": "Box",
                              "projection": "perspective",
                              "source_path": src})
    d = ex(ctx, "reference.calibrate", {
        "id": "pp", "known_dimension": {"axis": "x", "world_length": 1.0,
                                        "pixel_length": 64}})
    assert d["calibrated"] is False
    assert d["uncertainty"]["exact_dimensional_correspondence"] is False


def test_landmarks_provenance_and_verification():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("Box", size=(2, 2, 2))
    ex(ctx, "landmark.set", {
        "name": "top", "provenance": "user", "world": [1, 1, 1.0],
        "tolerance": 0.01})
    ex(ctx, "landmark.set", {
        "name": "top_max", "measure": {"rule": "extremum", "axis": "z",
                                       "which": "max", "object": "Box"}})
    ex(ctx, "landmark.set", {
        "name": "guess", "provenance": "inferred", "world": [0.1, 0.1, 0.9]})
    d = ex(ctx, "landmark.check", {"object": "Box"})
    by = {v["name"]: v for v in d["verification"]}
    assert by["top"]["status"] == "verified"
    assert by["top_max"]["provenance"] == "measured"
    assert by["guess"]["status"] == "inferred"
    # a user landmark placed away from geometry is violated
    ex(ctx, "landmark.set", {"name": "off", "world": [5, 5, 5],
                             "tolerance": 0.1})
    d = ex(ctx, "landmark.check", {"object": "Box"})
    by = {v["name"]: v for v in d["verification"]}
    assert by["off"]["status"] == "violated"


def test_landmark_constraints_and_rollback():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("Box", size=(2, 2, 2))
    ex(ctx, "landmark.set", {"name": "l", "world": [-1, -1, 1],
                             "tolerance": 0.05})
    ex(ctx, "landmark.set", {"name": "r", "world": [1, -1, 1],
                             "tolerance": 0.05})
    ctx.project.landmark_constraints = [
        {"kind": "symmetry", "a": "l", "b": "r", "axis": "x",
         "tolerance": 0.05, "severity": "mandatory"}]
    ctx.project.save()
    d = ex(ctx, "landmark.check", {"object": "Box"})
    assert d["passed"] is True
    # checkpoint, apply a constraint-violating correction, detect, restore
    cp = ctx.checkpoints.save("pre_correction")
    cp_id = cp["id"]
    ex(ctx, "mesh.transform_region", {
        "object": "Box",
        "selector": {"kind": "box", "min": [0, -2, -2], "max": [2, 2, 2]},
        "mode": "scale", "scale": 1.5,
        "pivot": [0, 0, 0]})
    d = ex(ctx, "landmark.check", {"object": "Box"})
    assert d["passed"] is False  # symmetry constraint violated
    ctx.checkpoints.restore(cp_id)
    d = ex(ctx, "landmark.check", {"object": "Box"})
    assert d["passed"] is True


def test_silhouette_extract_alpha_vs_background_vs_ambiguous():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    a = os.path.join(tempfile.mkdtemp(), "alpha.png")
    make_png(a, 32, 32,
             lambda x, y: (0.5, 0.5, 0.5, 1.0) if 8 <= x < 24 and 8 <= y < 24
             else (0, 0, 0, 0.0))
    ex(ctx, "reference.set", {"id": "sa", "target_name": "Box",
                              "source_path": a})
    d = ex(ctx, "silhouette.extract", {"reference_id": "sa"})
    assert d["method"] == "alpha"
    assert d["area"] == 16 * 16
    b = os.path.join(tempfile.mkdtemp(), "opaque.png")
    make_png(b, 32, 32,
             lambda x, y: (0.5, 0.5, 0.5, 1.0) if x < 16 else (0.1, 0.9, 0.1, 1.0))
    ex(ctx, "reference.set", {"id": "sb", "target_name": "Box",
                              "source_path": b})
    r = ctx.registry.execute(ctx, "silhouette.extract",
                             {"reference_id": "sb"})
    assert not r.ok  # ambiguous without explicit background
    assert "background_rgb" in r.error["message"]
    d = ex(ctx, "silhouette.extract",
           {"reference_id": "sb", "background_rgb": [0.1, 0.9, 0.1]})
    assert d["method"] == "solid_background"
    assert d["area"] == 16 * 32


def test_silhouette_compare_measured_difference():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("Good", size=(2, 2, 2))
    add_box("Thin", size=(1.0, 2, 2))
    # generate a reference mask by projecting Good with the default front
    # calibration, then register it as an image reference
    proj = ex(ctx, "silhouette.project", {"object": "Good", "role": "front",
                                          "resolution": 64})
    # register the projected mask as a reference (alpha PNG)
    ex(ctx, "reference.set", {"id": "good_front", "target_name": "Good",
                              "role": "front", "projection": "orthographic",
                              "source_path": proj["mask_path"]})
    d = ex(ctx, "silhouette.compare", {"reference_id": "good_front",
                                       "object": "Good", "role": "front"})
    assert d["iou"] > 0.99
    d2 = ex(ctx, "silhouette.compare", {"reference_id": "good_front",
                                        "object": "Thin", "role": "front"})
    assert d2["iou"] < d["iou"]
    assert d2["excess_fraction"] > 0 or d2["missing_fraction"] > 0
    assert os.path.exists(d["diff_path"])


def test_silhouette_compare_non_square_frame():
    # M7 metric-validation regression: a non-square reference must be
    # compared in its true (w, h) pixel frame. Before the fix, the
    # square min(w, h) projection buffer truncated content below the
    # buffer height and the resample stretched the survivors, so a
    # top-half object against a top-half reference scored ~0.5 instead
    # of ~1.0.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("TopHalf", size=(2, 1, 2), location=(1, 0, 3))
    src = os.path.join(tempfile.mkdtemp(), "nonsquare.png")
    make_png(src, 64, 128,
             lambda x, y: (0.9, 0.1, 0.1, 1.0) if y < 64
             else (0.5, 0.5, 0.5, 1.0))
    ex(ctx, "reference.set", {
        "id": "ns", "target_name": "TopHalf", "role": "front",
        "projection": "orthographic", "source_path": src,
        "calibration": {"projection": "orthographic",
                        "u_axis": [1.0, 0.0, 0.0],
                        "d_axis": [0.0, 0.0, -1.0],
                        "origin_world": [0.0, 0.0, 4.0],
                        "origin_px": [0, 0], "world_per_pixel": 1.0 / 32.0},
        "provenance": "inferred", "notes": "non-square frame test"})
    d = ex(ctx, "silhouette.compare", {
        "reference_id": "ns", "object": "TopHalf", "role": "front",
        "normalized": False, "background_rgb": [0.5, 0.5, 0.5]})
    assert d["iou"] > 0.9, d["iou"]


def test_silhouette_compare_diff_filename_capped_for_many_objects():
    # Production regression (M7): comparing an assembly of many components
    # joined every object name into the diff-image filename, overflowing
    # the 255-byte filesystem limit -- the 24-component character failed
    # to write its diff and silhouette.compare raised E_UNEXPECTED. The
    # tag is now capped (120 chars + short hash). These four long names
    # join to >237 chars, so the UNCAPPED name would exceed 255 bytes.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    names = []
    for k in range(4):
        nm = f"component_{k}_" + "y" * 62  # ~74 chars each
        add_box(nm, size=(1, 1, 1), location=(k * 0.6, 0, 1))
        names.append(nm)
    joined = "_".join(names)
    assert len(joined) > 237, len(joined)  # would overflow uncapped
    src = os.path.join(tempfile.mkdtemp(), "manycomp.png")
    make_png(src, 64, 64,
             lambda x, y: (0.9, 0.1, 0.1, 1.0) if y < 32
             else (0.5, 0.5, 0.5, 1.0))
    ex(ctx, "reference.set", {
        "id": "mc", "target_name": names[0], "role": "front",
        "projection": "orthographic", "source_path": src,
        "calibration": {"projection": "orthographic",
                        "u_axis": [1.0, 0.0, 0.0],
                        "d_axis": [0.0, 0.0, -1.0],
                        "origin_world": [0.0, 0.0, 2.0],
                        "origin_px": [0, 0], "world_per_pixel": 1.0 / 32.0},
        "provenance": "inferred", "notes": "many-object filename test"})
    d = ex(ctx, "silhouette.compare", {
        "reference_id": "mc", "objects": names, "role": "front",
        "normalized": False, "background_rgb": [0.5, 0.5, 0.5]})
    base = os.path.basename(d["diff_path"])
    assert len(base.encode("utf-8")) < 255, base
    assert os.path.exists(d["diff_path"])


def test_wireframe_and_overlay_render_restore():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("Box")
    src = os.path.join(tempfile.mkdtemp(), "m.png")
    make_png(src, 64, 64,
             lambda x, y: (0.5, 0.5, 0.5, 1.0) if 8 <= x < 56 and 8 <= y < 56
             else (0, 0, 0, 0.0))
    ex(ctx, "reference.set", {"id": "ov", "target_name": "Box",
                              "source_path": src})
    scene = bpy.context.scene
    old_engine = scene.render.engine
    old_world = scene.world
    d = ex(ctx, "render.views", {
        "object": "Box", "views": ["front"], "resolution": 128,
        "wireframe": True, "orthographic": True,
        "show_symmetry_plane": True, "show_component_boundaries": False,
        "overlay_reference": "ov"})
    assert d["visual_ok"] is True
    entry = d["renders"][0]
    assert os.path.exists(entry["overlay_path"])
    # temporary diagnostic objects removed, scene settings restored
    assert not any(o.name.endswith("_ArtisanWire") for o in bpy.data.objects)
    assert not any(o.name.startswith("ArtisanSymPlane")
                   for o in bpy.data.objects)
    assert scene.render.engine == old_engine
    assert scene.world is old_world
    assert scene.camera is None or scene.camera.name != "ArtisanDiagnosticCam"


def test_plan_with_reference_criteria():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    add_box("Box")
    d = ex(ctx, "plan.set", {
        "title": "box ref plan",
        "components": [{"name": "body", "references": ["good_front"],
                        "required_views": ["front"],
                        "silhouette_tolerance": 0.9}],
        "stages": [{"name": "build", "operations": ["mesh.loft"],
                    "component": "body"}],
        "criteria": [
            {"metric": "silhouette_iou", "target": 0.9, "view": "front",
             "severity": "mandatory"},
            {"metric": "closed_manifold", "target_bool": True},
        ],
    })
    assert d is not None
    chk = ex(ctx, "plan.check", {
        "object": "Box",
        "silhouettes": {"front": 0.95}})
    assert chk["passed"] is True


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            check(name, fn)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} reference tests passed")
    if failed:
        print("FAILED:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()