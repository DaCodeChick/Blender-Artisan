"""Headless regression tests for the M6 sheet-analysis ops.

Covers:
  * sheet.analyze on a synthetic auxiliary sheet (regions, crops,
    analysis file, provenance fields);
  * sheet.analyze via reference_id (managed reference copy);
  * sheet.crop full-resolution extraction;
  * sheet.report_observation / sheet.observations round-trip with
    provenance (vision_model → vision_model_proposal + evidence_class
    assumed) and validation (confidence without basis is rejected).

Run headlessly:
    blender --background --python tests/blender/test_sheet_ops.py
or via ./tests/run_m6_ops_tests.sh
"""

import json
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
    project_dir = tempfile.mkdtemp(prefix="artisan_m6ops_")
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


W, H = 800, 600
BG = (0.78, 0.78, 0.78)

# region rectangles: (x0, y0, x1, y1, rgb)
REGIONS = [
    (60, 40, 200, 420, (0.75, 0.10, 0.10)),   # front-ish, wide
    (260, 40, 320, 420, (0.10, 0.20, 0.70)),  # side, narrow
    (380, 40, 520, 420, (0.60, 0.50, 0.10)),  # mid aspect
    (580, 40, 720, 420, (0.40, 0.10, 0.40)),  # mid aspect
    (100, 460, 180, 560, (0.90, 0.60, 0.50)),  # portrait
    (300, 460, 380, 560, (0.20, 0.60, 0.30)),  # portrait
]


def sheet_painter(x, y):
    for x0, y0, x1, y1, rgb in REGIONS:
        if x0 <= x < x1 and y0 <= y < y1:
            # white wireframe grid on the first region
            if (x0, y0) == (60, 40):
                if (x - 70) % 20 == 0 and x < 195 and 45 <= y < 415:
                    return (1.0, 1.0, 1.0, 1.0)
                if (y - 60) % 40 == 0 and x < 198 and y < 415:
                    return (1.0, 1.0, 1.0, 1.0)
            # white verticals on the side region
            if (x0, y0) == (260, 40):
                if (x - 265) % 18 == 0 and x < 318 and 45 <= y < 415:
                    return (1.0, 1.0, 1.0, 1.0)
            return (*rgb, 1.0)
    return (*BG, 1.0)


def ex(ctx, name, params):
    r = ctx.registry.execute(ctx, name, params)
    assert r.ok, f"{name} failed: {r.error}"
    return r.data


def test_analyze_synthetic_sheet():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    src = os.path.join(tempfile.mkdtemp(), "synth_sheet.png")
    make_png(src, W, H, sheet_painter)
    res = ex(ctx, "sheet.analyze", {"image_path": src})
    assert res["region_count"] == 6, res["region_count"]
    assert res["size"] == [W, H]
    assert res["provenance"] == "deterministic_cv"
    assert "honesty_note" in res
    assert os.path.isfile(res["analysis_path"])
    with open(res["analysis_path"], "r", encoding="utf-8") as fh:
        full = json.load(fh)
    assert len(full["regions"]) == 6
    # crops written for every region
    assert len(res["crops"]) == 6
    for c in res["crops"]:
        assert os.path.isfile(c["path"]), c["path"]
    # the narrow region is classified side; portraits identified
    primaries = [r["classification"]["primary"] for r in res["regions"]]
    assert "side" in primaries
    assert primaries.count("expression_portrait") == 2
    # wireframe segments found on the grid-lined region
    seg_counts = [r["wireframe_segment_count"] for r in res["regions"]]
    assert max(seg_counts) >= 10, seg_counts


def test_analyze_via_reference_id():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    src = os.path.join(tempfile.mkdtemp(), "synth_sheet2.png")
    make_png(src, W, H, sheet_painter)
    ex(ctx, "reference.set", {"id": "sheet1", "target_name": "character",
                              "role": "custom", "custom_role": "model_sheet",
                              "source_path": src,
                              "projection": "unknown"})
    res = ex(ctx, "sheet.analyze", {"reference_id": "sheet1"})
    assert res["region_count"] == 6
    assert res["reference_id"] == "sheet1"
    assert res["sheet_sha256"]


def test_crop_extraction():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    src = os.path.join(tempfile.mkdtemp(), "synth_sheet3.png")
    make_png(src, W, H, sheet_painter)
    res = ex(ctx, "sheet.crop", {"image_path": src,
                                 "bbox": [60, 40, 140, 341],
                                 "out_name": "front_view.png"})
    assert os.path.isfile(res["path"])
    img = bpy.data.images.load(res["path"])
    assert list(img.size) == [140, 341]
    # orientation: the crop's TOP row must be the source's top row
    # (red fill), not its bottom row. img.pixels row 0 = bottom.
    w, h = int(img.size[0]), int(img.size[1])
    px = list(img.pixels)
    top = px[(h - 1) * w * 4:(h - 1) * w * 4 + 4]
    bottom = px[0:4]
    assert top[0] > 0.6 and top[1] < 0.3, (top, bottom)
    assert not (bottom[0] > 0.6 and bottom[1] < 0.3), (top, bottom)
    bpy.data.images.remove(img)


def test_observation_roundtrip_and_provenance():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    r1 = ctx.registry.execute(ctx, "sheet.report_observation", {
        "region_label": 0, "kind": "view_role",
        "content": {"role": "front", "alternatives": ["three_quarter"]},
        "evidence": {"bbox": [60, 40, 140, 380]},
        "source": "vision_model", "confidence": 0.7,
        "confidence_basis": "model described the region in its reply"})
    assert r1.ok, r1.error
    obs = r1.data["observation"]
    assert obs["provenance"] == "vision_model_proposal"
    assert obs["evidence_class"] == "assumed"
    r2 = ctx.registry.execute(ctx, "sheet.report_observation", {
        "region_label": 1, "kind": "component_candidate",
        "content": {"component": "cape", "bbox": [260, 40, 60, 380]},
        "source": "external_agent"})
    assert r2.ok, r2.error
    # confidence without basis is rejected
    r3 = ctx.registry.execute(ctx, "sheet.report_observation", {
        "region_label": 0, "kind": "note", "content": {"text": "hi"},
        "confidence": 0.5})
    assert not r3.ok
    # read back with filters
    all_obs = ex(ctx, "sheet.observations", {})
    assert all_obs["count"] == 2
    vm = ex(ctx, "sheet.observations", {"kind": "view_role"})
    assert vm["count"] == 1
    assert vm["observations"][0]["provenance"] == "vision_model_proposal"
    by_region = ex(ctx, "sheet.observations", {"region_label": 1})
    assert by_region["count"] == 1


def test_analyze_rejects_bad_params():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    r = ctx.registry.execute(ctx, "sheet.analyze",
                             {"image_path": "/nonexistent/sheet.png"})
    assert not r.ok
    r = ctx.registry.execute(ctx, "sheet.analyze", {"image_path": "/x",
                                                    "max_dim": 10})
    assert not r.ok


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    register_ops.register_all()
    tests = [
        ("analyze_synthetic_sheet", test_analyze_synthetic_sheet),
        ("analyze_via_reference_id", test_analyze_via_reference_id),
        ("crop_extraction", test_crop_extraction),
        ("observation_roundtrip_and_provenance",
         test_observation_roundtrip_and_provenance),
        ("analyze_rejects_bad_params", test_analyze_rejects_bad_params),
    ]
    for name, fn in tests:
        check(name, fn)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} "
          f"sheet op tests passed")
    if failed:
        for n, ok, tb in RESULTS:
            if not ok:
                print(f"--- {n} ---\n{tb}")
        sys.exit(1)


if __name__ == "__main__":
    main()