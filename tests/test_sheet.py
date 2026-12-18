"""Pure tests for the M6 deterministic sheet-analysis engine.

These use SYNTHETIC auxiliary fixtures (programmatically drawn sheets with
known geometry) to validate the CV pipeline — projection, segmentation,
line extraction, topology-adjacent measurements. They are NOT the primary
M6 benchmark: the character-sheet reconstruction benchmark has no ground
truth and is evaluated separately (tests/m6_* runners).
"""

import pytest

from blender_artisan.engine import sheet as sh

W, H = 800, 600
BG = (0.78, 0.78, 0.78)


def _blank():
    px = [0.0] * (W * H * 4)
    for i in range(W * H):
        px[4 * i:4 * i + 4] = [*BG, 1.0]
    return px


def _fill(px, x0, y0, x1, y1, rgb):
    for y in range(y0, y1):
        for x in range(x0, x1):
            i = (y * W + x) * 4
            px[i:i + 4] = [*rgb, 1.0]


def _vline(px, x, y0, y1, rgb=(1, 1, 1)):
    for y in range(y0, y1):
        i = (y * W + x) * 4
        px[i:i + 4] = [*rgb, 1.0]


def _hline(px, y, x0, x1, rgb=(1, 1, 1)):
    for x in range(x0, x1):
        i = (y * W + x) * 4
        px[i:i + 4] = [*rgb, 1.0]


def synth_sheet():
    px = _blank()
    # four full-body views in the top band
    _fill(px, 60, 40, 200, 420, (0.75, 0.1, 0.1))      # front-ish, wide
    _fill(px, 260, 40, 320, 420, (0.1, 0.2, 0.7))      # side, narrow
    _fill(px, 380, 40, 520, 420, (0.6, 0.5, 0.1))      # mid aspect
    _fill(px, 580, 40, 720, 420, (0.4, 0.1, 0.4))      # mid aspect
    # wireframe grid lines on the first two regions
    for x in range(70, 200, 20):
        _vline(px, x, 45, 415)
    for y in range(60, 420, 40):
        _hline(px, y, 62, 198)
    for y in range(60, 420, 40):
        _vline(px, 290, y, y + 1)  # noop guard
    for x in range(265, 320, 18):
        _vline(px, x, 45, 415)
    # two expression portraits in the lower band
    _fill(px, 100, 460, 180, 560, (0.9, 0.6, 0.5))
    _fill(px, 300, 460, 380, 560, (0.2, 0.6, 0.3))
    return px


def test_background_detection():
    px = synth_sheet()
    bg = sh.detect_background(px, W, H)
    assert abs(bg["rgb"][0] - BG[0]) < 0.06
    assert bg["coverage"] > 0.4


def test_components_and_layout():
    px = synth_sheet()
    bg = sh.detect_background(px, W, H)
    mask = sh.foreground_mask(px, W, H, bg["rgb"], bg["tolerance"])
    comps = sh.connected_components(mask, W, H, min_area=400)
    assert len(comps) == 6  # 4 bodies + 2 portraits
    views = sh.classify_views(comps, W, H)
    by_primary = {}
    for c, v in zip(comps, views):
        by_primary.setdefault(v["primary"], []).append(c)
    assert "side" in by_primary  # the narrow region
    assert "expression_portrait" in by_primary
    assert len(by_primary["expression_portrait"]) == 2
    # the narrow region is the side one
    side = by_primary["side"][0]
    assert side["bbox"][2] < side["bbox"][3] * 0.35


def test_classification_uncertainty_flagged():
    px = synth_sheet()
    bg = sh.detect_background(px, W, H)
    mask = sh.foreground_mask(px, W, H, bg["rgb"], bg["tolerance"])
    comps = sh.connected_components(mask, W, H, min_area=400)
    views = sh.classify_views(comps, W, H)
    mid = [v for v in views
           if v["primary"] in ("front", "three_quarter", "rear")
           and not v["uncertain"] is None]
    # wide mid-aspect bodies carry close top-2 scores -> uncertain
    wide = [v for c, v in zip(comps, views)
            if c["bbox"][2] / c["bbox"][3] > 0.34 and c["bbox"][1] < 372]
    assert any(v["uncertain"] for v in wide)


def test_wireframe_segments_detected():
    px = synth_sheet()
    segs = sh.wireframe_candidates(px, W, H, [60, 40, 140, 380],
                                   bg=BG, bg_tol=0.08)
    assert len(segs) >= 10  # grid lines on the red region
    angles = [s["angle_deg"] for s in segs]
    assert any(abs(a) < 5 or abs(abs(a) - 90) < 5 for a in angles)
    assert all(s["length"] >= 6 for s in segs)


def test_wireframe_excludes_background():
    px = synth_sheet()
    # a bbox that is mostly background must yield no segments
    segs = sh.wireframe_candidates(px, W, H, [0, 0, 50, 30],
                                   bg=BG, bg_tol=0.08)
    assert segs == []


def test_color_regions():
    px = synth_sheet()
    bg = sh.detect_background(px, W, H)
    mask = sh.foreground_mask(px, W, H, bg["rgb"], bg["tolerance"])
    regs = sh.color_regions(px, W, H, [60, 40, 140, 380], mask,
                            min_area=200)
    assert regs
    assert regs[0]["area"] > 400  # wireframe lines fragment the fill into
    # large strips; hierarchical inference merges them later
    # mean color of the largest region is red-ish
    r, g, b = regs[0]["mean_rgb"]
    assert r > g and r > b


def test_contours_of_known_rectangle():
    px = synth_sheet()
    bg = sh.detect_background(px, W, H)
    mask = sh.foreground_mask(px, W, H, bg["rgb"], bg["tolerance"])
    loops = sh.extract_contours(mask, W, H, [60, 40, 140, 380])
    assert loops
    xs = [p[0] for p in loops[0]]
    ys = [p[1] for p in loops[0]]
    assert min(xs) >= 58 and max(xs) <= 202
    assert min(ys) >= 38 and max(ys) <= 422


def test_downscale_bounds_and_scales():
    px = synth_sheet()
    small, sw, shh, scale = sh.downscale(px, W, H, max_dim=400)
    assert scale == pytest.approx(0.5, abs=0.01)
    assert sw == 400 and shh == 300
    assert len(small) == sw * shh * 4


def test_analyze_sheet_end_to_end():
    px = synth_sheet()
    res = sh.analyze_sheet(px, W, H, max_dim=400)
    assert res["size"] == [W, H]
    assert res["analysis_size"][0] == 400
    assert len(res["regions"]) == 6
    assert res["provenance"] == "deterministic_cv"
    reg = res["regions"][0]
    assert "contours" in reg and "wireframe_segments" in reg
    assert "color_regions" in reg and "landmark_candidates" in reg
    # coordinates are in original-image space (scaled back up)
    assert reg["bbox"][2] > 100


def test_split_valleys_separates_bridge():
    # two solid blocks joined by a thin bridge at mid-height
    mask = bytearray(W * H)
    for y in range(100, 200):
        for x in range(50, 150):
            mask[y * W + x] = 1
        for x in range(250, 350):
            mask[y * W + x] = 1
        for x in range(150, 250):
            if 140 <= y <= 160:
                mask[y * W + x] = 1
    boxes = sh.split_valleys(mask, W, H, [50, 100, 300, 100])
    assert len(boxes) == 2
    # the bridge is cut at its midpoint; each side keeps half of it
    assert boxes == [[50, 100, 150, 100], [200, 100, 150, 100]]


def test_split_valleys_keeps_fused_solid():
    # a single solid block has no interior valley -> not split
    mask = bytearray(W * H)
    for y in range(100, 200):
        for x in range(50, 350):
            mask[y * W + x] = 1
    boxes = sh.split_valleys(mask, W, H, [50, 100, 300, 100])
    assert boxes == [[50, 100, 300, 100]]


def test_vertical_color_bands():
    # red block on top of a blue block -> two bands
    px = _blank()
    _fill(px, 100, 50, 200, 150, (0.8, 0.1, 0.1))
    _fill(px, 100, 150, 200, 300, (0.1, 0.2, 0.8))
    bg = sh.detect_background(px, W, H)
    mask = sh.foreground_mask(px, W, H, bg["rgb"], bg["tolerance"])
    bands = sh.vertical_color_bands(px, W, H, [100, 50, 100, 250], mask,
                                    bg["rgb"], bg["tolerance"])
    assert len(bands) == 2, bands
    top, bot = sorted(bands, key=lambda b: b["rows"][0])
    assert top["mean_rgb"][0] > top["mean_rgb"][2]
    assert bot["mean_rgb"][2] > bot["mean_rgb"][0]
    assert top["bbox"][3] >= 50 and bot["bbox"][3] >= 100


def test_landmark_candidates_from_grid():
    px = synth_sheet()
    segs = sh.wireframe_candidates(px, W, H, [60, 40, 140, 380],
                                   bg=BG, bg_tol=0.08)
    pts = sh.landmark_candidates(segs, [])
    assert len(pts) >= 4  # grid crossings
    kinds = {p["kind"] for p in pts}
    assert "line_intersection" in kinds