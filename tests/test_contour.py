"""Tests for the pure contour-driven cross-section engine (M7).

All fixtures here are SYNTHETIC auxiliary shapes drawn in code — they
exist to verify the engine's deterministic behavior, never to imitate or
stand in for the M6 benchmark character sheet.
"""

import math

import pytest

from blender_artisan.engine import contour as ce

W, H = 120, 120
BG = (0.78, 0.78, 0.78)


def _img(rects):
    """RGBA float buffer; `rects` = [(x0, y0, x1, y1, rgb), ...]."""
    px = [0.0] * (W * H * 4)
    for y in range(H):
        for x in range(W):
            i = (y * W + x) * 4
            px[i + 3] = 1.0
            rgb = BG
            for x0, y0, x1, y1, c in rects:
                if x0 <= x < x1 and y0 <= y < y1:
                    rgb = c
            px[i], px[i + 1], px[i + 2] = rgb
    return px


# ---------------------------------------------------------------------------
# masks and extents
# ---------------------------------------------------------------------------

def test_component_mask_intersects_bbox():
    px = _img([(30, 10, 70, 90, (0.8, 0.1, 0.1))])
    m = ce.component_mask(px, W, H, [40, 20, 20, 40], BG, 0.05)
    # intersection: x in [40, 60), y in [20, 60) -> 20 * 40 pixels
    assert sum(m) == 20 * 40
    assert m[10 * W + 30] == 0  # foreground outside the bbox stays out


def test_row_extents_skips_empty_rows():
    px = _img([(30, 10, 70, 30, (0.8, 0.1, 0.1)),
               (30, 40, 70, 60, (0.8, 0.1, 0.1))])
    m = ce.component_mask(px, W, H, [0, 0, W, H], BG, 0.05)
    ext = ce.row_extents(m, W, 0, H - 1)
    assert len(ext) == 40  # two 20-row bands, gap rows omitted
    assert ext[0] == (10, 30, 69, 40)
    assert all(e[0] < 30 or e[0] >= 40 for e in ext)


def test_width_profile_constant_bar():
    px = _img([(30, 10, 70, 90, (0.8, 0.1, 0.1))])
    m = ce.component_mask(px, W, H, [25, 5, 50, 90], BG, 0.05)
    prof = ce.width_profile(m, W, [30, 10, 40, 80])
    rows = prof["rows"]
    assert len(rows) == 80
    halfs = {r[1] for r in rows}
    assert halfs == {19.5}  # columns 30..69 -> (69-30)/2
    centers = {r[2] for r in rows}
    assert centers == {49.5}
    ts = [r[0] for r in rows]
    assert ts[0] == 0.0 and ts[-1] == 1.0
    assert prof["gap_rows"] == 0


def test_width_profile_counts_gap_rows():
    px = _img([(30, 10, 70, 30, (0.8, 0.1, 0.1)),
               (30, 50, 70, 90, (0.8, 0.1, 0.1))])
    m = ce.component_mask(px, W, H, [25, 5, 50, 90], BG, 0.05)
    prof = ce.width_profile(m, W, [30, 10, 40, 80])
    assert prof["gap_rows"] == 20  # rows 30..49 empty inside the bbox
    assert len(prof["rows"]) == 60


def test_depth_profile_filters_normalized_span():
    px = _img([(40, 0, 60, H, (0.1, 0.2, 0.8))])
    m = ce.component_mask(px, W, H, [0, 0, W, H], BG, 0.05)
    # side region = full height; keep only normalized span [0.25, 0.75]
    prof = ce.depth_profile(m, W, [0, 0, W, H], 0.25, 0.75)
    rows = prof["rows"]
    assert rows, "span filter removed everything"
    for t, half, center in rows:
        assert 0.25 - 1e-6 <= t <= 0.75 + 1e-6
    assert prof["bound"] == "upper"
    assert {r[1] for r in rows} == {9.5}  # columns 40..59


# ---------------------------------------------------------------------------
# shape squareness
# ---------------------------------------------------------------------------

def test_fill_ratio_box_and_ellipse():
    px = _img([(20, 20, 100, 100, (0.8, 0.1, 0.1))])
    m = ce.component_mask(px, W, H, [0, 0, W, H], BG, 0.05)
    assert ce.fill_ratio(m, W, [20, 20, 80, 80]) == pytest.approx(1.0)
    # filled circle of radius 30 centered at (60, 60)
    px = _img([])
    circle = [(x, y) for y in range(H) for x in range(W)
              if (x - 60) ** 2 + (y - 60) ** 2 <= 30 ** 2]
    buf = [0.0] * (W * H * 4)
    for i in range(W * H):
        buf[4 * i + 3] = 1.0
        buf[4 * i:4 * i + 3] = BG
    for (x, y) in circle:
        i = 4 * (y * W + x)
        buf[i:i + 3] = [0.8, 0.1, 0.1]
    m = ce.component_mask(buf, W, H, [20, 20, 80, 80], BG, 0.05)
    fill = ce.fill_ratio(m, W, [30, 30, 60, 60])
    assert fill == pytest.approx(math.pi / 4, abs=0.05)


def test_superellipse_exponent_known_values():
    assert ce.superellipse_exponent(0.785) == pytest.approx(2.0, abs=0.15)
    assert ce.superellipse_exponent(1.0) == 8.0
    # monotone in fill
    assert ce.superellipse_exponent(0.9) > ce.superellipse_exponent(0.785)
    # round trip: area of the solved superellipse matches the target fill
    for fill in (0.6, 0.785, 0.9, 0.98):
        p = ce.superellipse_exponent(fill)
        assert ce.superellipse_area(p) == pytest.approx(4.0 * fill, abs=0.02)


# ---------------------------------------------------------------------------
# ring spacing
# ---------------------------------------------------------------------------

def test_feature_rows_finds_extrema_and_endpoints():
    widths = [1, 2, 3, 4, 5, 4, 3, 2, 1]
    rows = [(i / 8.0, float(wd), 0.0) for i, wd in enumerate(widths)]
    assert ce.feature_rows(rows) == [0, 4, 8]


def test_select_ring_rows_uniform_and_feature():
    rows = [(i / 8.0, float(i % 5), 0.0) for i in range(9)]
    uniform = ce.select_ring_rows(rows, 4, "uniform")
    assert uniform == [0, 3, 5, 8]
    # feature spacing anchors on the single interior maximum
    peak = [(i / 8.0, 1.0 if i == 4 else 0.5, 0.0) for i in range(9)]
    assert ce.select_ring_rows(peak, 3, "feature") == [0, 4, 8]
    # fewer rows than requested -> all rows
    assert ce.select_ring_rows(rows[:3], 8, "feature") == [0, 1, 2]


# ---------------------------------------------------------------------------
# rings
# ---------------------------------------------------------------------------

def test_ring_points_closed_and_open():
    closed = ce.ring_points(0.0, 2.0, 1.0, 2.0, 8)
    assert len(closed) == 8
    assert closed[0] == pytest.approx((2.0, 0.0))
    assert closed[2] == pytest.approx((0.0, 1.0))
    open_ring = ce.ring_points(1.0, 2.0, 1.5, 2.0, 5, open_ring=True)
    assert len(open_ring) == 5
    assert open_ring[0] == pytest.approx((3.0, 0.0))   # +rx from center
    assert open_ring[-1] == pytest.approx((-1.0, 0.0))  # -rx from center
    assert open_ring[2] == pytest.approx((1.0, 1.5))   # bulge through +ry


def test_rings_from_profiles_measured_depth():
    front = [(0.0, 10.0, 50.0), (0.5, 20.0, 50.0), (1.0, 10.0, 50.0)]
    side = [(0.0, 5.0, 30.0), (1.0, 5.0, 30.0)]
    calib = {"wpp": 0.01, "center_u_px": 50.0, "z_top": 0.0,
             "component_height_px": 100.0, "side_center_v_px": 30.0}
    out = ce.rings_from_profiles(front, side, ring_count=3,
                                 ring_point_count=8, spacing="uniform",
                                 exponent=2.0, calib=calib)
    rings = out["rings"]
    assert len(rings) == 3
    assert all(len(r) == 8 for r in rings)
    # z: top row at z_top, bottom row one component-height below
    assert rings[0][0][2] == pytest.approx(0.0)
    assert rings[-1][0][2] == pytest.approx(-1.0)
    # x centered on the component center
    xs = [p[0] for p in rings[1]]
    assert sum(xs) / len(xs) == pytest.approx(0.0, abs=1e-9)
    # measured depth: half-depth 5px * 0.01 = 0.05, center at Y=0
    ys = [p[1] for p in rings[0]]
    assert max(ys) == pytest.approx(0.05)
    assert out["depth_source"] == "measured"
    assert out["open_ring"] is False


def test_rings_from_profiles_assumed_depth_without_side():
    front = [(0.0, 10.0, 50.0), (1.0, 10.0, 50.0)]
    calib = {"wpp": 0.01, "center_u_px": 50.0, "z_top": 0.0,
             "component_height_px": 100.0}
    out = ce.rings_from_profiles(front, None, ring_count=2,
                                 ring_point_count=4, spacing="uniform",
                                 calib=calib, depth_ratio=0.6)
    assert out["depth_source"] == "assumed_ratio"
    ys = [p[1] for p in out["rings"][0]]
    assert max(ys) == pytest.approx(10.0 * 0.01 * 0.6)


def test_rings_from_profiles_open_sheet():
    front = [(0.0, 10.0, 50.0), (0.5, 12.0, 50.0), (1.0, 10.0, 50.0)]
    calib = {"wpp": 0.01, "center_u_px": 50.0, "z_top": 0.0,
             "component_height_px": 100.0}
    out = ce.rings_from_profiles(front, None, ring_count=3,
                                 ring_point_count=6, spacing="uniform",
                                 open_ring=True, calib=calib)
    assert out["open_ring"] is True
    assert len(out["rings"]) == 3
    assert all(len(r) == 6 for r in out["rings"])
    # open chain: endpoints at +-half-width, no duplicate wrap point
    r0 = out["rings"][0]
    assert r0[0][0] == pytest.approx(0.1)
    assert r0[-1][0] == pytest.approx(-0.1)
    assert r0[0] != r0[-1]


def test_rings_from_profiles_rejects_empty_rows():
    with pytest.raises(ce.ContourError):
        ce.rings_from_profiles([], None)
