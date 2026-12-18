"""Tests for pure silhouette extraction/comparison (engine.silhouette)."""

import pytest

from blender_artisan.engine import silhouette


def _rgba(w, h, cells):
    buf = [0.0] * (w * h * 4)
    for (x, y) in cells:
        i = 4 * (y * w + x)
        buf[i:i + 4] = [0.5, 0.5, 0.5, 1.0]
    return buf


def _square(w, h, x0, y0, x1, y1):
    return [(x, y) for y in range(y0, y1) for x in range(x0, x1)]


def test_mask_from_alpha_threshold():
    px = _rgba(4, 4, [(0, 0)])
    px[3] = 0.6  # alpha above threshold
    m = silhouette.mask_from_alpha(px, 4, 4, alpha_threshold=0.5)
    assert m[0] == 1
    px[3] = 0.2
    m = silhouette.mask_from_alpha(px, 4, 4, alpha_threshold=0.5)
    assert m[0] == 0


def test_solid_background_requires_explicit_color():
    px = _rgba(4, 4, [(0, 0)])
    with pytest.raises(silhouette.SilhouetteError):
        silhouette.mask_from_solid_background(px, 4, 4, None)
    m = silhouette.mask_from_solid_background(px, 4, 4, (0, 0, 0),
                                              tolerance=0.1)
    assert m[0] == 1 and sum(m) == 1


def test_dark_background_not_inferred():
    # opaque dark image: alpha extraction says "all foreground",
    # solid-background extraction refuses without explicit background
    px = [0.05, 0.05, 0.05, 1.0] * 16
    m_alpha = silhouette.mask_from_alpha(px, 4, 4)
    assert sum(m_alpha) == 16
    with pytest.raises(silhouette.SilhouetteError):
        silhouette.mask_from_solid_background(px, 4, 4, None)


def test_iou_identical_and_disjoint():
    a = bytearray(16)
    a[0] = a[1] = a[4] = 1
    assert silhouette.iou(a, bytearray(a)) == 1.0
    b = bytearray(16)
    b[15] = 1
    assert silhouette.iou(a, b) == 0.0


def test_boundary_distance_on_translation():
    w = h = 16
    a = bytearray(w * h)
    for y in range(2, 6):
        for x in range(2, 6):
            a[y * w + x] = 1
    b = bytearray(w * h)
    for y in range(4, 8):
        for x in range(2, 6):
            b[y * w + x] = 1
    stats = silhouette.boundary_distance_stats(a, b, w, h)
    assert 0 < stats["mean_a_to_b"] < 4
    assert stats["max"] > 0


def test_normalize_removes_translation_and_scale():
    w = h = 32
    ref = bytearray(w * h)
    for y in range(4, 12):
        for x in range(4, 12):
            ref[y * w + x] = 1
    model = bytearray(w * h)
    for y in range(10, 26):  # same shape, 2x scale, shifted
        for x in range(8, 24):
            model[y * w + x] = 1
    norm = silhouette.normalize_mask(model, w, h, ref, w, h)
    res = silhouette.compare_silhouettes(ref, norm, w, h)
    assert res["iou"] > 0.9


def test_compare_reports_missing_and_excess():
    w = h = 16
    ref = bytearray(w * h)
    for y in range(0, 8):
        for x in range(0, 8):
            ref[y * w + x] = 1
    model = bytearray(w * h)
    for y in range(0, 8):
        for x in range(4, 12):
            model[y * w + x] = 1
    res = silhouette.compare_silhouettes(ref, model, w, h)
    # ref-only columns 0..3 (32 px) missing; model-only 8..11 (32 px) excess
    assert res["missing_fraction"] == pytest.approx(32 / 64)
    assert res["excess_fraction"] == pytest.approx(32 / 64)
    assert res["iou"] == pytest.approx(32 / 96)
    diff = res["diff_rgba"]
    seen_red = seen_blue = False
    for i in range(0, len(diff), 4):
        if diff[i] > 0.8 and diff[i + 2] < 0.3:
            seen_red = True
        if diff[i + 2] > 0.8 and diff[i] < 0.3:
            seen_blue = True
    assert seen_red and seen_blue


def test_region_breakdown_shape():
    w = h = 16
    a = bytearray(w * h)
    b = bytearray(w * h)
    a[0] = 1
    b[1] = 1
    cells = silhouette.region_breakdown(a, b, w, h, grid=4)
    assert len(cells) == 16


def test_project_ortho_unit_square():
    faces = [[0, 1, 2, 3]]
    positions = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    m = silhouette.project_mesh_silhouette(positions, faces,
                                           projection="orthographic",
                                           resolution=64, margin=0.1)
    assert sum(m) > 0
    # filled area ~ (0.8*64)^2 = 2621 +- rasterization
    assert 2000 < sum(m) < 3200


def test_project_perspective_skips_behind_camera():
    faces = [[0, 1, 2]]
    positions = [0, 0, 5, 1, 0, 5, 0, 1, 5]  # in front (camera at origin +Z)
    cam = {"position": [0, 0, 0], "forward": [0, 0, 1],
           "up": [0, 1, 0], "fov_deg": 60}
    m = silhouette.project_mesh_silhouette(positions, faces,
                                           projection="perspective",
                                           resolution=32, camera=cam)
    assert sum(m) > 0
    behind = [[0, 0, 0, 0, -5, 0, 1, 0, -5]]
    with pytest.raises(silhouette.SilhouetteError):
        silhouette.project_mesh_silhouette(behind[0], faces,
                                           projection="perspective",
                                           resolution=32, camera=cam)


def test_project_refuses_perspective_calibration_orthographically():
    faces = [[0, 1, 2]]
    positions = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    with pytest.raises(silhouette.SilhouetteError):
        silhouette.project_mesh_silhouette(
            positions, faces, projection="orthographic", resolution=16,
            calib={"projection": "perspective"})


def test_mask_to_rgba_round_trip_size():
    m = bytearray([1, 0, 1, 0])
    buf = silhouette.mask_to_rgba(m, 2, 2)
    assert len(buf) == 16
    with pytest.raises(silhouette.SilhouetteError):
        silhouette.mask_to_rgba(bytearray([1, 0]), 2, 2)

def test_project_exact_calibration_mapping():
    # calibration-exact mapping: mask must land at the calibrated pixels,
    # bottom-up rows like Blender image buffers (row 0 = bottom)
    faces = [[0, 1, 2, 3]]
    positions = [0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]
    calib = {"projection": "orthographic", "u_axis": [1.0, 0.0, 0.0],
             "d_axis": [0.0, 0.0, -1.0], "origin_world": [0.0, 0.0, 1.0],
             "origin_px": [0.0, 0.0], "world_per_pixel": 1.0 / 32.0}
    m = silhouette.project_mesh_silhouette(positions, faces,
                                           projection="orthographic",
                                           resolution=64, calib=calib)
    x0, y0, x1, y1 = silhouette.bbox(m, 64, 64)
    # x 0..1 world -> px 0..32; z 0..1 -> image rows 0..32 from top,
    # i.e. bottom-up mask rows 31..62 after center-sampled rasterization
    assert (x0, x1) == (0, 31)
    assert (y0, y1) == (31, 62)


def test_project_non_square_exact_frame_no_truncation():
    # M7 metric-validation regression: on a non-square frame the
    # exact-calibration mapping must place content at true reference
    # rows. The historical square min(w, h) buffer truncated everything
    # below the buffer height (probe: a slab at 602-688px of a
    # 309x688 reference vanished at res=309 but landed at res=688).
    wpp = 1.6 / 688
    calib = {"projection": "orthographic", "u_axis": [1.0, 0.0, 0.0],
             "d_axis": [0.0, 0.0, -1.0], "origin_world": [0.0, 0.0, 1.6],
             "origin_px": [0, 0], "world_per_pixel": wpp}
    # feet slab: z 0..0.2 -> d 602..688px -> bottom-up rows ~0..85
    positions = []
    for z in (0.0, 0.2):
        for x, y in ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)):
            positions += [x, y, z]
    faces = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 1, 5, 4], [1, 2, 6, 5],
             [2, 3, 7, 6], [3, 0, 4, 7]]
    m = silhouette.project_mesh_silhouette(positions, faces,
                                           projection="orthographic",
                                           resolution=(309, 688),
                                           calib=calib)
    assert len(m) == 309 * 688
    x0, y0, x1, y1 = silhouette.bbox(m, 309, 688)
    assert 0 <= y0 and y1 <= 86, (y0, y1)
    assert y1 >= 80, (y0, y1)
    # the square 309 buffer must truncate it entirely (documented defect)
    m_sq = silhouette.project_mesh_silhouette(positions, faces,
                                              projection="orthographic",
                                              resolution=309, calib=calib)
    assert silhouette.area(m_sq) == 0


def test_project_auto_fit_still_centers():
    faces = [[0, 1, 2, 3]]
    positions = [0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]
    # calibration without world_per_pixel -> auto-fit path
    calib = {"projection": "orthographic", "u_axis": [1.0, 0.0, 0.0],
             "d_axis": [0.0, 0.0, -1.0], "origin_world": [0.0, 0.0, 0.0],
             "origin_px": [0.0, 0.0]}
    m = silhouette.project_mesh_silhouette(positions, faces,
                                           projection="orthographic",
                                           resolution=64, margin=0.1,
                                           calib=calib)
    x0, y0, x1, y1 = silhouette.bbox(m, 64, 64)
    assert 0 < x0 and x1 < 63
    assert 0 < y0 and y1 < 63


def test_project_nonconvex_ngon_not_overfilled():
    # L-shaped n-gon cap: fan triangulation would paint the notch;
    # ear clipping must leave it empty
    faces = [[0, 1, 2, 3, 4, 5]]
    positions = [0, 0, 0, 2, 0, 0, 2, 0, 0.5, 0.8, 0, 0.5, 0.8, 0, 2,
                 0, 0, 2]
    calib = {"projection": "orthographic", "u_axis": [1.0, 0.0, 0.0],
             "d_axis": [0.0, 0.0, -1.0], "origin_world": [0.0, 0.0, 2.0],
             "origin_px": [0.0, 0.0], "world_per_pixel": 1.0 / 32.0}
    m = silhouette.project_mesh_silhouette(positions, faces,
                                           projection="orthographic",
                                           resolution=96, calib=calib)
    # notch = x 0.8..2, z 0.5..2 -> pixels x 26..63, rows (top-down) 0..48
    # bottom-up rows 47..95: must be empty
    for y in range(48, 96):
        for x in range(27, 63):
            assert not m[y * 96 + x], f"notch painted at {(x, y)}"
    # post = x 0..0.8, z 0.5..2 -> filled (row 79 -> z=1.5)
    assert m[(96 - 1 - 16) * 96 + 8]
    # base = x 0..2, z 0..0.5 -> filled (row 40 -> z~0.28, x=50px~1.56)
    assert m[40 * 96 + 50]
