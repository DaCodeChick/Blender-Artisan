"""Tests for pure image<->world coordinate calibration (engine.coords)."""

import pytest

from blender_artisan.engine import coords


def valid_calib():
    return {
        "projection": "orthographic",
        "u_axis": [1.0, 0.0, 0.0],
        "d_axis": [0.0, 0.0, -1.0],
        "origin_world": [0.0, 0.0, 1.0],
        "origin_px": [0.0, 0.0],
        "world_per_pixel": 0.1,
    }


def test_validate_accepts_good_calibration():
    out = coords.validate_calibration(valid_calib())
    assert out["world_per_pixel"] == 0.1


def test_reject_non_perpendicular_axes():
    calib = valid_calib()
    calib["d_axis"] = [1.0, 0.0, 0.0]
    with pytest.raises(coords.CalibrationError):
        coords.validate_calibration(calib)


def test_reject_non_unit_axes():
    calib = valid_calib()
    calib["u_axis"] = [2.0, 0.0, 0.0]
    with pytest.raises(coords.CalibrationError):
        coords.validate_calibration(calib)


def test_reject_nonpositive_scale():
    calib = valid_calib()
    calib["world_per_pixel"] = 0.0
    with pytest.raises(coords.CalibrationError):
        coords.validate_calibration(calib)


def test_perspective_passes_validation_but_refuses_ortho_conversion():
    calib = valid_calib()
    calib["projection"] = "perspective"
    coords.validate_calibration(calib)  # structural only
    with pytest.raises(coords.CalibrationError):
        coords.ortho_image_to_world(1, 2, calib)
    info = coords.perspective_uncertainty(calib)
    assert info["exact_dimensional_correspondence"] is False
    assert info["silhouette_scale_known"] is False


def test_image_to_world_front_axes():
    calib = valid_calib()  # u=+X, d=-Z, origin (0,0,1), 0.1 per px
    w = coords.ortho_image_to_world(10, 20, calib)
    assert w == pytest.approx([1.0, 0.0, -1.0])


def test_round_trip():
    calib = valid_calib()
    px = (37.5, -12.25)
    w = coords.ortho_image_to_world(*px, calib)
    back = coords.ortho_world_to_image(w, calib)
    assert back == pytest.approx(list(px))


def test_solve_scale_from_known_dimension():
    calib = valid_calib()
    out = coords.solve_scale_from_known_dimension(calib, 2.0, 200)
    assert out["world_per_pixel"] == pytest.approx(0.01)
    with pytest.raises(coords.CalibrationError):
        coords.solve_scale_from_known_dimension(calib, 2.0, 0)


def test_solve_ortho_from_two_points():
    calib = valid_calib()
    calib["origin_world"] = [0.0, 0.0, 0.0]
    out = coords.solve_ortho_from_two_points(
        [0, 0], [50, 0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], calib)
    assert out["world_per_pixel"] == pytest.approx(0.02)
    assert out["projection"] == "orthographic"
    with pytest.raises(coords.CalibrationError):
        coords.solve_ortho_from_two_points([0, 0], [0, 0], [0, 0, 0],
                                           [1, 0, 0], calib)


def test_consistency_ok():
    front = valid_calib()
    front["world_per_pixel"] = 0.01  # 200px * 0.01 = 2.0 world
    side = valid_calib()
    side["world_per_pixel"] = 0.01
    side["u_axis"] = [0.0, -1.0, 0.0]  # right view: image +x = -Y
    calibs = {"front": front, "right": side}
    extents = {"front": (200, 300), "right": (100, 300)}
    # pairwise: front z span 3.0 == right z span 3.0 -> consistent
    res = coords.check_view_consistency(calibs, extents)
    assert res["consistent"], res["conflicts"]


def test_consistency_detects_conflict():
    front = valid_calib()
    front["world_per_pixel"] = 0.01
    right = valid_calib()
    right["world_per_pixel"] = 0.05  # mis-scaled sibling view
    right["u_axis"] = [0.0, -1.0, 0.0]
    res = coords.check_view_consistency(
        {"front": front, "right": right},
        {"front": (200, 300), "right": (100, 300)})
    assert not res["consistent"]
    assert res["conflicts"]


def test_consistency_absolute_dims_optional():
    front = valid_calib()
    front["world_per_pixel"] = 0.01
    res = coords.check_view_consistency(
        {"front": front}, {"front": (200, 300)},
        dims={"x": 2.0, "z": 3.0}, check_absolute=True)
    assert res["consistent"], res["conflicts"]
    res = coords.check_view_consistency(
        {"front": front}, {"front": (200, 300)},
        dims={"x": 2.5, "z": 3.0}, check_absolute=True)
    assert not res["consistent"]


def test_consistency_skips_perspective():
    calib = valid_calib()
    calib["projection"] = "perspective"
    res = coords.check_view_consistency({"front": calib},
                                        {"front": (100, 100)},
                                        {"x": 1, "z": 1})
    assert res["consistent"]
    assert res["checks"][0]["skipped"] is True


def test_default_axes_exist_for_core_roles():
    for role in ("front", "back", "left", "right", "top", "bottom"):
        u, d = coords.default_axes(role)
        assert len(u) == 3 and len(d) == 3
    with pytest.raises(coords.CalibrationError):
        coords.default_axes("three_quarter")