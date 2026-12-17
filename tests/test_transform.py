"""Tests for localized rigid transforms (pure engine)."""

import math

import pytest

from blender_artisan.engine import transform


def test_translate_moves_only_selected():
    positions = [0, 0, 0, 1, 0, 0, 2, 0, 0]
    r = transform.transform_vertices(positions, [1], "translate",
                                     vector=[0, 5, 0])
    assert r["moved"] == 1
    assert r["positions"] == [0, 0, 0, 1, 5, 0, 2, 0, 0]
    assert r["max_displacement"] == pytest.approx(5.0)


def test_translate_requires_vector():
    with pytest.raises(ValueError):
        transform.transform_vertices([0, 0, 0], [0], "translate")


def test_rotate_90_about_z():
    positions = [1, 0, 0]
    r = transform.transform_vertices(positions, [0], "rotate", angle_deg=90,
                                     axis=[0, 0, 1], pivot=[0, 0, 0])
    assert r["positions"][0] == pytest.approx(0.0, abs=1e-12)
    assert r["positions"][1] == pytest.approx(1.0, abs=1e-12)
    assert r["positions"][2] == pytest.approx(0.0, abs=1e-12)


def test_rotate_about_offset_pivot():
    # point (2,0,0) rotated 180 deg about pivot (1,0,0) -> (0,0,0)
    positions = [2, 0, 0]
    r = transform.transform_vertices(positions, [0], "rotate", angle_deg=180,
                                     axis=[0, 1, 0], pivot=[1, 0, 0])
    assert r["positions"][0] == pytest.approx(0.0, abs=1e-12)
    assert r["positions"][2] == pytest.approx(0.0, abs=1e-12)


def test_rotate_preserves_distance_to_pivot():
    positions = [3, 4, 0]
    r = transform.transform_vertices(positions, [0], "rotate", angle_deg=37,
                                     axis=[1, 1, 1], pivot=[1, 1, 1])
    p = r["positions"]
    d_before = math.sqrt(4 + 9 + 1)
    d_after = math.sqrt((p[0] - 1) ** 2 + (p[1] - 1) ** 2 + (p[2] - 1) ** 2)
    assert d_after == pytest.approx(d_before, abs=1e-9)


def test_scale_about_pivot():
    positions = [2, 0, 0, -2, 0, 0]
    r = transform.transform_vertices(positions, [0, 1], "scale", scale=0.5,
                                     pivot=[0, 0, 0])
    assert r["positions"][0] == pytest.approx(1.0)
    assert r["positions"][3] == pytest.approx(-1.0)
    assert r["moved"] == 2


def test_scale_rejects_nonpositive():
    with pytest.raises(ValueError):
        transform.transform_vertices([1, 0, 0], [0], "scale", scale=0.0)


def test_unknown_mode_and_bad_index():
    with pytest.raises(ValueError):
        transform.transform_vertices([0, 0, 0], [0], "shear")
    with pytest.raises(ValueError):
        transform.transform_vertices([0, 0, 0], [5], "translate",
                                     vector=[1, 0, 0])


def test_empty_selection_is_noop():
    positions = [1, 2, 3]
    r = transform.transform_vertices(positions, [], "translate",
                                     vector=[9, 9, 9])
    assert r == {"positions": [1, 2, 3], "moved": 0, "max_displacement": 0.0}


def test_zero_angle_rotate_is_noop():
    positions = [1, 2, 3]
    r = transform.transform_vertices(positions, [0], "rotate", angle_deg=0.0)
    assert r["moved"] == 0