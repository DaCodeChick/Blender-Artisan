"""Tests for pure loft construction core."""

import pytest

from blender_artisan.engine import loft


def _ring(radius, z, n=4):
    import math
    return [[radius * math.cos(2 * math.pi * k / n),
             radius * math.sin(2 * math.pi * k / n), z] for k in range(n)]


def test_validate_profiles_ok():
    rings = loft.validate_profiles([_ring(1, 0), _ring(2, 1), _ring(1, 2)])
    assert len(rings) == 3
    assert len(rings[0]) == 4
    assert all(len(p) == 3 for p in rings[0])


def test_validate_rejects_too_few_rings():
    with pytest.raises(loft.LoftError):
        loft.validate_profiles([_ring(1, 0)])
    with pytest.raises(loft.LoftError):
        loft.validate_profiles([])


def test_validate_rejects_mismatched_ring_sizes():
    with pytest.raises(loft.LoftError, match="same point count"):
        loft.validate_profiles([_ring(1, 0, 4), _ring(2, 1, 5)])


def test_validate_rejects_degenerate_rings():
    with pytest.raises(loft.LoftError):
        loft.validate_profiles([[[0, 0, 0]] * 4, _ring(2, 1)])
    with pytest.raises(loft.LoftError):
        loft.validate_profiles([_ring(1, 0, 2), _ring(2, 1, 2)])  # < 3 points


def test_validate_rejects_non_finite():
    with pytest.raises(loft.LoftError):
        loft.validate_profiles([[[0, 0, 0], [1, 0, 0], [float("nan"), 0, 0],
                                 _ring(1, 1)[3]]])


def test_loft_face_indices_structure():
    # 3 rings of 4, both caps: 2*4 side quads + 2 cap n-gons = 10 faces
    info = loft.loft_face_indices(4, 3, cap_start=True, cap_end=True)
    assert info["vertex_count"] == 12
    assert info["side_faces"] == 8
    assert info["caps"] == 2
    assert info["face_count"] == 10
    # side quads reference consecutive rings
    quad = info["faces"][0]
    assert len(quad) == 4
    assert max(quad) < 12
    # caps are n-gons of the end rings
    assert info["faces"][-1] == [8, 9, 10, 11]
    assert info["faces"][-2] == [3, 2, 1, 0]  # reversed start cap


def test_loft_face_indices_no_caps():
    info = loft.loft_face_indices(6, 2)
    assert info["face_count"] == 6
    assert info["caps"] == 0


def test_loft_face_indices_rejects_degenerate():
    with pytest.raises(loft.LoftError):
        loft.loft_face_indices(2, 3)
    with pytest.raises(loft.LoftError):
        loft.loft_face_indices(4, 1)


def test_profile_axis_trend():
    profiles = [_ring(1, 0), _ring(1, 1), _ring(1, 2)]
    assert loft.profile_axis_trend(profiles) == "z"
    sideways = [[[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]],
                [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]]]
    assert loft.profile_axis_trend(sideways) == "x"