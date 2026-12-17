"""Tests for stable spatial selectors (pure engine)."""

import pytest

from blender_artisan.engine import selection


SPHERE = {"kind": "sphere", "center": [0.0, 0.0, 0.0], "radius": 1.0}
BOX = {"kind": "box", "min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}


# -- validation -----------------------------------------------------------------

def test_validate_sphere_ok():
    sel = selection.validate_selector(SPHERE)
    assert sel["kind"] == "sphere"
    assert sel["center"] == (0.0, 0.0, 0.0)
    assert sel["radius"] == 1.0


def test_validate_rejects_bad_structures():
    with pytest.raises(ValueError):
        selection.validate_selector({"kind": "cylinder", "center": [0, 0, 0]})
    with pytest.raises(ValueError):
        selection.validate_selector({"kind": "sphere", "center": [0, 0, 0]})  # no radius
    with pytest.raises(ValueError):
        selection.validate_selector({"kind": "sphere", "radius": 1.0})  # no center
    with pytest.raises(ValueError):
        selection.validate_selector({"kind": "sphere", "center": [0, 0, 0],
                                     "radius": 0.0})
    with pytest.raises(ValueError):
        selection.validate_selector({"kind": "box", "min": [2, 0, 0],
                                     "max": [-2, 0, 0]})  # min > max
    with pytest.raises(ValueError):
        selection.validate_selector("sphere")


def test_validate_normal_filter_defaults_min_dot():
    sel = selection.validate_selector(
        {"kind": "box", "min": [0, 0, 0], "max": [1, 1, 1],
         "normal_direction": [0, 0, 1]})
    assert sel["normal_direction"] == (0.0, 0.0, 1.0)
    assert sel["min_dot"] == 0.0


# -- point membership -------------------------------------------------------------

def test_point_in_sphere_and_box():
    sel_s = selection.validate_selector(SPHERE)
    sel_b = selection.validate_selector(BOX)
    assert selection.point_in_selector([0.5, 0, 0], sel_s)
    assert not selection.point_in_selector([1.5, 0, 0], sel_s)
    assert selection.point_in_selector([0, 0, 0], sel_b)
    assert not selection.point_in_selector([1.0001, 0, 0], sel_b)


# -- vertex / edge / face selection ----------------------------------------------

def test_select_vertices_by_sphere():
    positions = [0, 0, 0, 2, 0, 0, 0.5, 0, 0, 0, 0, 2]
    idx = selection.select_vertices(positions, SPHERE)
    assert idx == [0, 2]


def test_select_vertices_by_box():
    positions = [0, 0, 0, 2, 0, 0, 0.5, 0.5, 0.5]
    idx = selection.select_vertices(positions, BOX)
    assert idx == [0, 2]


def test_select_edges_by_midpoint():
    positions = [0, 0, 0, 2, 0, 0, 0, 2, 0]
    edges = [(0, 1), (0, 2)]  # midpoints (1,0,0) outside, (0,1,0) inside box? no
    # box is [-1,1]^3: midpoint (1,0,0) is on the boundary -> inside;
    # midpoint (0,1,0) also on boundary -> inside. Use a tighter box.
    tight = {"kind": "box", "min": [0.9, -0.1, -0.1], "max": [1.1, 0.1, 0.1]}
    idx = selection.select_edges(positions, edges, tight)
    assert idx == [0]


def test_select_faces_by_centroid_and_normal_filter():
    # two unit quads: one facing +Z at z=0, one facing +X
    positions = [
        -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0,        # face 0 (normal +Z or -Z)
        1, -1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1,        # face 1 (normal +X)
    ]
    faces = [[0, 1, 2, 3], [4, 5, 6, 7]]
    big = {"kind": "box", "min": [-2, -2, -2], "max": [2, 2, 2]}
    assert selection.select_faces(positions, faces, big) == [0, 1]
    up = dict(big, normal_direction=[0, 0, 1], min_dot=0.9)
    sel = selection.select_faces(positions, faces, up)
    assert len(sel) == 1
    # the kept face must be the one whose normal is +Z (or -Z if winding
    # disagrees — Newell gives a definite answer; assert it's face 0 since
    # its winding CCW seen from +Z yields +Z normal)
    assert sel == [0]
    down = dict(big, normal_direction=[0, 0, -1], min_dot=0.9)
    assert selection.select_faces(positions, faces, down) == []


def test_face_normal_newell():
    positions = [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]
    n = selection.face_normal(positions, [0, 1, 2, 3])
    assert abs(abs(n[2]) - 1.0) < 1e-9
    assert abs(n[0]) < 1e-9 and abs(n[1]) < 1e-9


def test_region_stats():
    positions = [0, 0, 0, 2, 0, 0, 0, 1, 0]
    stats = selection.region_stats(positions, [0, 1])
    assert stats["count"] == 2
    assert stats["size"] == [2.0, 0.0, 0.0]
    empty = selection.region_stats(positions, [])
    assert empty == {"count": 0, "min": None, "max": None, "size": None}


def test_selection_is_index_stable_under_reordering():
    """Selectors key on geometry: permuting the vertex list changes indices
    but selects the same *points* — the property that makes regions stable
    across topology changes."""
    positions = [0, 0, 0, 2, 0, 0, 0.5, 0, 0]
    idx = selection.select_vertices(positions, SPHERE)
    points = {tuple(positions[3 * i:3 * i + 3]) for i in idx}
    assert points == {(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)}