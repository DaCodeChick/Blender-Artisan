"""Tests for pure topology analysis."""

from blender_artisan.engine import topology


# a closed cube: 8 verts, 12 edges, 6 quad faces
CUBE_POS = [
    -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
    -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
]
CUBE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]
CUBE_FACES = [
    [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
    [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
]


def test_cube_report():
    r = topology.topology_report(CUBE_POS, CUBE_EDGES, CUBE_FACES)
    assert r["vertices"] == 8
    assert r["edges"] == 12
    assert r["faces"] == 6
    assert r["components"] == 1
    assert r["boundary_edges"] == 0
    assert r["non_manifold_edges"] == 0
    assert r["wire_edges"] == 0
    assert r["loose_vertices"] == 0
    assert r["degenerate_faces"] == 0
    assert r["euler_characteristic"] == 2
    assert r["closed_manifold"] is True


def test_two_components():
    pos2 = []
    for i in range(8):
        pos2 += [CUBE_POS[3 * i] + 4, CUBE_POS[3 * i + 1], CUBE_POS[3 * i + 2]]
    edges = CUBE_EDGES + [(e[0] + 8, e[1] + 8) for e in CUBE_EDGES]
    faces2 = [[v + 8 for v in f] for f in CUBE_FACES]
    r = topology.topology_report(CUBE_POS + pos2, edges, CUBE_FACES + faces2)
    assert r["components"] == 2
    assert r["closed_manifold"] is True


def test_open_box_has_boundary():
    # cube minus its top face
    faces = CUBE_FACES[:5]
    r = topology.topology_report(CUBE_POS, CUBE_EDGES, faces)
    assert r["boundary_edges"] == 4
    assert r["closed_manifold"] is False


def test_non_manifold_edge_detected():
    # a 3-page "book": three triangles sharing the edge (0,1) -> that edge
    # has 3 faces
    pos = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1]
    faces = [[0, 1, 2], [0, 1, 3], [0, 1, 4]]
    edges = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (0, 4), (1, 4)]
    r = topology.topology_report(pos, edges, faces)
    assert r["non_manifold_edges"] == 1
    assert r["closed_manifold"] is False


def test_wire_edges_and_loose_vertices():
    pos = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    edges = [(0, 1)]  # wire edge; vertex 2 is loose
    r = topology.topology_report(pos, edges, [])
    assert r["wire_edges"] == 1
    assert r["loose_vertices"] == 1
    assert r["components"] == 2  # {0,1} and {2}


def test_degenerate_faces():
    # face 1 is collapsed (all points identical)
    pos = [0, 0, 0, 1, 0, 0, 0, 1, 0, 5, 5, 5, 5, 5, 5, 5, 5, 5]
    faces = [[0, 1, 2], [3, 4, 5]]
    r = topology.topology_report(pos, [], faces)
    assert r["degenerate_faces"] == 1
    assert 1 in r["degenerate_face_indices"]


def test_euler_characteristic_spheres_and_tori():
    assert topology.euler_characteristic(8, 12, 6) == 2
    # torus from a grid: V - E + F = 0
    assert topology.euler_characteristic(9, 27, 18) == 0


def test_components_union_find_isolated():
    assert topology.components(0, []) == 0
    assert topology.components(3, []) == 3
    assert topology.components(3, [(0, 1)]) == 2
    assert topology.components(4, [(0, 1), (1, 2), (2, 0)]) == 2