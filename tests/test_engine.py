"""Tests for pure geometry engine: deform, organic fields, metrics."""

import math

from blender_artisan.engine import deform, metrics as gm, organic


# -- falloff ------------------------------------------------------------------

def test_falloff_shape():
    assert deform.falloff(0.0, 1.0) == 1.0
    assert deform.falloff(1.0, 1.0) == 0.0
    assert deform.falloff(1.5, 1.0) == 0.0
    mid = deform.falloff(0.5, 1.0)
    assert 0.0 < mid < 1.0
    # monotone decreasing
    prev = 1.0
    for d in (0.1, 0.3, 0.5, 0.7, 0.9):
        w = deform.falloff(d, 1.0)
        assert w < prev
        prev = w


def test_smoothstep():
    assert deform.smoothstep(-1) == 0.0
    assert deform.smoothstep(2) == 1.0
    assert abs(deform.smoothstep(0.5) - 0.5) < 1e-9


# -- local deform ---------------------------------------------------------------

def _flat_normal(i, center=(0, 0, 0)):
    """Outward radial normal for a vertex on the unit sphere-ish grid."""
    pass


def test_inflate_moves_along_normals_with_falloff():
    # three vertices at distances 0, 0.5, 1.5 from center; normal = +x
    positions = [0.0, 0, 0, 0.5, 0, 0, 1.5, 0, 0]
    normals = [1, 0, 0, 1, 0, 0, 1, 0, 0]
    stats = deform.apply_local_deform(
        positions, normals, center=(0, 0, 0), radius=1.0,
        mode="inflate", magnitude=0.2)
    assert stats["affected_vertices"] == 2  # third is outside radius
    # falloff weighting: the center vertex moves further than the mid vertex
    center_move = positions[0] - 0.0
    mid_move = positions[3] - 0.5
    assert center_move > mid_move > 0.0
    assert positions[6] == 1.5  # untouched


def test_displacement_cap_protects_proportions():
    positions = [0.0, 0, 0, 0.1, 0, 0]
    normals = [1, 0, 0, 1, 0, 0]
    deform.apply_local_deform(
        positions, normals, center=(0, 0, 0), radius=1.0,
        mode="inflate", magnitude=5.0, max_displacement=0.05)
    assert positions[0] <= 0.05 + 1e-9


def test_move_mode_uses_normalized_direction():
    positions = [0.0, 0, 0]
    normals = [0, 1, 0]
    deform.apply_local_deform(
        positions, normals, center=(0, 0, 0), radius=1.0,
        mode="move", magnitude=1.0, direction=(0, 0, 3))
    assert abs(positions[2] - 1.0) < 1e-9  # normalized


def test_shrink_moves_toward_center():
    positions = [0.8, 0, 0]
    normals = [1, 0, 0]
    deform.apply_local_deform(
        positions, normals, center=(0, 0, 0), radius=1.0,
        mode="shrink", magnitude=0.4)
    expected = 0.8 - 0.4 * deform.falloff(0.8, 1.0)
    assert abs(positions[0] - expected) < 1e-9


def test_zero_direction_rejected():
    try:
        deform.apply_local_deform([0, 0, 0], [1, 0, 0], (0, 0, 0), 1.0,
                                  "move", 1.0, direction=(0, 0, 0))
        assert False, "should raise"
    except ValueError:
        pass


# -- local smoothing ---------------------------------------------------------------

def _adjacency(n):
    adj = [[] for _ in range(n)]
    for i in range(n - 1):
        adj[i].append(i + 1)
        adj[i + 1].append(i)
    return adj


def test_local_smooth_dampens_spike_locally():
    # a line of vertices with a spike at index 5, smooth region around it
    n = 15
    flat = []
    for i in range(n):
        flat += [float(i), 0.0, 0.0]
    flat[3 * 5] += 1.0  # spike (vertex now at x=6)
    before_spike = flat[3 * 5]
    deform.apply_local_smooth(flat, _adjacency(n), center=(6.0, 0, 0),
                              radius=2.5, iterations=20, factor=0.6)
    # spike damped substantially
    assert flat[3 * 5] < before_spike - 0.5
    # far vertices outside the region untouched
    assert abs(flat[0] - 0.0) < 1e-6
    assert abs(flat[3 * 14] - 14.0) < 1e-6


def test_smooth_preserves_flat_line_outside_region():
    # straight line = Laplacian fixed point; region-limited smoothing must
    # leave both the region and everything outside it unchanged
    n = 15
    flat = []
    for i in range(n):
        flat += [float(i), 0.0, 0.0]
    original = list(flat)
    deform.apply_local_smooth(flat, _adjacency(n), center=(7.0, 0, 0),
                              radius=2.5, iterations=5, factor=0.5)
    for i in range(n):
        assert abs(flat[3 * i] - original[3 * i]) < 1e-9


# -- organic field ------------------------------------------------------------------

def test_radial_displacement_deterministic():
    unit = []
    for i in range(64):
        theta = i * 0.7
        z = math.sin(i * 1.3)
        r = math.sqrt(max(0.0, 1 - min(1.0, z * z)))
        unit += [r * math.cos(theta), r * math.sin(theta), z]
    a = organic.radial_displacement(unit, seed=7)
    b = organic.radial_displacement(unit, seed=7)
    assert a == b
    c = organic.radial_displacement(unit, seed=8)
    assert a != c


def test_radial_displacement_bounded():
    unit = []
    for i in range(128):
        phi = math.acos(1 - 2 * (i + 0.5) / 128)
        theta = math.pi * (1 + 5 ** 0.5) * i
        unit += [math.sin(phi) * math.cos(theta),
                 math.sin(phi) * math.sin(theta), math.cos(phi)]
    out = organic.radial_displacement(unit, seed=3, lobe_strength=0.2, noise_strength=0.1)
    for i in range(len(out) // 3):
        r = math.sqrt(sum(c * c for c in out[3 * i:3 * i + 3]))
        # displacement cannot exceed strength bounds (+ noise bound 1.0)
        assert r < 1.35 + 1e-9


def test_value_noise_range():
    noise = organic.value_noise_3d(11)
    for i in range(200):
        v = noise.sample(i * 0.37, i * 0.71, i * 0.13)
        assert -1.0 <= v <= 1.0


# -- metrics ---------------------------------------------------------------------------

def test_bounding_box_and_proportions():
    positions = [0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 4]
    bb = gm.bounding_box(positions)
    assert bb["size"] == [2.0, 1.0, 4.0]
    prop = gm.proportions(positions)
    assert prop["x:y:z"] == [0.5, 0.25, 1.0]
    assert prop["tallest_axis"] == "z"


def test_tetra_volume():
    # unit tetrahedron volume = 1/6, faces wound outward
    positions = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]
    tris = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    result = gm.mesh_volume_and_area(positions, tris)
    assert abs(result["volume"] - 1 / 6) < 1e-5  # stored rounded to 6 decimals
    assert result["surface_area"] > 0


def test_mirror_symmetry_perfect():
    positions = []
    for i in range(10):
        x, y, z = (i % 4) * 0.5, (i // 4) * 0.5, 0.25 * i
        positions += [x, y, z, -x, y, z]
    result = gm.mirror_symmetry(positions, axis="x", quantization=0.01)
    assert result["symmetry_score"] == 1.0


def test_mirror_symmetry_asymmetric():
    # vertices off the mirror plane, no mirrored counterparts
    positions = [1.0, 0.0, 0.0, 2.0, 0.5, 0.0]
    result = gm.mirror_symmetry(positions, axis="x", quantization=0.01)
    assert result["symmetry_score"] == 0.0