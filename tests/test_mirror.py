"""Tests for symmetry enforcement (pure engine)."""

import pytest

from blender_artisan.engine import mirror


def test_pair_averaged_to_symmetric_consensus():
    # asymmetric pair across x=0: (1,0,0) and (-1.2,0,0)
    r = mirror.enforce_symmetry([1, 0, 0, -1.2, 0, 0], axis="x",
                                tolerance=0.5, mode="average")
    assert r["pairs"] == 1
    assert r["moved"] == 2
    assert r["unmatched"] == 0
    x0, x1 = r["positions"][0], r["positions"][3]
    assert abs(x0 + x1) < 1e-9  # exact mirror after averaging
    assert abs(x0 - 1.1) < 1e-9  # midpoint preserved


def test_snap_takes_exact_partner_mirror():
    r = mirror.enforce_symmetry([1, 0, 0, -1.2, 0, 0], axis="x",
                                tolerance=0.5, mode="snap")
    assert r["pairs"] == 1
    # vertex 0 snaps to the mirror of vertex 1's position; the pair is an
    # exact mirror of each other afterwards
    assert r["positions"][0] == pytest.approx(1.2)
    assert r["positions"][3] == pytest.approx(-1.2)
    assert r["positions"][0] == pytest.approx(-r["positions"][3])


def test_unmatched_vertices_untouched_and_reported():
    r = mirror.enforce_symmetry([1, 0, 0, 5, 5, 5], axis="x", tolerance=0.1)
    assert r["pairs"] == 0
    assert r["moved"] == 0
    assert r["unmatched"] == 2
    assert r["positions"] == [1, 0, 0, 5, 5, 5]


def test_on_plane_vertices_are_fixed_points():
    r = mirror.enforce_symmetry([0, 3, 0, 1, 0, 0, -1, 0, 0], axis="x",
                                tolerance=0.1)
    # vertex 0 sits on the plane -> untouched; the pair symmetrizes
    assert r["positions"][0:3] == [0, 3, 0]
    assert abs(r["positions"][3] + r["positions"][6]) < 1e-9


def test_symmetrized_result_measures_symmetric():
    from blender_artisan.engine import metrics as gm
    # v0/v1 are an asymmetric pair (mirror distance 0.3); v2/v3 sit on the
    # mirror plane and are fixed points
    positions = [1, 0, 0, -1.3, 0, 0, 0, 1, 0, 0, -1, 1]
    r = mirror.enforce_symmetry(positions, axis="x", tolerance=0.5)
    assert r["pairs"] == 1
    score = gm.mirror_symmetry(r["positions"], axis="x",
                               quantization=0.01)["symmetry_score"]
    assert score == 1.0


def test_unpairable_asymmetry_is_left_and_reported():
    from blender_artisan.engine import metrics as gm
    positions = [1, 0, 0, -1.3, 0, 0]
    r = mirror.enforce_symmetry(positions, axis="x", tolerance=0.2)
    assert r["pairs"] == 0
    # honest: the measurement still shows the asymmetry
    score = gm.mirror_symmetry(r["positions"], axis="x",
                               quantization=0.01)["symmetry_score"]
    assert score < 1.0


def test_invalid_arguments():
    with pytest.raises(ValueError):
        mirror.enforce_symmetry([0, 0, 0], axis="w")
    with pytest.raises(ValueError):
        mirror.enforce_symmetry([0, 0, 0], mode="mirror")
    with pytest.raises(ValueError):
        mirror.enforce_symmetry([0, 0, 0], tolerance=0.0)


def test_deterministic_pairing():
    a = mirror.enforce_symmetry([1, 0, 0, -1, 0, 0, 2, 0, 0, -2.1, 0, 0],
                                axis="x", tolerance=0.3)
    b = mirror.enforce_symmetry([1, 0, 0, -1, 0, 0, 2, 0, 0, -2.1, 0, 0],
                                axis="x", tolerance=0.3)
    assert a["positions"] == b["positions"]