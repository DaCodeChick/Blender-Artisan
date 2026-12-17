"""Tests for pure landmark/constraint model (engine.landmarks)."""

import pytest

from blender_artisan.engine import landmarks


def lm(name, world=None, prov="user", **kw):
    d = {"name": name, "provenance": prov}
    if world is not None:
        d["world"] = world
    d.update(kw)
    return d


def test_validate_rejects_bad_fields():
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_landmark({"name": ""})
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_landmark(lm("a", prov="guessed"))
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_landmark(lm("a", confidence=1.5))
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_landmark(lm("a", world=[1, 2]))
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_landmark(lm("a", ref_points={"r": [1]}))
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_landmark(lm("a", tolerance=-1))
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_landmark(lm("a", priority="urgent"))
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_landmark(lm("a", relative_to={"component": "c"}))


def test_duplicate_names_rejected():
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_landmark_set([lm("a"), lm("a")])


def test_distance_constraint_pass_fail_unmeasured():
    lms = [lm("a", [0, 0, 0]), lm("b", [3, 0, 0]), lm("c")]
    cons = [{"kind": "distance", "a": "a", "b": "b", "target": 3.0,
             "tolerance": 0.1},
            {"kind": "distance", "a": "a", "b": "b", "target": 5.0,
             "tolerance": 0.1},
            {"kind": "distance", "a": "a", "b": "c", "target": 1.0}]
    res = landmarks.evaluate_constraints(lms, cons)
    assert res[0]["passed"] and res[0]["status"] == "measured"
    assert not res[1]["passed"]
    assert res[2]["status"] == "unmeasured" and not res[2]["passed"]


def test_inferred_provenance_warns():
    lms = [lm("a", [0, 0, 0], prov="inferred"), lm("b", [1, 0, 0])]
    cons = [{"kind": "distance", "a": "a", "b": "b", "target": 1.0}]
    res = landmarks.evaluate_constraints(lms, cons)
    assert "provenance_warning" in res[0]


def test_none_override_blocks_stored_fallback():
    lms = [lm("a", [0, 0, 0]), lm("b", [1, 0, 0])]
    cons = [{"kind": "distance", "a": "a", "b": "b", "target": 1.0,
             "tolerance": 0.01}]
    res = landmarks.evaluate_constraints(lms, cons, overrides={"b": None})
    assert res[0]["status"] == "unmeasured"
    assert not res[0]["passed"]


def test_overrides_take_precedence():
    lms = [lm("a", [0, 0, 0]), lm("b", [9, 0, 0])]
    cons = [{"kind": "distance", "a": "a", "b": "b", "target": 1.0,
             "tolerance": 0.01}]
    res = landmarks.evaluate_constraints(
        lms, cons, overrides={"b": [1.0, 0.0, 0.0]})
    assert res[0]["passed"]


def test_symmetry_constraint():
    lms = [lm("l", [-1, 0, 0]), lm("r", [1, 0, 0])]
    cons = [{"kind": "symmetry", "a": "l", "b": "r", "axis": "x",
             "tolerance": 1e-9}]
    res = landmarks.evaluate_constraints(lms, cons)
    assert res[0]["passed"]
    lms[1]["world"] = [1.2, 0, 0]
    res = landmarks.evaluate_constraints(lms, cons)
    assert not res[0]["passed"]


def test_alignment_constraint():
    lms = [lm("a", [2.5, 0, 3.0])]
    cons = [{"kind": "alignment", "a": "a", "axis": "z", "target": 3.0,
             "tolerance": 0.01}]
    assert landmarks.evaluate_constraints(lms, cons)[0]["passed"]
    cons[0]["target"] = 3.5
    assert not landmarks.evaluate_constraints(lms, cons)[0]["passed"]


def test_constraint_validation_errors():
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_constraint({"kind": "distance", "a": "a"})
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_constraint({"kind": "alignment", "a": "a"})
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_constraint({"kind": "warp", "a": "a", "b": "b"})
    with pytest.raises(landmarks.LandmarkError):
        landmarks.validate_constraint({"kind": "distance", "a": "a", "b": "b",
                                       "target": -1})