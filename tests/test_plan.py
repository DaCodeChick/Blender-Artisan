"""Tests for construction plans (pure core)."""

import pytest

from blender_artisan.core.plan import (AcceptanceCriterion, ConstructionPlan,
                                       PlanComponent, PlanError, PlanStage)


def _minimal_plan():
    return ConstructionPlan(
        title="Stylized head base",
        components=[PlanComponent(name="cranium", role="skull mass",
                                  target_dimensions={"x": 1.4, "y": 1.6,
                                                     "z": 1.5},
                                  position=[0, 0, 1.2], symmetry="x")],
        stages=[PlanStage(name="construct", operations=["mesh.loft"]),
                PlanStage(name="refine", operations=["mesh.symmetrize"],
                          depends_on=["construct"])],
        criteria=[AcceptanceCriterion(metric="height", target=2.6,
                                      tolerance=0.2)],
    )


def test_valid_plan_passes():
    _minimal_plan().validate()


def test_roundtrip_serialization():
    plan = _minimal_plan()
    restored = ConstructionPlan.from_dict(plan.to_dict())
    assert restored.to_dict() == plan.to_dict()


def test_rejects_empty_title_and_empty_plan():
    with pytest.raises(PlanError):
        ConstructionPlan().validate()


def test_rejects_duplicate_component_names():
    plan = ConstructionPlan(title="t", components=[
        PlanComponent(name="a"), PlanComponent(name="a")])
    with pytest.raises(PlanError, match="duplicate component"):
        plan.validate()


def test_rejects_bad_target_dimensions():
    plan = ConstructionPlan(
        title="t",
        components=[PlanComponent(name="a",
                                  target_dimensions={"w": 1.0})])
    with pytest.raises(PlanError, match="x/y/z"):
        plan.validate()
    plan2 = ConstructionPlan(
        title="t",
        components=[PlanComponent(name="a",
                                  target_dimensions={"x": -1.0})])
    with pytest.raises(PlanError):
        plan2.validate()


def test_rejects_unknown_stage_dependency_and_cycles():
    plan = ConstructionPlan(title="t", stages=[
        PlanStage(name="a", operations=["x"], depends_on=["b"]),
        PlanStage(name="b", operations=["y"], depends_on=["a"]),
    ])
    with pytest.raises(PlanError, match="cycle"):
        plan.validate()
    plan2 = ConstructionPlan(title="t", stages=[
        PlanStage(name="a", operations=["x"], depends_on=["nope"])])
    with pytest.raises(PlanError, match="unknown stage"):
        plan2.validate()


def test_stage_requires_operations():
    plan = ConstructionPlan(title="t",
                            stages=[PlanStage(name="a", operations=[])])
    with pytest.raises(PlanError, match="at least one operation"):
        plan.validate()


def test_rejects_unknown_metric_and_bad_targets():
    plan = ConstructionPlan(title="t", criteria=[
        AcceptanceCriterion(metric="good_vibes", target=1.0)])
    with pytest.raises(PlanError, match="unknown"):
        plan.validate()
    plan2 = ConstructionPlan(title="t", criteria=[
        AcceptanceCriterion(metric="closed_manifold", target=1.0)])
    with pytest.raises(PlanError, match="boolean"):
        plan2.validate()


def test_evaluate_pass_and_fail():
    plan = _minimal_plan()
    report = plan.evaluate({"dimensions": [1.5, 1.6, 2.7]})
    assert report["passed"] is True
    assert report["n_passed"] == 1
    # out of tolerance
    report2 = plan.evaluate({"dimensions": [1.5, 1.6, 3.0]})
    assert report2["passed"] is False
    assert report2["results"][0]["detail"]


def test_evaluate_unmeasured_never_passes():
    plan = _minimal_plan()
    report = plan.evaluate({})
    assert report["passed"] is False
    assert report["n_unmeasured"] == 1
    assert report["results"][0]["status"] == "unmeasured"


def test_evaluate_bool_metric():
    plan = ConstructionPlan(title="t", criteria=[
        AcceptanceCriterion(metric="closed_manifold", target=True)])
    assert plan.evaluate({"closed_manifold": True})["passed"] is True
    assert plan.evaluate({"closed_manifold": False})["passed"] is False
    assert plan.evaluate({})["passed"] is False


def test_evaluate_all_metric_families():
    plan = ConstructionPlan(title="t", criteria=[
        AcceptanceCriterion(metric="dimension_x", target=1.0),
        AcceptanceCriterion(metric="width", target=1.0),
        AcceptanceCriterion(metric="depth", target=2.0),
        AcceptanceCriterion(metric="height", target=3.0),
        AcceptanceCriterion(metric="volume", target=6.0),
        AcceptanceCriterion(metric="surface_area", target=22.0),
        AcceptanceCriterion(metric="symmetry_score", target=1.0),
        AcceptanceCriterion(metric="components", target=1),
        AcceptanceCriterion(metric="vertex_count", target=8),
        AcceptanceCriterion(metric="face_count", target=6),
    ])
    measurements = {
        "dimensions": [1.0, 2.0, 3.0], "volume": 6.0, "surface_area": 22.0,
        "symmetry_score": 1.0, "components": 1, "vertices": 8, "faces": 6,
    }
    report = plan.evaluate(measurements)
    assert report["passed"] is True, report["results"]


def test_evaluate_delta_reported():
    plan = ConstructionPlan(title="t", criteria=[
        AcceptanceCriterion(metric="height", target=2.0, tolerance=0.5)])
    report = plan.evaluate({"dimensions": [1, 1, 2.3]})
    assert report["results"][0]["delta"] == pytest.approx(0.3)
    assert report["passed"] is True