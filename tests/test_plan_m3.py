"""Tests for Milestone-3 plan extensions: severity tiers, reference-aware
components/stages, silhouette/landmark criteria (core.plan)."""

import pytest

from blender_artisan.core import plan as P


def good_plan():
    return P.ConstructionPlan(
        title="t",
        components=[P.PlanComponent(
            name="body", target_dimensions={"x": 1.0, "y": 1.0, "z": 2.0},
            references=["ref_front"], required_views=["front", "right"],
            silhouette_tolerance=0.8, landmark_targets=["top"])],
        stages=[P.PlanStage(name="build", operations=["mesh.loft"],
                            component="body")],
        criteria=[P.AcceptanceCriterion(metric="height", target=2.0,
                                        tolerance=0.01),
                  P.AcceptanceCriterion(metric="silhouette_iou", target=0.8,
                                        view="front", severity="mandatory"),
                  P.AcceptanceCriterion(metric="landmark_gap", target=0.05,
                                        landmark="top",
                                        severity="preference")])


def test_component_and_stage_fields_round_trip():
    pl = good_plan()
    pl.validate()
    d = P.ConstructionPlan.from_dict(pl.to_dict())
    assert d.components[0].references == ["ref_front"]
    assert d.components[0].required_views == ["front", "right"]
    assert d.stages[0].component == "body"
    assert d.criteria[1].severity == "mandatory"
    assert d.criteria[2].severity == "preference"


def test_invalid_component_fields_rejected():
    pl = good_plan()
    pl.components[0].required_views = ["diagonal"]
    with pytest.raises(P.PlanError):
        pl.validate()
    pl.components[0].required_views = ["front"]
    pl.components[0].silhouette_tolerance = 1.5
    with pytest.raises(P.PlanError):
        pl.validate()


def test_stage_unknown_component_rejected():
    pl = good_plan()
    pl.stages[0].component = "ghost"
    with pytest.raises(P.PlanError):
        pl.validate()


def test_silhouette_criterion_requires_view():
    pl = good_plan()
    pl.criteria[1].view = ""
    with pytest.raises(P.PlanError):
        pl.validate()


def test_landmark_gap_requires_landmark():
    pl = good_plan()
    pl.criteria[2].landmark = ""
    with pytest.raises(P.PlanError):
        pl.validate()


def test_invalid_severity_rejected():
    pl = good_plan()
    pl.criteria[0].severity = "urgent"
    with pytest.raises(P.PlanError):
        pl.validate()


def test_evaluate_reads_silhouette_and_landmark_measurements():
    pl = good_plan()
    measurements = {
        "dimensions": [1.0, 1.0, 2.0],
        "silhouettes": {"front": 0.9},
        "landmark_gaps": {"top": 0.01},
    }
    res = pl.evaluate(measurements)
    by_metric = {r["metric"]: r for r in res["results"]}
    assert by_metric["silhouette_iou"]["passed"]
    assert by_metric["landmark_gap"]["passed"]
    assert res["passed"]


def test_preference_failure_does_not_fail_plan():
    pl = good_plan()
    measurements = {
        "dimensions": [1.0, 1.0, 2.0],
        "silhouettes": {"front": 0.9},
        "landmark_gaps": {"top": 0.5},  # preference badly missed
    }
    res = pl.evaluate(measurements)
    assert res["passed"] is True
    assert res["n_passed"] == 2
    assert res["n_mandatory"] == 2


def test_mandatory_silhouette_failure_fails_plan():
    pl = good_plan()
    measurements = {
        "dimensions": [1.0, 1.0, 2.0],
        "silhouettes": {"front": 0.2},
    }
    res = pl.evaluate(measurements)
    assert res["passed"] is False
    # landmark_gap preference unmeasured -> reported, never passed
    assert res["n_unmeasured"] == 1


def test_unmeasured_mandatory_never_passes():
    pl = P.ConstructionPlan(
        title="t",
        criteria=[P.AcceptanceCriterion(metric="silhouette_iou", target=0.9,
                                        view="front")])
    res = pl.evaluate({})
    assert res["passed"] is False
    assert res["results"][0]["status"] == "unmeasured"


def test_legacy_plan_behavior_unchanged():
    pl = P.ConstructionPlan(
        title="legacy",
        criteria=[P.AcceptanceCriterion(metric="height", target=2.0,
                                        tolerance=0.0),
                  P.AcceptanceCriterion(metric="closed_manifold", target=True)])
    res = pl.evaluate({"dimensions": [1, 1, 2.0], "closed_manifold": True})
    assert res["passed"] is True
    assert res["n_mandatory"] == 2
    res = pl.evaluate({"dimensions": [1, 1, 1.0], "closed_manifold": True})
    assert res["passed"] is False