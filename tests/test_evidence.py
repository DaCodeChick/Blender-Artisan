"""Pure tests for the M5 Stage A evidence contract."""

import pytest

from blender_artisan.core.evidence import (
    EVIDENCE_CLASSES,
    EvidenceError,
    add_measurement,
    classify_summary,
    promote_measurement,
    validate_measurement,
)
from blender_artisan.core.project import ProjectState


@pytest.fixture()
def project(tmp_path):
    return ProjectState.load(str(tmp_path))


def test_classes_exist():
    assert EVIDENCE_CLASSES == ("observed", "user_specified", "derived",
                                "assumed", "unknown")


def test_validate_requires_fields():
    with pytest.raises(EvidenceError):
        validate_measurement({"name": "x"})
    with pytest.raises(EvidenceError):
        validate_measurement({"name": "x", "value": 1.0,
                              "provenance": "guessed", "source": "s"})


def test_validate_rejects_non_numeric_lists():
    with pytest.raises(EvidenceError):
        validate_measurement({"name": "x", "value": ["a"],
                              "provenance": "derived", "source": "s"})


def test_add_and_persist(project):
    rec = add_measurement(project, {
        "name": "housing.height", "value": 1.4,
        "provenance": "user_specified", "source": "task fixture"})
    assert rec["frame"] == "world"  # defaults applied
    reloaded = ProjectState.load(project.project_dir)
    assert reloaded.measurements[0]["name"] == "housing.height"
    assert classify_summary(reloaded)["user_specified"] == 1


def test_promotion_keeps_history(project):
    add_measurement(project, {
        "name": "m", "value": 1.0, "provenance": "assumed",
        "source": "guess"})
    promote_measurement(project, "m", "derived", "computed from calibrated "
                       "front view", evidence_ref="calib:front")
    rec = project.measurements[0]
    assert rec["provenance"] == "derived"
    hist = rec["provenance_history"]
    assert len(hist) == 1
    assert hist[0]["from"] == "assumed" and hist[0]["to"] == "derived"
    assert hist[0]["evidence_ref"] == "calib:front"


def test_observed_promotion_requires_evidence_ref(project):
    add_measurement(project, {
        "name": "m", "value": 1.0, "provenance": "assumed",
        "source": "guess"})
    with pytest.raises(EvidenceError):
        promote_measurement(project, "m", "observed", "trust me")
    # with a reference it succeeds
    promote_measurement(project, "m", "observed",
                        "measured off the calibrated render",
                        evidence_ref="measurement:landmark:x")
    assert project.measurements[0]["provenance"] == "observed"


def test_promotion_requires_reason(project):
    add_measurement(project, {
        "name": "m", "value": 1.0, "provenance": "assumed",
        "source": "guess"})
    with pytest.raises(EvidenceError):
        promote_measurement(project, "m", "derived", "")
    with pytest.raises(EvidenceError):
        promote_measurement(project, "missing", "derived", "why")
    with pytest.raises(EvidenceError):
        promote_measurement(project, "m", "fabricated", "why")


def test_legacy_project_without_measurements_loads(tmp_path):
    import json
    import os
    p = ProjectState.load(str(tmp_path))
    p.save()
    # strip the key to simulate a legacy file
    path = os.path.join(str(tmp_path), "project.json")
    data = json.load(open(path))
    del data["measurements"]
    json.dump(data, open(path, "w"))
    reloaded = ProjectState.load(str(tmp_path))
    assert reloaded.measurements == []


def test_classification_never_silent(project):
    """An assumption stays an assumption until explicitly promoted."""
    add_measurement(project, {
        "name": "clearance", "value": 0.05, "provenance": "assumed",
        "source": "plausible gap"})
    assert classify_summary(project)["assumed"] == 1
    assert classify_summary(project)["observed"] == 0
    # a second load must not reclassify anything
    reloaded = ProjectState.load(project.project_dir)
    assert reloaded.measurements[0]["provenance"] == "assumed"