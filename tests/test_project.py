"""Tests for persistent ProjectState."""

import json
import os

from blender_artisan.core.project import OpRecord, ProjectState


def test_roundtrip(tmp_path):
    state = ProjectState(str(tmp_path))
    state.set_objective("Sculpt a gargoyle", constraints=["bipedal", "wingspan 2m"])
    ident = state.register_object("Blob", created_by="agent")
    state.new_revision(label="created:Blob")
    state.record_op(OpRecord(operation="mesh.create_organic", params={"seed": 1}, ok=True,
                             revision=state.current_revision))
    cp = state.add_checkpoint("before edits", "/tmp/cp.blend")
    state.record_evaluation("Blob", "metrics", {"symmetry": 0.9})
    state.save()

    loaded = ProjectState.load(str(tmp_path))
    assert loaded.objective == "Sculpt a gargoyle"
    assert loaded.constraints == ["bipedal", "wingspan 2m"]
    assert loaded.lookup("Blob").entity_id == ident.entity_id
    assert len(loaded.history) == 1
    assert loaded.history[0].operation == "mesh.create_organic"
    assert loaded.current_revision == state.current_revision
    assert loaded.get_checkpoint(cp["id"])["label"] == "before edits"
    assert loaded.evaluations[0]["summary"]["symmetry"] == 0.9


def test_identity_stable_across_rename(tmp_path):
    state = ProjectState(str(tmp_path))
    a = state.register_object("Blob")
    # simulated rename: re-register under new name updates identity
    state.register_object("Blob_renamed")
    # original entity still present
    assert state.objects[a.entity_id].name == "Blob"
    state.forget_object("Blob")
    assert state.lookup("Blob") is None


def test_load_missing_file_is_empty(tmp_path):
    state = ProjectState.load(str(tmp_path))
    assert state.objective == ""
    assert state.objects == {}


def test_atomic_save_leaves_valid_json(tmp_path):
    state = ProjectState(str(tmp_path))
    state.set_objective("x")
    state.save()
    with open(state.path) as fh:
        json.load(fh)  # parses
    assert not os.path.exists(state.path + ".tmp")


def test_inventory_summary(tmp_path):
    state = ProjectState(str(tmp_path))
    state.register_object("Cube", created_by="user")
    summary = state.inventory_summary()
    assert summary["objects"][0]["name"] == "Cube"
    assert summary["objects"][0]["created_by"] == "user"