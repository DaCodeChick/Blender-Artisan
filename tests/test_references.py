"""Tests for pure reference metadata model (engine.references)."""

import pytest

from blender_artisan.engine import references


def base_ref(**kw):
    d = {"id": "ref1", "target_name": "Target", "role": "front",
         "projection": "orthographic", "source_path": "/tmp/x.png",
         "width_px": 100, "height_px": 200}
    d.update(kw)
    return d


def test_validate_rejects_bad_fields():
    with pytest.raises(references.ReferenceError):
        references.validate_reference({"target_name": "T"})
    with pytest.raises(references.ReferenceError):
        references.validate_reference(base_ref(id=""))
    with pytest.raises(references.ReferenceError):
        references.validate_reference(base_ref(target_name=""))
    with pytest.raises(references.ReferenceError):
        references.validate_reference(base_ref(role="diagonal"))
    with pytest.raises(references.ReferenceError):
        references.validate_reference(base_ref(role="custom"))
    with pytest.raises(references.ReferenceError):
        references.validate_reference(base_ref(projection="equirect"))
    with pytest.raises(references.ReferenceError):
        references.validate_reference(base_ref(scale={"kind": "vibes"}))
    with pytest.raises(references.ReferenceError):
        references.validate_reference(
            base_ref(scale={"kind": "known_dimension", "world_length": 1.0}))


def test_perspective_reference_cannot_carry_ortho_calibration():
    ortho_calib = {"projection": "orthographic", "u_axis": [1, 0, 0],
                   "d_axis": [0, 0, -1], "origin_world": [0, 0, 0],
                   "origin_px": [0, 0], "world_per_pixel": 0.1}
    with pytest.raises(references.ReferenceError):
        references.validate_reference(
            base_ref(projection="perspective", calibration=ortho_calib))


def test_store_round_trip():
    store = references.ReferenceStore()
    spec = store.add(base_ref())
    assert spec.aspect == 0.5
    payload = store.to_payload()
    store2 = references.ReferenceStore.from_payload(payload)
    got = store2.get("ref1")
    assert got is not None and got.target_name == "Target"
    assert got.aspect == 0.5


def test_store_update_preserves_created_ts():
    store = references.ReferenceStore()
    spec = store.add(base_ref())
    created = spec.created_ts
    store.update_calibration("ref1", {"projection": "orthographic",
                                      "u_axis": [1, 0, 0],
                                      "d_axis": [0, 0, -1],
                                      "origin_world": [0, 0, 0],
                                      "origin_px": [0, 0],
                                      "world_per_pixel": 0.2})
    assert store.get("ref1").created_ts == created
    assert store.get("ref1").calibration["world_per_pixel"] == 0.2
    with pytest.raises(references.ReferenceError):
        store.update_calibration("nope", None)


def test_store_remove_and_list_filter():
    store = references.ReferenceStore()
    store.add(base_ref())
    store.add(base_ref(id="ref2", target_name="Other", role="right"))
    assert len(store.list()) == 2
    assert len(store.list(target_name="Target")) == 1
    removed = store.remove("ref1")
    assert removed["id"] == "ref1"
    assert store.get("ref1") is None
    assert store.remove("ref1") is None


def test_effective_path_ownership():
    store = references.ReferenceStore()
    spec = store.add(base_ref(owned_copy=True, managed_path="references/a.png"))
    assert spec.effective_path("/proj") == "/proj/references/a.png"
    spec2 = store.add(base_ref(id="ref2"))
    assert spec2.effective_path("/proj") == "/tmp/x.png"