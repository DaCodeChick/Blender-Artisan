"""Pure-python tests for the durable restore transaction store (M4.2).

No bpy: RestoreStore is the persistence/reconciliation layer only; the scene
transition itself is covered by the headless and GUI Blender suites.
"""

import os

import pytest

from blender_artisan.core.restore import (
    STATE_ACCEPTED,
    STATE_FAILED,
    STATE_INDETERMINATE,
    STATE_REQUESTED,
    STATE_TRANSITIONING,
    STATE_VERIFIED,
    RestoreStore,
)


@pytest.fixture()
def store(tmp_path):
    return RestoreStore(str(tmp_path))


def test_create_persists_request_state(store):
    txn = store.create("cp_1", "base", "/tmp/x/cp_1.blend",
                       request_id="r1", client="pi", generation="gen1")
    assert txn.state == STATE_REQUESTED
    loaded = store.load(txn.id)
    assert loaded is not None
    assert loaded.checkpoint_id == "cp_1"
    assert loaded.request_id == "r1"
    assert loaded.generation == "gen1"
    assert not loaded.terminal


def test_lifecycle_transitions(store):
    txn = store.create("cp_1", "base", "/tmp/x/cp_1.blend")
    for state in (STATE_ACCEPTED, STATE_TRANSITIONING, STATE_VERIFIED):
        store.set_state(txn, state)
        assert store.load(txn.id).state == state
    assert store.load(txn.id).terminal


def test_unknown_state_rejected(store):
    txn = store.create("cp_1", "base", "/tmp/x/cp_1.blend")
    with pytest.raises(ValueError):
        store.set_state(txn, "boom")


def test_reconcile_marks_non_terminal_indeterminate(store):
    a = store.create("cp_a", "a", "/x.blend")
    b = store.create("cp_b", "b", "/y.blend")
    store.set_state(b, STATE_TRANSITIONING)
    c = store.create("cp_c", "c", "/z.blend")
    store.set_state(c, STATE_VERIFIED)
    reconciled = store.reconcile_interrupted()
    ids = {t.id for t in reconciled}
    assert ids == {a.id, b.id}
    assert store.load(a.id).state == STATE_INDETERMINATE
    assert store.load(b.id).state == STATE_INDETERMINATE
    assert "NOT retried" in store.load(a.id).note
    # terminal records are untouched
    assert store.load(c.id).state == STATE_VERIFIED


def test_reconcile_is_idempotent(store):
    txn = store.create("cp_1", "a", "/x.blend")
    store.reconcile_interrupted()
    assert store.reconcile_interrupted() == []
    assert store.load(txn.id).state == STATE_INDETERMINATE


def test_failed_is_terminal_and_kept(store):
    txn = store.create("cp_1", "a", "/x.blend")
    store.set_state(txn, STATE_FAILED, note="verification failed")
    assert txn.terminal
    assert store.reconcile_interrupted() == []
    assert store.load(txn.id).state == STATE_FAILED


def test_records_survive_reload(tmp_path):
    s1 = RestoreStore(str(tmp_path))
    txn = s1.create("cp_1", "label", "/x.blend", client="pi")
    s2 = RestoreStore(str(tmp_path))
    loaded = s2.load(txn.id)
    assert loaded.client == "pi"
    assert loaded.checkpoint_label == "label"


def test_status_queries(store):
    txn = store.create("cp_1", "a", "/x.blend")
    one = store.status(txn.id)
    assert one["found"] and one["transaction"]["id"] == txn.id
    missing = store.status("txn_nope")
    assert missing["found"] is False
    everything = store.status()
    assert everything["transactions"][0]["id"] == txn.id
    assert everything["counts"][STATE_REQUESTED] == 1


def test_corrupt_record_skipped_not_fatal(store, tmp_path):
    txn = store.create("cp_1", "a", "/x.blend")
    with open(os.path.join(store.dir, f"{txn.id}.json"), "w") as fh:
        fh.write("{not json")
    other = store.create("cp_2", "b", "/y.blend")
    records = store.all()
    assert [t.id for t in records] == [other.id]
    # reconciliation still works around the corrupt file
    store.reconcile_interrupted()
    assert store.load(other.id).state == STATE_INDETERMINATE


def test_prune_bounds_record_count(store):
    from blender_artisan.core import restore as mod
    ids = []
    for i in range(mod.MAX_RECORDS + 10):
        txn = store.create(f"cp_{i}", "a", "/x.blend")
        ids.append(txn.id)
        store.set_state(txn, STATE_VERIFIED)
    assert len(store.all()) <= mod.MAX_RECORDS
    # oldest pruned first
    assert store.load(ids[0]) is None
    assert store.load(ids[-1]) is not None