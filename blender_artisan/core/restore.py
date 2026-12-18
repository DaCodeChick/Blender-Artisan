"""Durable checkpoint-restore transaction records (M4.2).

A restore is a destructive scene transition. Its outcome must be observable
even when the process dies mid-transition: HTTP disconnects prove nothing,
and success must never be inferred from a broken pipe or auto-retried.

Each restore writes one small JSON record per transaction under
``<project_dir>/restores/`` with an explicit state machine:

    requested          record created; approval not yet granted
    awaiting_approval  destructive gate paused the request (transport)
    accepted           approval granted; transition not yet started
    transitioning      scene mutation is in progress
    verified           transition completed AND scene state verified
    failed             transition raised; scene state reported honestly
    cancelled          cancelled before execution began
    indeterminate      process died mid-transition; outcome unknown

Only ``verified``, ``failed``, ``cancelled`` and ``indeterminate`` are
terminal. On startup, non-terminal records are reconciled to
``indeterminate`` — never silently retried, never assumed successful.

Pure Python (no bpy): the scene transition itself lives in
``bridge.services.CheckpointService``; this module is the durable record.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

RESTORE_DIR_NAME = "restores"

STATE_REQUESTED = "requested"
STATE_AWAITING_APPROVAL = "awaiting_approval"
STATE_ACCEPTED = "accepted"
STATE_TRANSITIONING = "transitioning"
STATE_VERIFIED = "verified"
STATE_FAILED = "failed"
STATE_CANCELLED = "cancelled"
STATE_INDETERMINATE = "indeterminate"

ALL_STATES = (STATE_REQUESTED, STATE_AWAITING_APPROVAL, STATE_ACCEPTED,
              STATE_TRANSITIONING, STATE_VERIFIED, STATE_FAILED,
              STATE_CANCELLED, STATE_INDETERMINATE)

TERMINAL_STATES = (STATE_VERIFIED, STATE_FAILED, STATE_CANCELLED,
                   STATE_INDETERMINATE)

# records older than this are pruned when the store exceeds MAX_RECORDS
MAX_RECORDS = 64


def _now() -> float:
    return time.time()


def _new_id() -> str:
    return f"txn_{uuid.uuid4().hex[:12]}"


@dataclass
class RestoreTransaction:
    """One durable record of a checkpoint-restore attempt."""

    id: str
    checkpoint_id: str
    checkpoint_label: str
    blend_path: str
    project_dir: str
    state: str = STATE_REQUESTED
    created_ts: float = field(default_factory=_now)
    updated_ts: float = field(default_factory=_now)
    request_id: Optional[str] = None
    client: Optional[str] = None
    generation: Optional[str] = None       # backend process generation id
    emergency_checkpoint_id: Optional[str] = None  # pre-restore safety net
    before_manifest: Optional[dict] = None
    after_manifest: Optional[dict] = None
    error: Optional[dict] = None           # structured error when failed
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "checkpoint_id": self.checkpoint_id,
            "checkpoint_label": self.checkpoint_label,
            "blend_path": self.blend_path,
            "state": self.state,
            "created_ts": self.created_ts,
            "updated_ts": self.updated_ts,
            "request_id": self.request_id,
            "client": self.client,
            "generation": self.generation,
            "emergency_checkpoint_id": self.emergency_checkpoint_id,
            "before_manifest": self.before_manifest,
            "after_manifest": self.after_manifest,
            "error": self.error,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RestoreTransaction":
        return cls(
            id=d["id"],
            checkpoint_id=d.get("checkpoint_id", ""),
            checkpoint_label=d.get("checkpoint_label", ""),
            blend_path=d.get("blend_path", ""),
            project_dir="",  # set by the store that loaded it
            state=d.get("state", STATE_REQUESTED),
            created_ts=float(d.get("created_ts", 0.0)),
            updated_ts=float(d.get("updated_ts", 0.0)),
            request_id=d.get("request_id"),
            client=d.get("client"),
            generation=d.get("generation"),
            emergency_checkpoint_id=d.get("emergency_checkpoint_id"),
            before_manifest=d.get("before_manifest"),
            after_manifest=d.get("after_manifest"),
            error=d.get("error"),
            note=d.get("note", ""),
        )

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL_STATES


class RestoreStore:
    """File-backed transaction store: one JSON file per transaction."""

    def __init__(self, project_dir: str):
        self.project_dir = project_dir
        self.dir = os.path.join(project_dir, RESTORE_DIR_NAME)

    # -- persistence ---------------------------------------------------------

    def _path(self, txn_id: str) -> str:
        return os.path.join(self.dir, f"{txn_id}.json")

    def save(self, txn: RestoreTransaction) -> None:
        os.makedirs(self.dir, exist_ok=True)
        txn.updated_ts = _now()
        payload = txn.to_dict()
        tmp = self._path(txn.id) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
        os.replace(tmp, self._path(txn.id))
        self._prune()

    def load(self, txn_id: str) -> Optional[RestoreTransaction]:
        path = self._path(txn_id)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as fh:
            txn = RestoreTransaction.from_dict(json.load(fh))
        txn.project_dir = self.project_dir
        return txn

    def all(self) -> List[RestoreTransaction]:
        out: List[RestoreTransaction] = []
        if not os.path.isdir(self.dir):
            return out
        for name in sorted(os.listdir(self.dir)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.dir, name), "r",
                          encoding="utf-8") as fh:
                    txn = RestoreTransaction.from_dict(json.load(fh))
                txn.project_dir = self.project_dir
                out.append(txn)
            except (OSError, ValueError, KeyError):
                continue  # corrupt record: skip, never crash reconciliation
        out.sort(key=lambda t: t.created_ts)
        return out

    def recent(self, limit: int = 16) -> List[RestoreTransaction]:
        return self.all()[-limit:]

    def _prune(self) -> None:
        records = self.all()
        while len(records) > MAX_RECORDS:
            oldest = records.pop(0)
            try:
                os.remove(self._path(oldest.id))
            except OSError:
                pass

    # -- lifecycle -------------------------------------------------------------

    def create(self, checkpoint_id: str, checkpoint_label: str,
               blend_path: str, request_id: Optional[str] = None,
               client: Optional[str] = None,
               generation: Optional[str] = None) -> RestoreTransaction:
        txn = RestoreTransaction(
            id=_new_id(), checkpoint_id=checkpoint_id,
            checkpoint_label=checkpoint_label, blend_path=blend_path,
            project_dir=self.project_dir, state=STATE_REQUESTED,
            request_id=request_id, client=client, generation=generation)
        self.save(txn)
        return txn

    def set_state(self, txn: RestoreTransaction, state: str,
                  note: str = "") -> RestoreTransaction:
        if state not in ALL_STATES:
            raise ValueError(f"unknown restore state {state!r}")
        txn.state = state
        if note:
            txn.note = note
        self.save(txn)
        return txn

    def reconcile_interrupted(self) -> List[RestoreTransaction]:
        """Mark non-terminal records indeterminate (process died mid-flight).

        Never retries, never assumes success. Returns the reconciled records.
        """
        reconciled: List[RestoreTransaction] = []
        for txn in self.all():
            if txn.terminal:
                continue
            txn.state = STATE_INDETERMINATE
            txn.note = ("process restarted while this restore was "
                        "non-terminal; scene outcome is unknown and was "
                        "NOT retried — inspect the scene or restore from "
                        "the emergency checkpoint")
            self.save(txn)
            reconciled.append(txn)
        return reconciled

    # -- queries ----------------------------------------------------------------

    def status(self, transaction_id: Optional[str] = None) -> dict:
        if transaction_id:
            txn = self.load(transaction_id)
            if txn is None:
                return {"found": False, "transaction_id": transaction_id}
            return {"found": True, "transaction": txn.to_dict()}
        records = self.all()
        return {"found": True, "transactions": [t.to_dict() for t in records],
                "counts": {s: sum(1 for t in records if t.state == s)
                           for s in ALL_STATES}}