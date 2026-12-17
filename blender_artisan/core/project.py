"""Persistent project state — the authoritative record outside the LLM
context window.

Tracks objectives, scene inventory snapshots, object identities, operation
history, geometry revisions, evaluation results, errors, and checkpoints.
Stored as JSON on disk; the in-memory model is pure python and testable.

Blender-specific persistence (blend files for checkpoints) is injected via
a `blend_io` callback so this module stays bpy-free.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

PROJECT_SCHEMA_VERSION = 1


def _now() -> float:
    return time.time()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class OpRecord:
    operation: str
    params: dict
    ok: bool
    ts: float = field(default_factory=_now)
    error_code: Optional[str] = None
    revision: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "operation": self.operation,
            "params": self.params,
            "ok": self.ok,
            "ts": self.ts,
            "error_code": self.error_code,
            "revision": self.revision,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OpRecord":
        return cls(
            operation=d["operation"],
            params=d.get("params", {}),
            ok=bool(d.get("ok", False)),
            ts=float(d.get("ts", 0.0)),
            error_code=d.get("error_code"),
            revision=d.get("revision"),
        )


@dataclass
class ObjectIdentity:
    """Stable agent-facing identity for a scene object."""

    entity_id: str          # stable across revisions
    name: str               # current blender name
    object_type: str = "MESH"
    created_by: str = "user"  # "user" | "agent"
    created_revision: Optional[str] = None
    references: List[str] = field(default_factory=list)  # reference asset ids

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "object_type": self.object_type,
            "created_by": self.created_by,
            "created_revision": self.created_revision,
            "references": list(self.references),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectIdentity":
        return cls(
            entity_id=d["entity_id"],
            name=d.get("name", ""),
            object_type=d.get("object_type", "MESH"),
            created_by=d.get("created_by", "user"),
            created_revision=d.get("created_revision"),
            references=list(d.get("references", [])),
        )


class ProjectState:
    """Authoritative project database. Persisted to project.json."""

    def __init__(self, project_dir: str,
                 blend_io: Optional[Callable[[str, str], None]] = None):
        self.project_dir = project_dir
        self.blend_io = blend_io  # (blend_path, mode) -> None, provided by addon
        self.schema_version = PROJECT_SCHEMA_VERSION
        self.objective: str = ""
        self.constraints: List[str] = []
        self.objects: Dict[str, ObjectIdentity] = {}      # entity_id -> identity
        self.object_refs: Dict[str, str] = {}             # blender name -> entity_id
        self.history: List[OpRecord] = []
        self.revisions: List[dict] = []
        self.evaluations: List[dict] = []
        self.checkpoints: List[dict] = []
        self.current_revision: Optional[str] = None
        # current construction plan (core.plan.ConstructionPlan.to_dict()),
        # or None. Persisted so plans survive reload outside the transcript.
        self.plan: Optional[dict] = None
        # reference-image definitions (engine.references.ReferenceSpec dicts)
        # and landmark definitions (engine.landmarks dicts). Metadata only —
        # image binaries never live here; references store paths/managed copies.
        self.references: List[dict] = []
        self.landmarks: List[dict] = []
        # landmark constraints (engine.landmarks.validate_constraint dicts):
        # distance / alignment / symmetry relationships between landmarks
        self.landmark_constraints: List[dict] = []
        # last conversation snapshot for recovery after reopen/reload.
        # Messages only — never API keys or transport payloads.
        self.conversation: Optional[dict] = None
        self.path = os.path.join(project_dir, "project.json")

    # -- persistence -------------------------------------------------------

    def save(self) -> None:
        os.makedirs(self.project_dir, exist_ok=True)
        payload = {
            "schema_version": self.schema_version,
            "objective": self.objective,
            "constraints": self.constraints,
            "objects": [o.to_dict() for o in self.objects.values()],
            "object_refs": self.object_refs,
            "history": [h.to_dict() for h in self.history],
            "revisions": self.revisions,
            "evaluations": self.evaluations,
            "checkpoints": self.checkpoints,
            "current_revision": self.current_revision,
            "plan": self.plan,
            "references": self.references,
            "landmarks": self.landmarks,
            "landmark_constraints": self.landmark_constraints,
            "conversation": self.conversation,
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
        os.replace(tmp, self.path)

    @classmethod
    def load(cls, project_dir: str,
             blend_io: Optional[Callable[[str, str], None]] = None) -> "ProjectState":
        state = cls(project_dir, blend_io=blend_io)
        path = os.path.join(project_dir, "project.json")
        if not os.path.exists(path):
            return state
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        state.objective = payload.get("objective", "")
        state.constraints = payload.get("constraints", [])
        state.objects = {
            o["entity_id"]: ObjectIdentity.from_dict(o) for o in payload.get("objects", [])
        }
        state.object_refs = payload.get("object_refs", {})
        state.history = [OpRecord.from_dict(h) for h in payload.get("history", [])]
        state.revisions = payload.get("revisions", [])
        state.evaluations = payload.get("evaluations", [])
        state.checkpoints = payload.get("checkpoints", [])
        state.current_revision = payload.get("current_revision")
        plan = payload.get("plan")
        state.plan = plan if isinstance(plan, dict) else None
        refs = payload.get("references")
        state.references = refs if isinstance(refs, list) else []
        lms = payload.get("landmarks")
        state.landmarks = lms if isinstance(lms, list) else []
        lmc = payload.get("landmark_constraints")
        state.landmark_constraints = lmc if isinstance(lmc, list) else []
        conversation = payload.get("conversation")
        state.conversation = conversation if isinstance(conversation, dict) else None
        state.path = path
        return state

    # -- objectives ------------------------------------------------------------

    def set_objective(self, objective: str, constraints: Optional[List[str]] = None) -> None:
        self.objective = objective
        if constraints is not None:
            self.constraints = list(constraints)

    # -- object identities -------------------------------------------------------

    def register_object(self, name: str, object_type: str = "MESH",
                        created_by: str = "user",
                        references: Optional[List[str]] = None) -> ObjectIdentity:
        existing_name = self.object_refs.get(name)
        if existing_name and existing_name in self.objects:
            ident = self.objects[existing_name]
            ident.name = name
            ident.object_type = object_type
            return ident
        ident = ObjectIdentity(
            entity_id=_new_id("ent"),
            name=name,
            object_type=object_type,
            created_by=created_by,
            created_revision=self.current_revision,
            references=list(references or []),
        )
        self.objects[ident.entity_id] = ident
        self.object_refs[name] = ident.entity_id
        return ident

    def lookup(self, name: str) -> Optional[ObjectIdentity]:
        entity_id = self.object_refs.get(name)
        if entity_id:
            return self.objects.get(entity_id)
        # allow lookup by entity_id directly
        return self.objects.get(name)

    def forget_object(self, name: str) -> None:
        entity_id = self.object_refs.pop(name, None)
        if entity_id:
            self.objects.pop(entity_id, None)

    # -- history / revisions -------------------------------------------------------

    def record_op(self, record: OpRecord) -> None:
        self.history.append(record)
        # keep the on-disk file bounded; full log archived per revision
        if len(self.history) > 2000:
            self.history = self.history[-1500:]

    def new_revision(self, label: str, parent: Optional[str] = None) -> str:
        revision_id = _new_id("rev")
        self.revisions.append({
            "id": revision_id,
            "label": label,
            "parent": parent or self.current_revision,
            "ts": _now(),
            "history_len": len(self.history),
        })
        self.current_revision = revision_id
        return revision_id

    def record_evaluation(self, target: str, kind: str, summary: dict) -> dict:
        entry = {
            "id": _new_id("eval"),
            "target": target,
            "kind": kind,
            "summary": summary,
            "ts": _now(),
        }
        self.evaluations.append(entry)
        if len(self.evaluations) > 200:
            self.evaluations = self.evaluations[-150:]
        return entry

    # -- checkpoints ---------------------------------------------------------------

    def add_checkpoint(self, label: str, blend_path: str, note: str = "") -> dict:
        cp = {
            "id": _new_id("cp"),
            "label": label,
            "blend_path": blend_path,
            "note": note,
            "ts": _now(),
            "revision": self.current_revision,
        }
        self.checkpoints.append(cp)
        return cp

    def get_checkpoint(self, checkpoint_id: str) -> Optional[dict]:
        for cp in self.checkpoints:
            if cp["id"] == checkpoint_id:
                return cp
        return None

    def remove_checkpoint(self, checkpoint_id: str) -> bool:
        for i, cp in enumerate(self.checkpoints):
            if cp["id"] == checkpoint_id:
                del self.checkpoints[i]
                return True
        return False

    # -- conversation persistence --------------------------------------------

    def save_conversation(self, messages: List[dict], state: str = "",
                          extra: Optional[dict] = None) -> None:
        snapshot = {
            "messages": messages,
            "state": state,
            "saved_at": _now(),
        }
        if extra:
            snapshot.update(extra)
        self.conversation = snapshot

    def clear_conversation(self) -> None:
        self.conversation = None

    # -- summaries for agent context --------------------------------------------------

    def inventory_summary(self) -> dict:
        return {
            "objective": self.objective,
            "constraints": self.constraints,
            "objects": [o.to_dict() for o in self.objects.values()],
            "current_revision": self.current_revision,
            "revision_count": len(self.revisions),
            "checkpoint_count": len(self.checkpoints),
            "recent_ops": [
                h.to_dict() for h in self.history[-10:]
            ],
        }