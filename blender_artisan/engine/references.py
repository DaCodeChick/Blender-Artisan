"""Reference-image metadata model — pure python.

A reference is *metadata*, not a binary: image files live on disk (source
path or a managed project-local copy) and only definitions persist in
project state. Large image binaries are never embedded in project.json.

Ownership model: a reference may point at a user-provided path
(`owned_copy=False`) or at a copy made into the project directory at
registration time (`owned_copy=True`, `managed_path` relative to the
project dir). Removal deletes a managed copy only when the project owns
it; user files are never touched.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

from .coords import VALID_PROJECTIONS, VALID_ROLES, validate_calibration

REFERENCE_SCHEMA_VERSION = 1


class ReferenceError(ValueError):
    pass


def _is_vec(v, n: int) -> bool:
    return (isinstance(v, (list, tuple)) and len(v) == n
            and all(isinstance(c, (int, float))
                    and not isinstance(c, bool) for c in v))


class ReferenceSpec:
    """One registered modeling reference (a single image + its semantics)."""

    __slots__ = ("id", "target_name", "role", "custom_role", "projection",
                 "source_path", "managed_path", "owned_copy",
                 "width_px", "height_px", "coordinate", "scale",
                 "calibration", "provenance", "notes", "acquisition",
                 "created_ts", "updated_ts")

    def __init__(self, id: str, target_name: str, role: str = "front",
                 custom_role: str = "", projection: str = "unknown",
                 source_path: str = "", managed_path: Optional[str] = None,
                 owned_copy: bool = False, width_px: int = 0,
                 height_px: int = 0, coordinate: Optional[dict] = None,
                 scale: Optional[dict] = None,
                 calibration: Optional[dict] = None,
                 provenance: str = "user", notes: str = "",
                 acquisition: Optional[dict] = None):
        self.id = id
        self.target_name = target_name
        self.role = role
        self.custom_role = custom_role
        self.projection = projection
        self.source_path = source_path
        self.managed_path = managed_path
        self.owned_copy = owned_copy
        self.width_px = int(width_px)
        self.height_px = int(height_px)
        self.coordinate = coordinate or {}
        self.scale = scale or {}
        self.calibration = calibration
        self.provenance = provenance
        self.notes = notes
        self.acquisition = acquisition  # M4 §8: source identity/hash metadata
        now = time.time()
        self.created_ts = now
        self.updated_ts = now

    # -- derived metadata ---------------------------------------------------

    @property
    def aspect(self) -> Optional[float]:
        if self.width_px > 0 and self.height_px > 0:
            return round(self.width_px / self.height_px, 6)
        return None

    def effective_path(self, project_dir: str) -> str:
        """Path the renderer/file checks should use, given the project dir."""
        if self.owned_copy and self.managed_path:
            return os.path.join(project_dir, self.managed_path)
        return self.source_path

    # -- serialization -------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "schema_version": REFERENCE_SCHEMA_VERSION,
            "id": self.id,
            "target_name": self.target_name,
            "role": self.role,
            "custom_role": self.custom_role,
            "projection": self.projection,
            "source_path": self.source_path,
            "managed_path": self.managed_path,
            "owned_copy": self.owned_copy,
            "width_px": self.width_px,
            "height_px": self.height_px,
            "aspect": self.aspect,
            "coordinate": dict(self.coordinate),
            "scale": dict(self.scale),
            "calibration": self.calibration,
            "provenance": self.provenance,
            "notes": self.notes,
            "acquisition": self.acquisition,
            "created_ts": self.created_ts,
            "updated_ts": self.updated_ts,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ReferenceSpec":
        spec = cls(
            id=d.get("id", ""),
            target_name=d.get("target_name", ""),
            role=d.get("role", "front"),
            custom_role=d.get("custom_role", ""),
            projection=d.get("projection", "unknown"),
            source_path=d.get("source_path", ""),
            managed_path=d.get("managed_path"),
            owned_copy=bool(d.get("owned_copy", False)),
            width_px=int(d.get("width_px", 0)),
            height_px=int(d.get("height_px", 0)),
            coordinate=dict(d.get("coordinate") or {}),
            scale=dict(d.get("scale") or {}),
            calibration=d.get("calibration"),
            provenance=d.get("provenance", "user"),
            notes=d.get("notes", ""),
            acquisition=d.get("acquisition"),
        )
        for attr in ("created_ts", "updated_ts"):
            if isinstance(d.get(attr), (int, float)):
                setattr(spec, attr, float(d[attr]))
        return spec


def validate_reference(d: dict) -> dict:
    """Structural validation of a reference definition. Returns the dict
    with defaults filled; raises ReferenceError with actionable messages."""
    out = dict(d)
    rid = out.get("id", "")
    if not isinstance(rid, str) or not rid.strip():
        raise ReferenceError("reference needs a non-empty id")
    target = out.get("target_name", "")
    if not isinstance(target, str) or not target.strip():
        raise ReferenceError(
            f"reference {rid!r}: target_name (object/component) required")
    role = out.get("role", "front")
    if role not in VALID_ROLES:
        raise ReferenceError(
            f"reference {rid!r}: role {role!r} invalid; expected one of "
            f"{list(VALID_ROLES)}")
    if role == "custom" and not str(out.get("custom_role", "")).strip():
        raise ReferenceError(f"reference {rid!r}: role=custom needs "
                             f"custom_role")
    projection = out.get("projection", "unknown")
    if projection not in VALID_PROJECTIONS:
        raise ReferenceError(
            f"reference {rid!r}: projection {projection!r} invalid; expected "
            f"one of {list(VALID_PROJECTIONS)}")
    calib = out.get("calibration")
    if calib is not None:
        if projection != "orthographic":
            if calib.get("projection", "unknown") == "orthographic":
                raise ReferenceError(
                    f"reference {rid!r}: projection is {projection!r} but "
                    f"calibration claims orthographic — perspective/unknown "
                    f"references must not carry orthographic calibration")
        else:
            calib = validate_calibration(calib)  # raises CalibrationError
            out["calibration"] = calib
    scale = out.get("scale") or {}
    kind = scale.get("kind")
    if kind not in (None, "known_dimension", "landmarks", "manual"):
        raise ReferenceError(
            f"reference {rid!r}: scale.kind {kind!r} invalid; expected "
            f"known_dimension | landmarks | manual")
    if kind == "known_dimension":
        if not isinstance(scale.get("world_length"), (int, float)) \
                or scale["world_length"] <= 0:
            raise ReferenceError(
                f"reference {rid!r}: scale.kind=known_dimension needs "
                f"positive world_length")
        if not isinstance(scale.get("pixel_length"), (int, float)) \
                or scale["pixel_length"] <= 0:
            raise ReferenceError(
                f"reference {rid!r}: scale.kind=known_dimension needs "
                f"positive pixel_length")
        axis = scale.get("axis", "x")
        if axis not in ("x", "y", "z"):
            raise ReferenceError(f"reference {rid!r}: scale axis must be "
                                 f"x/y/z")
    if kind == "landmarks" and not isinstance(scale.get("landmarks"), list):
        raise ReferenceError(
            f"reference {rid!r}: scale.kind=landmarks needs landmark names")
    coord = out.get("coordinate") or {}
    for key in ("forward_axis", "up_axis"):
        if coord.get(key) is not None and not _is_vec(coord[key], 3):
            raise ReferenceError(
                f"reference {rid!r}: coordinate.{key} must be 3 numbers")
    if out.get("width_px", 0) and int(out["width_px"]) < 0:
        raise ReferenceError(f"reference {rid!r}: width_px must be >= 0")
    if out.get("height_px", 0) and int(out["height_px"]) < 0:
        raise ReferenceError(f"reference {rid!r}: height_px must be >= 0")
    return out


class ReferenceStore:
    """id -> ReferenceSpec, with payload (de)serialization for persistence."""

    def __init__(self, items: Optional[List[dict]] = None):
        self.items: Dict[str, ReferenceSpec] = {}
        for d in items or []:
            spec = ReferenceSpec.from_dict(validate_reference(d))
            self.items[spec.id] = spec

    def get(self, rid: str) -> Optional[ReferenceSpec]:
        return self.items.get(rid)

    def list(self, target_name: Optional[str] = None) -> List[dict]:
        out = [s.to_dict() for s in self.items.values()]
        if target_name:
            out = [d for d in out if d["target_name"] == target_name]
        return out

    def add(self, d: dict) -> ReferenceSpec:
        v = validate_reference(d)
        spec = ReferenceSpec.from_dict(v)
        if spec.id in self.items:
            spec.created_ts = self.items[spec.id].created_ts
        spec.updated_ts = time.time()
        self.items[spec.id] = spec
        return spec

    def update_calibration(self, rid: str, calibration: Optional[dict]) -> dict:
        spec = self.items.get(rid)
        if spec is None:
            raise ReferenceError(f"unknown reference {rid!r}")
        if calibration is None:
            spec.calibration = None
        else:
            spec.calibration = validate_calibration(calibration)
        spec.updated_ts = time.time()
        return spec.to_dict()

    def remove(self, rid: str) -> Optional[dict]:
        spec = self.items.pop(rid, None)
        return spec.to_dict() if spec else None

    def to_payload(self) -> List[dict]:
        return [s.to_dict() for s in self.items.values()]

    @classmethod
    def from_payload(cls, payload) -> "ReferenceStore":
        if not isinstance(payload, list):
            return cls([])
        return cls(payload)