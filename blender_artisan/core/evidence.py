"""Reference-to-geometry evidence contract (M5 Stage A).

A modeling task must distinguish five classes of information:

  observed        directly available from a reference or verified
                  measurement (e.g. a dimension read off a calibrated view)
  user_specified  supplied by the task: dimensions, proportions,
                  construction instructions, symmetry, intended shape
  derived         computed from calibrated views or geometric constraints
  assumed         plausible but unverified choices
  unknown         details the supplied evidence cannot establish

Hard rule (M5 A1): assumptions are never silently promoted into
observations. Promotion is an explicit, recorded operation that keeps the
provenance history; promoting to ``observed`` requires an evidence
reference (a measurement id, landmark, or calibration fact that justifies
it).

Pure Python: no bpy. The project state stores these records as plain dicts
(``ProjectState.measurements``); this module owns validation and promotion
semantics so no caller can fake a class.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

EVIDENCE_CLASSES = ("observed", "user_specified", "derived", "assumed",
                    "unknown")

# classes that may never be silently downgraded to "unknown" by callers —
# only by explicit replacement with a recorded reason
_OBSERVABLE = ("observed", "user_specified", "derived")


class EvidenceError(ValueError):
    """Invalid evidence record or illegal promotion."""


def validate_measurement(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a measurement record; returns it unchanged or raises."""
    if not isinstance(record, dict):
        raise EvidenceError("measurement must be an object")
    for key in ("name", "value", "provenance", "source"):
        if key not in record or record[key] in (None, ""):
            raise EvidenceError(f"measurement missing required field {key!r}")
    if record["provenance"] not in EVIDENCE_CLASSES:
        raise EvidenceError(
            f"provenance {record['provenance']!r} not in {EVIDENCE_CLASSES}")
    value = record["value"]
    if not isinstance(value, (int, float, str, bool, list)):
        raise EvidenceError("value must be a scalar, string, or list")
    if isinstance(value, list) and not all(
            isinstance(v, (int, float)) for v in value):
        raise EvidenceError("list values must be numeric")
    record.setdefault("frame", "world")
    record.setdefault("units", "blender world units")
    record.setdefault("tolerance", None)
    record.setdefault("provenance_history", [])
    return record


def add_measurement(project, record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and append a measurement to the project state."""
    validate_measurement(record)
    record = dict(record)
    record.setdefault("ts", time.time())
    project.measurements.append(record)
    project.save()
    return record


def promote_measurement(project, name: str, new_class: str, reason: str,
                        evidence_ref: Optional[str] = None) -> Dict[str, Any]:
    """Explicitly re-classify a measurement, keeping full history.

    Raises EvidenceError when:
      - the measurement does not exist,
      - the target class is invalid,
      - promoting to ``observed`` without an evidence reference (an
        assumption may never become an observation on a whim),
      - the reason is empty (every promotion must be justified).
    """
    if new_class not in EVIDENCE_CLASSES:
        raise EvidenceError(f"invalid class {new_class!r}")
    if not reason or not reason.strip():
        raise EvidenceError("promotion requires a non-empty reason")
    record = None
    for m in project.measurements:
        if m.get("name") == name:
            record = m
            break
    if record is None:
        raise EvidenceError(f"no measurement named {name!r}")
    if new_class == "observed" and not evidence_ref:
        raise EvidenceError(
            "promoting to 'observed' requires evidence_ref (the measurement "
            "id, landmark, or calibration fact that justifies it)")
    history = record.setdefault("provenance_history", [])
    history.append({"from": record["provenance"], "to": new_class,
                    "reason": reason, "evidence_ref": evidence_ref,
                    "ts": time.time()})
    record["provenance"] = new_class
    if evidence_ref:
        record["evidence_ref"] = evidence_ref
    project.save()
    return record


def classify_summary(project) -> Dict[str, int]:
    """Counts per evidence class — the observable record of what is known,
    specified, derived, assumed, or unknown for the current task."""
    counts = {c: 0 for c in EVIDENCE_CLASSES}
    for m in project.measurements:
        cls = m.get("provenance")
        if cls in counts:
            counts[cls] += 1
    return counts