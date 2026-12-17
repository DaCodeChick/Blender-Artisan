"""Named geometric landmarks and constraints — pure python.

Landmarks are generic geometric concepts (extrema, corners, joints,
feature centers, attachment points), never hardcoded anatomical
assumptions. Three provenance classes are kept strictly apart:

  user      provided by a human/agent as ground truth for this project
  measured  derived deterministically from data (geometry extrema, image
            analysis with explicit evidence)
  inferred  model/vision guesses — reported with their uncertainty and
            NEVER presented as verified ground truth

Constraints (distance / alignment / symmetry) evaluate against landmark
world positions; anything missing is reported `unmeasured` and never
passes. Constraints referencing `inferred` landmarks carry a provenance
warning in their result.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

PROVENANCES = ("user", "measured", "inferred")
SEVERITIES = ("mandatory", "preference", "informational")
CONSTRAINT_KINDS = ("distance", "alignment", "symmetry")
AXES = ("x", "y", "z")

_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


class LandmarkError(ValueError):
    pass


def _is_vec(v, n: int) -> bool:
    return (isinstance(v, (list, tuple)) and len(v) == n
            and all(isinstance(c, (int, float))
                    and not isinstance(c, bool) for c in v))


def validate_landmark(d: dict) -> dict:
    out = dict(d)
    name = out.get("name", "")
    if not isinstance(name, str) or not name.strip():
        raise LandmarkError("landmark needs a non-empty name")
    out["name"] = name
    prov = out.get("provenance", "user")
    if prov not in PROVENANCES:
        raise LandmarkError(
            f"landmark {name!r}: provenance {prov!r} invalid; expected one "
            f"of {list(PROVENANCES)}")
    conf = out.get("confidence", 1.0)
    if not isinstance(conf, (int, float)) or not 0.0 <= conf <= 1.0:
        raise LandmarkError(f"landmark {name!r}: confidence must be 0..1")
    world = out.get("world")
    if world is not None and not _is_vec(world, 3):
        raise LandmarkError(f"landmark {name!r}: world must be 3 numbers")
    ref_points = out.get("ref_points") or {}
    if not isinstance(ref_points, dict):
        raise LandmarkError(f"landmark {name!r}: ref_points must be an "
                            f"object ref_id -> [u, v]")
    for rid, uv in ref_points.items():
        if not _is_vec(uv, 2):
            raise LandmarkError(
                f"landmark {name!r}: ref_points[{rid!r}] must be [u, v]")
    tol = out.get("tolerance", 0.05)
    if not isinstance(tol, (int, float)) or tol < 0:
        raise LandmarkError(f"landmark {name!r}: tolerance must be >= 0")
    prio = out.get("priority", "mandatory")
    if prio not in SEVERITIES:
        raise LandmarkError(
            f"landmark {name!r}: priority {prio!r} invalid; expected one of "
            f"{list(SEVERITIES)}")
    sym = out.get("symmetry_with")
    if sym is not None and (not isinstance(sym, str) or not sym.strip()):
        raise LandmarkError(f"landmark {name!r}: symmetry_with must be a "
                            f"non-empty name or null")
    rel = out.get("relative_to")
    if rel is not None:
        if not isinstance(rel, dict) or not _is_vec(rel.get("offset"), 3) \
                or not isinstance(rel.get("component"), str):
            raise LandmarkError(
                f"landmark {name!r}: relative_to needs component + offset[3]")
    out["provenance"] = prov
    out["confidence"] = float(conf)
    out["tolerance"] = float(tol)
    out["priority"] = prio
    out["visible"] = bool(out.get("visible", True))
    out["occluded_by"] = str(out.get("occluded_by", "") or "")
    return out


def validate_constraint(d: dict) -> dict:
    out = dict(d)
    kind = out.get("kind")
    if kind not in CONSTRAINT_KINDS:
        raise LandmarkError(f"constraint kind {kind!r} invalid; expected one "
                            f"of {list(CONSTRAINT_KINDS)}")
    a = out.get("a", "")
    b = out.get("b", "")
    if not isinstance(a, str) or not a.strip():
        raise LandmarkError("constraint needs landmark 'a'")
    if kind != "alignment" and (not isinstance(b, str) or not b.strip()):
        raise LandmarkError(f"{kind} constraints need landmark 'b'")
    if kind == "alignment":
        axis = out.get("axis")
        if axis not in AXES:
            raise LandmarkError(
                f"alignment constraints need axis x/y/z, got {axis!r}")
    if kind == "symmetry":
        axis = out.get("axis")
        if axis not in AXES:
            raise LandmarkError(
                f"symmetry constraints need axis x/y/z, got {axis!r}")
    sev = out.get("severity", "mandatory")
    if sev not in SEVERITIES:
        raise LandmarkError(
            f"constraint severity {sev!r} invalid; expected one of "
            f"{list(SEVERITIES)}")
    tol = out.get("tolerance", 0.05)
    if not isinstance(tol, (int, float)) or tol < 0:
        raise LandmarkError("constraint tolerance must be >= 0")
    target = out.get("target")
    if kind == "distance":
        if not isinstance(target, (int, float)) or isinstance(target, bool) \
                or target < 0:
            raise LandmarkError(
                "distance constraints need a non-negative numeric target")
    out["kind"] = kind
    out["severity"] = sev
    out["tolerance"] = float(tol)
    return out


def validate_landmark_set(items: List[dict]) -> List[dict]:
    seen = set()
    out = []
    for d in items:
        v = validate_landmark(d)
        if v["name"] in seen:
            raise LandmarkError(f"duplicate landmark name {v['name']!r}")
        seen.add(v["name"])
        out.append(v)
    return out


def _world_of(landmarks: Dict[str, dict], name: str,
              overrides: Optional[Dict[str, List[float]]]):
    if overrides is not None and name in overrides:
        w = overrides[name]
        if w is None:
            # caller explicitly marked this position unavailable (e.g. a
            # stale user landmark); constraints must not fall back to the
            # stored world and silently pass
            return None
        if not _is_vec(w, 3):
            raise LandmarkError(f"override for {name!r} must be 3 numbers")
        return [float(c) for c in w]
    lm = landmarks.get(name)
    if lm is None:
        return None
    w = lm.get("world")
    return [float(c) for c in w] if w else None


def evaluate_constraints(landmarks: List[dict],
                         constraints: List[dict],
                         overrides: Optional[Dict[str, List[float]]] = None,
                         ) -> List[dict]:
    """Evaluate landmark constraints against world positions.

    `overrides` supplies measured world positions (e.g. deterministically
    measured from geometry) keyed by landmark name; they take precedence
    over stored positions. Missing positions produce `unmeasured` results
    that never pass.
    """
    by_name = {}
    for d in landmarks:
        v = validate_landmark(d)
        by_name[v["name"]] = v
    results = []
    for c in constraints:
        cv = validate_constraint(c)
        kind = cv["kind"]
        entry: Dict[str, Any] = {
            "kind": kind, "a": cv["a"], "b": cv.get("b"),
            "severity": cv["severity"], "tolerance": cv["tolerance"],
        }
        for nm in (cv["a"], cv.get("b")):
            lm = by_name.get(nm)
            if lm and lm["provenance"] == "inferred":
                entry["provenance_warning"] = (
                    f"landmark {nm!r} is inferred, not verified ground truth")
        wa = _world_of(by_name, cv["a"], overrides)
        wb = _world_of(by_name, cv.get("b", ""), overrides) if cv.get("b") \
            else None
        if kind == "distance":
            if wa is None or wb is None:
                entry["status"] = "unmeasured"
                entry["passed"] = False
                entry["detail"] = "missing world position for distance"
            else:
                dist = math.dist(wa, wb)
                delta = dist - float(cv["target"])
                entry["status"] = "measured"
                entry["measured"] = round(dist, 6)
                entry["delta"] = round(delta, 6)
                entry["passed"] = abs(delta) <= cv["tolerance"] + 1e-9
                entry["detail"] = None if entry["passed"] else \
                    f"distance {dist:.6f} vs target {cv['target']} " \
                    f"(tolerance {cv['tolerance']})"
        elif kind == "alignment":
            idx = _AXIS_INDEX[cv["axis"]]
            if wa is None:
                entry["status"] = "unmeasured"
                entry["passed"] = False
                entry["detail"] = "missing world position"
            else:
                entry["status"] = "measured"
                entry["measured"] = round(wa[idx], 6)
                entry["target"] = float(cv.get("target", 0.0))
                delta = wa[idx] - float(cv.get("target", 0.0))
                entry["delta"] = round(delta, 6)
                entry["passed"] = abs(delta) <= cv["tolerance"] + 1e-9
                entry["detail"] = None if entry["passed"] else \
                    f"{cv['axis']}={wa[idx]:.6f} vs target " \
                    f"{cv.get('target', 0.0)}"
        else:  # symmetry
            if wa is None or wb is None:
                entry["status"] = "unmeasured"
                entry["passed"] = False
                entry["detail"] = "missing world position for symmetry"
            else:
                idx = _AXIS_INDEX[cv["axis"]]
                mirrored = list(wa)
                mirrored[idx] = -mirrored[idx]
                gap = math.dist(mirrored, wb)
                entry["status"] = "measured"
                entry["measured"] = round(gap, 6)
                entry["passed"] = gap <= cv["tolerance"] + 1e-9
                entry["detail"] = None if entry["passed"] else \
                    f"mirrored {cv['a']} is {gap:.6f} from {cv['b']}"
        entry["description"] = c.get("description", "")
        results.append(entry)
    return results

