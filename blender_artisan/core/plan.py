"""Construction plans — pure python.

A plan is reusable geometric construction knowledge stored *outside* the
LLM transcript: named components with intended spatial relationships,
dimensional targets, symmetry requirements, ordered construction stages
with dependencies, and measurable acceptance criteria.

Plans are validated before storage, persisted in project state, and checked
against *measured* geometry (mesh.measure / mesh.symmetry / mesh.topology
outputs) — never against subjective claims. A criterion that cannot be
measured is reported as `unmeasured`, never silently passed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

PLAN_SCHEMA_VERSION = 1

# metrics understood by evaluate_plan, mapped from measurement dicts
NUMERIC_METRICS = (
    "dimension_x", "dimension_y", "dimension_z",
    "height", "width", "depth",
    "volume", "surface_area", "symmetry_score",
    "vertex_count", "face_count", "components",
)
BOOL_METRICS = ("closed_manifold",)
ALL_METRICS = NUMERIC_METRICS + BOOL_METRICS


class PlanError(ValueError):
    """Plan structure failed validation."""


@dataclass
class PlanComponent:
    """A named part of the intended shape with its spatial intent."""
    name: str
    role: str = ""
    # intended world-space size of this component, e.g. {"x": 1.2, "y": 1.0, "z": 1.4}
    target_dimensions: Dict[str, float] = field(default_factory=dict)
    # intended center, e.g. [0.0, 0.0, 1.2]
    position: Optional[List[float]] = None
    symmetry: str = ""  # "" | "x" | "y" | "z" — bilateral symmetry requirement
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "role": self.role,
            "target_dimensions": dict(self.target_dimensions),
            "position": list(self.position) if self.position else None,
            "symmetry": self.symmetry,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PlanComponent":
        return cls(
            name=d.get("name", ""),
            role=d.get("role", ""),
            target_dimensions={k: float(v) for k, v in
                               (d.get("target_dimensions") or {}).items()},
            position=list(d["position"]) if d.get("position") else None,
            symmetry=d.get("symmetry", ""),
            notes=d.get("notes", ""),
        )


@dataclass
class PlanStage:
    """One construction stage: operations to run, in order, after deps."""
    name: str
    operations: List[str] = field(default_factory=list)
    depends_on: List[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "operations": list(self.operations),
                "depends_on": list(self.depends_on), "note": self.note}

    @classmethod
    def from_dict(cls, d: dict) -> "PlanStage":
        return cls(
            name=d.get("name", ""),
            operations=list(d.get("operations") or []),
            depends_on=list(d.get("depends_on") or []),
            note=d.get("note", ""),
        )


@dataclass
class AcceptanceCriterion:
    """A measurable acceptance target.

    metric   one of ALL_METRICS
    target   number (numeric metrics) or bool (closed_manifold)
    tolerance absolute tolerance for numeric metrics (default 0.0 -> strict)
    """
    metric: str
    target: Any
    tolerance: float = 0.0
    description: str = ""

    def to_dict(self) -> dict:
        return {"metric": self.metric, "target": self.target,
                "tolerance": self.tolerance, "description": self.description}

    @classmethod
    def from_dict(cls, d: dict) -> "AcceptanceCriterion":
        return cls(
            metric=d.get("metric", ""),
            target=d.get("target"),
            tolerance=float(d.get("tolerance", 0.0)),
            description=d.get("description", ""),
        )


@dataclass
class ConstructionPlan:
    title: str = ""
    components: List[PlanComponent] = field(default_factory=list)
    stages: List[PlanStage] = field(default_factory=list)
    criteria: List[AcceptanceCriterion] = field(default_factory=list)

    # -- validation ----------------------------------------------------------

    def validate(self) -> None:
        problems: List[str] = []
        if not self.title.strip():
            problems.append("title must be non-empty")
        seen_components = set()
        for c in self.components:
            if not c.name.strip():
                problems.append("every component needs a non-empty name")
            elif c.name in seen_components:
                problems.append(f"duplicate component name {c.name!r}")
            seen_components.add(c.name)
            for axis, v in c.target_dimensions.items():
                if axis not in ("x", "y", "z"):
                    problems.append(
                        f"component {c.name!r}: target_dimensions axis {axis!r} "
                        f"must be x/y/z")
                if not isinstance(v, (int, float)) or v <= 0:
                    problems.append(
                        f"component {c.name!r}: target_dimensions.{axis} must be > 0")
            if c.symmetry and c.symmetry not in ("x", "y", "z"):
                problems.append(
                    f"component {c.name!r}: symmetry must be '', x, y, or z")
            if c.position is not None:
                if len(c.position) != 3 or not all(
                        isinstance(v, (int, float)) for v in c.position):
                    problems.append(
                        f"component {c.name!r}: position must be 3 numbers")
        seen_stages = set()
        for s in self.stages:
            if not s.name.strip():
                problems.append("every stage needs a non-empty name")
            elif s.name in seen_stages:
                problems.append(f"duplicate stage name {s.name!r}")
            seen_stages.add(s.name)
            if not s.operations:
                problems.append(f"stage {s.name!r} must list at least one operation")
            for dep in s.depends_on:
                if dep not in seen_stages and dep not in {x.name for x in self.stages}:
                    problems.append(
                        f"stage {s.name!r} depends on unknown stage {dep!r}")
        # cycle detection over declared dependencies
        deps = {s.name: [d for d in s.depends_on if d in seen_stages]
                for s in self.stages}
        state: Dict[str, int] = {}

        def visit(name: str) -> bool:
            state[name] = state.get(name, 0) + 1
            if state[name] == 2:
                return True  # cycle
            if state[name] > 2:
                return False
            for d in deps.get(name, ()):
                if visit(d):
                    return True
            state[name] = 3
            return False

        for s in self.stages:
            if visit(s.name):
                problems.append("stage dependencies contain a cycle")
                break
        for cr in self.criteria:
            if cr.metric not in ALL_METRICS:
                problems.append(
                    f"criterion metric {cr.metric!r} unknown; "
                    f"expected one of {sorted(ALL_METRICS)}")
                continue
            if cr.metric in BOOL_METRICS:
                if not isinstance(cr.target, bool):
                    problems.append(
                        f"criterion {cr.metric!r} target must be a boolean")
            else:
                if not isinstance(cr.target, (int, float)) or isinstance(cr.target, bool):
                    problems.append(
                        f"criterion {cr.metric!r} target must be a number")
                if cr.tolerance < 0:
                    problems.append(
                        f"criterion {cr.metric!r} tolerance must be >= 0")
        if not self.components and not self.stages and not self.criteria:
            problems.append("plan is empty: declare components, stages, or criteria")
        if problems:
            raise PlanError("; ".join(problems))

    # -- serialization ---------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "schema_version": PLAN_SCHEMA_VERSION,
            "title": self.title,
            "components": [c.to_dict() for c in self.components],
            "stages": [s.to_dict() for s in self.stages],
            "criteria": [c.to_dict() for c in self.criteria],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ConstructionPlan":
        if not isinstance(d, dict):
            raise PlanError(f"plan must be an object, got {type(d).__name__}")
        return cls(
            title=d.get("title", ""),
            components=[PlanComponent.from_dict(c) for c in (d.get("components") or [])],
            stages=[PlanStage.from_dict(s) for s in (d.get("stages") or [])],
            criteria=[AcceptanceCriterion.from_dict(c) for c in (d.get("criteria") or [])],
        )

    # -- evaluation ------------------------------------------------------------

    @staticmethod
    def _actual(metric: str, measurements: Dict[str, Any]) -> Any:
        dims = measurements.get("dimensions")
        if metric == "dimension_x" and dims:
            return dims[0]
        if metric == "dimension_y" and dims:
            return dims[1]
        if metric == "dimension_z" and dims:
            return dims[2]
        if metric == "width" and dims:
            return dims[0]
        if metric == "depth" and dims:
            return dims[1]
        if metric == "height" and dims:
            return dims[2]
        key_map = {
            "volume": "volume", "surface_area": "surface_area",
            "symmetry_score": "symmetry_score", "components": "components",
            "vertex_count": "vertices", "face_count": "faces",
            "closed_manifold": "closed_manifold",
        }
        key = key_map.get(metric)
        if key is not None and key in measurements:
            return measurements[key]
        return None

    def evaluate(self, measurements: Dict[str, Any]) -> dict:
        """Compare measured values against criteria.

        `measurements` keys: dimensions [x,y,z], volume, surface_area,
        symmetry_score, components, closed_manifold, vertices, faces.
        Missing measurements produce `unmeasured` results — never a pass.
        """
        results = []
        for cr in self.criteria:
            actual = self._actual(cr.metric, measurements)
            entry = {
                "metric": cr.metric,
                "target": cr.target,
                "tolerance": cr.tolerance,
                "actual": actual,
                "description": cr.description,
            }
            if actual is None:
                entry["status"] = "unmeasured"
                entry["passed"] = False
                entry["detail"] = f"measurement {cr.metric!r} not available"
            elif cr.metric in BOOL_METRICS:
                entry["status"] = "measured"
                entry["passed"] = bool(actual) == bool(cr.target)
                entry["detail"] = None if entry["passed"] else \
                    f"expected {cr.target}, measured {actual}"
            else:
                try:
                    actual_f = float(actual)
                    target_f = float(cr.target)
                except (TypeError, ValueError):
                    entry["status"] = "measured"
                    entry["passed"] = False
                    entry["detail"] = f"non-numeric measurement {actual!r}"
                else:
                    delta = actual_f - target_f
                    entry["status"] = "measured"
                    entry["delta"] = round(delta, 6)
                    entry["passed"] = abs(delta) <= max(cr.tolerance, 0.0) + 1e-9
                    entry["detail"] = None if entry["passed"] else \
                        f"off by {delta:+.6f} (tolerance {cr.tolerance})"
            results.append(entry)
        passed = sum(1 for r in results if r["passed"])
        return {
            "passed": passed == len(results) and len(results) > 0,
            "n_criteria": len(results),
            "n_passed": passed,
            "n_unmeasured": sum(1 for r in results if r["status"] == "unmeasured"),
            "results": results,
        }