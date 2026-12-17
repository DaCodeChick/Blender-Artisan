"""Operation registry: the discoverable internal API.

Operations are registered with a typed schema, semantic description,
version, destructiveness flag, and a handler. The agent-facing surface is
*generic*: discover -> describe -> execute. The full catalog is never
pushed into inference requests; only discovery summaries on demand.

Pure python. Handlers receive (ctx, params) where `ctx` is any object the
embedder supplies (in the addon this is the Blender service context).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .errors import (
    ArtisanError,
    ExecutionError,
    PreconditionsError,
    UnknownOperationError,
    ValidationError,
    as_error_dict,
)
from .params import ParamGroup, ParamSpec

API_VERSION = "0.1"


@dataclass
class OperationResult:
    """Consistent structured result envelope for every execution."""

    ok: bool
    operation: str
    data: Optional[dict] = None
    error: Optional[dict] = None
    warnings: List[str] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> dict:
        out: Dict[str, Any] = {
            "ok": self.ok,
            "operation": self.operation,
            "duration_ms": round(self.duration_ms, 2),
        }
        if self.ok:
            out["data"] = self.data if self.data is not None else {}
        else:
            out["error"] = self.error
        if self.warnings:
            out["warnings"] = self.warnings
        return out


@dataclass
class Operation:
    name: str  # fully qualified, e.g. "mesh.local_deform"
    summary: str
    description: str
    params: ParamGroup
    handler: Callable[[Any, Dict[str, Any]], dict]
    version: str = "1"
    destructive: bool = False
    tags: List[str] = field(default_factory=list)
    preconditions: Optional[Callable[[Any, Dict[str, Any]], List[str]]] = None
    since: str = API_VERSION

    @property
    def namespace(self) -> str:
        return self.name.split(".", 1)[0] if "." in self.name else "root"

    def validate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Validate params (filling defaults). Returns the merged params."""
        self.params.validate(params)
        merged = dict(self.params.defaults())
        merged.update(params)
        return merged

    def to_schema_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "summary": self.summary,
            "description": self.description,
            "destructive": self.destructive,
            "tags": list(self.tags),
            "parameters": self.params.to_schema(),
            "contract_version": self.since,
        }


class OperationRegistry:
    def __init__(self) -> None:
        self._ops: Dict[str, Operation] = {}
        self._call_log: List[dict] = []
        self._revision = 0

    @property
    def revision(self) -> int:
        """Monotonic counter incremented on every registration change.

        Consumers (e.g. the agent session's schema cache) can hold schemas
        keyed to a revision and drop them when the registry changes.
        """
        return self._revision

    # -- registration -----------------------------------------------------

    def register(self, op: Operation) -> None:
        if not op.name or "." not in op.name:
            raise ValueError(f"Operation name must be namespaced 'ns.name', got {op.name!r}")
        if op.name in self._ops:
            raise ValueError(f"Operation {op.name!r} already registered")
        self._ops[op.name] = op
        self._revision += 1

    def unregister(self, name: str) -> None:
        if self._ops.pop(name, None) is not None:
            self._revision += 1

    def clear(self) -> None:
        if self._ops:
            self._ops.clear()
            self._revision += 1

    def get(self, name: str) -> Operation:
        op = self._ops.get(name)
        if op is None:
            raise UnknownOperationError(f"Unknown operation {name!r}", candidates=self.suggest(name))
        return op

    # -- discovery ----------------------------------------------------------

    def namespaces(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for op in self._ops.values():
            out[op.namespace] = out.get(op.namespace, 0) + 1
        return dict(sorted(out.items()))

    def discover(self, namespace: Optional[str] = None, query: Optional[str] = None,
                 limit: int = 50) -> List[dict]:
        """Searchable capability metadata. Returns compact summaries only."""
        terms = [t for t in (query or "").lower().split() if t]
        results = []
        for op in self._ops.values():
            if namespace and op.namespace != namespace:
                continue
            if terms:
                haystack = " ".join(
                    [op.name, op.summary, op.description, " ".join(op.tags)]
                ).lower()
                if not all(term in haystack for term in terms):
                    continue
            results.append({
                "name": op.name,
                "summary": op.summary,
                "version": op.version,
                "destructive": op.destructive,
                "tags": op.tags,
            })
        results.sort(key=lambda r: r["name"])
        return results[:limit]

    def describe(self, name: str) -> dict:
        return self.get(name).to_schema_dict()

    def schema_summary(self, name: str) -> Optional[dict]:
        """Compact authoritative parameter summary for error feedback.

        Lets a model fix a rejected call without a redundant describe:
        required/optional parameter names with types, bounds, and enum
        choices. Never a competing schema definition — derived from the
        same registered ParamGroup.
        """
        op = self._ops.get(name)
        if op is None:
            return None

        def _brief(spec) -> dict:
            out: dict = {"name": spec.name, "type": spec.type}
            if spec.required:
                out["required"] = True
            if spec.enum:
                out["enum"] = list(spec.enum)
            if spec.type in ("number", "integer"):
                if spec.min is not None:
                    out["min"] = spec.min
                if spec.max is not None:
                    out["max"] = spec.max
            return out

        return {
            "name": op.name,
            "required": [_brief(s) for s in op.params.specs if s.required],
            "optional": [_brief(s) for s in op.params.specs if not s.required],
        }

    def suggest(self, name: str, limit: int = 5) -> List[str]:
        """Fuzzy-ish suggestions for an unknown operation name."""
        parts = name.lower().replace("-", "_").split(".")
        scored = []
        for candidate in self._ops:
            cparts = candidate.lower().split(".")
            score = 0
            for p in parts:
                for c in cparts:
                    if p == c:
                        score += 3
                    elif p and (p in c or c in p):
                        score += 1
            if score:
                scored.append((score, candidate))
        scored.sort(reverse=True)
        return [c for _, c in scored[:limit]]

    # -- execution ------------------------------------------------------------

    def execute(self, ctx: Any, name: str, params: Optional[Dict[str, Any]] = None,
                allow_destructive: bool = True) -> OperationResult:
        """Validate preconditions, run handler, normalize the result.

        Never raises ArtisanError subclasses — failures come back as
        ok=False envelopes so the harness can feed them to the model.
        Unexpected exceptions are also captured into error envelopes.
        """
        params = dict(params or {})
        try:
            op = self.get(name)
        except ArtisanError as exc:
            return OperationResult(ok=False, operation=name, error=exc.to_dict())

        start = time.monotonic()
        phase = "execution"
        executed = False
        try:
            merged = op.validate(params)
            if op.preconditions is not None:
                failed = op.preconditions(ctx, merged)
                if failed:
                    raise PreconditionsError(
                        "Preconditions not met: " + "; ".join(failed), operation=name
                    )
            if op.destructive and not allow_destructive:
                raise PreconditionsError(
                    "Operation is destructive and approval was not granted",
                    operation=name,
                )
            executed = True
            data = op.handler(ctx, merged)
            if not isinstance(data, dict):
                data = {"result": data} if data is not None else {}
            return OperationResult(
                ok=True,
                operation=name,
                data=data,
                duration_ms=(time.monotonic() - start) * 1000.0,
            )
        except ArtisanError as exc:
            err = exc.to_dict()
            phase = {
                ValidationError: "validation",
                PreconditionsError: "preconditions",
                UnknownOperationError: "lookup",
            }.get(type(exc), "execution")
            executed = phase == "execution"
        except Exception as exc:  # noqa: BLE001 — normalize everything
            err = as_error_dict(exc)
        # actionable diagnostics: which stage rejected the call, and whether
        # any handler ran (validation/precondition rejections execute nothing)
        details = err.setdefault("details", {})
        details["phase"] = phase
        details["executed"] = executed
        details["operation"] = name
        result = OperationResult(
            ok=False, operation=name, error=err,
            duration_ms=(time.monotonic() - start) * 1000.0,
        )
        self._call_log.append({"operation": name, "ok": False, "error": err["code"]})
        return result

    # -- history ----------------------------------------------------------------

    def call_log(self) -> List[dict]:
        return list(self._call_log)