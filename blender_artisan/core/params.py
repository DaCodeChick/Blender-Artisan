"""Typed parameter specifications and strict validation.

Pure python — no bpy. Used by the operation registry to validate every
model-supplied parameter set *before* execution, and to render schemas for
on-demand documentation.

Supported types: string, integer, number, boolean, enum, array, object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .errors import ValidationError

_TYPE_ALIASES = {
    "int": "integer",
    "float": "number",
    "str": "string",
    "bool": "boolean",
}

VALID_TYPES = ("string", "integer", "number", "boolean", "enum", "array", "object")


@dataclass
class ParamSpec:
    """Schema for a single operation parameter."""

    name: str
    type: str
    description: str = ""
    required: bool = False
    default: Any = None
    # enum
    enum: Optional[Sequence[str]] = None
    # numeric bounds
    min: Optional[float] = None
    max: Optional[float] = None
    # array
    items: Optional["ParamSpec"] = None
    min_items: Optional[int] = None
    max_items: Optional[int] = None
    # object
    properties: Dict[str, "ParamSpec"] = field(default_factory=dict)

    def __post_init__(self):
        self.type = _TYPE_ALIASES.get(self.type, self.type)
        if self.type not in VALID_TYPES:
            raise ValueError(f"Invalid param type {self.type!r} for {self.name!r}")
        if self.type == "enum" and not self.enum:
            raise ValueError(f"enum param {self.name!r} requires non-empty enum")
        if self.type == "enum":
            self.enum = list(self.enum)
        if self.type == "array" and self.items is None:
            raise ValueError(f"array param {self.name!r} requires items spec")
        # object params with no declared properties are free-form maps
        # (e.g. calibration dicts, {name: position} overrides); the handler
        # validates their contents semantically.
        if self.required and self.default is not None:
            raise ValueError(f"required param {self.name!r} cannot have a default")
        if self.type == "enum" and self.default is not None and self.default not in self.enum:
            raise ValueError(f"default of enum param {self.name!r} not in enum")

    # -- schema rendering -------------------------------------------------

    def to_schema(self) -> dict:
        schema: Dict[str, Any] = {
            "type": self.type,
            "description": self.description,
            "required": self.required,
        }
        if not self.required and self.default is not None:
            schema["default"] = self.default
        if self.type == "enum":
            schema["enum"] = list(self.enum)
        if self.type in ("integer", "number"):
            if self.min is not None:
                schema["min"] = self.min
            if self.max is not None:
                schema["max"] = self.max
        if self.type == "array":
            schema["items"] = self.items.to_schema()
            if self.min_items is not None:
                schema["min_items"] = self.min_items
            if self.max_items is not None:
                schema["max_items"] = self.max_items
        if self.type == "object":
            schema["properties"] = {k: v.to_schema() for k, v in self.properties.items()}
        return schema


class ParamGroup:
    """Ordered collection of ParamSpecs for one operation."""

    def __init__(self, specs: Sequence[ParamSpec]):
        seen = set()
        for spec in specs:
            if spec.name in seen:
                raise ValueError(f"Duplicate parameter {spec.name!r}")
            seen.add(spec.name)
        self.specs: List[ParamSpec] = list(specs)

    def to_schema(self) -> Dict[str, dict]:
        return {s.name: s.to_schema() for s in self.specs}

    def defaults(self) -> Dict[str, Any]:
        out = {}
        for s in self.specs:
            if s.default is not None:
                out[s.name] = s.default
            elif s.type == "array":
                out[s.name] = []
            elif s.type == "object" and s.properties:
                out[s.name] = {k: v.default for k, v in s.properties.items()
                               if v.default is not None}
            # free-form objects (no declared properties) get no default:
            # an empty dict would masquerade as a present value
        return {k: v for k, v in out.items() if v is not None}

    def validate(self, params: Dict[str, Any], path: str = "") -> None:
        """Strict validation. Raises ValidationError listing every problem."""
        if not isinstance(params, dict):
            raise ValidationError(
                "Parameters must be a JSON object",
                errors=[{"path": path or "$", "error": "expected object"}],
            )
        errors: List[dict] = []
        specs_by_name = {s.name: s for s in self.specs}

        for key in params:
            if key not in specs_by_name:
                errors.append(
                    {"path": _join(path, key), "error": "unknown parameter", "hint": sorted(specs_by_name)}
                )

        for spec in self.specs:
            key = _join(path, spec.name)
            if spec.name not in params:
                if spec.required:
                    errors.append({"path": key, "error": "missing required parameter"})
                continue
            _validate_value(params[spec.name], spec, key, errors)

        if errors:
            raise ValidationError(
                "Parameter validation failed",
                errors=errors,
                operation_path=path or None,
            )


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _validate_value(value: Any, spec: ParamSpec, path: str, errors: List[dict]) -> None:
    t = spec.type
    if t == "string":
        if not isinstance(value, str):
            errors.append({"path": path, "error": f"expected type string, got {_typename(value)}"})
        elif spec.min is not None and len(value) < int(spec.min):
            errors.append({"path": path, "error": f"string shorter than {spec.min}"})
        elif spec.max is not None and len(value) > int(spec.max):
            errors.append({"path": path, "error": f"string longer than {spec.max}"})
    elif t == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append({"path": path, "error": f"expected type integer, got {_typename(value)}"})
        else:
            _check_bounds(value, spec, path, errors)
    elif t == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append({"path": path, "error": f"expected type number, got {_typename(value)}"})
        else:
            _check_bounds(float(value), spec, path, errors)
    elif t == "boolean":
        if not isinstance(value, bool):
            errors.append({"path": path, "error": f"expected type boolean, got {_typename(value)}"})
    elif t == "enum":
        if not isinstance(value, str):
            errors.append({"path": path, "error": f"expected type string, got {_typename(value)}"})
        elif value not in spec.enum:
            errors.append({"path": path, "error": "invalid choice", "allowed": list(spec.enum)})
    elif t == "array":
        if not isinstance(value, (list, tuple)):
            errors.append({"path": path, "error": f"expected type array, got {_typename(value)}"})
            return
        if spec.min_items is not None and len(value) < spec.min_items:
            errors.append({"path": path, "error": f"array needs at least {spec.min_items} items"})
        if spec.max_items is not None and len(value) > spec.max_items:
            errors.append({"path": path, "error": f"array allows at most {spec.max_items} items"})
        for i, item in enumerate(value):
            _validate_value(item, spec.items, f"{path}[{i}]", errors)
    elif t == "object":
        if not isinstance(value, dict):
            errors.append({"path": path, "error": f"expected type object, got {_typename(value)}"})
            return
        if not spec.properties:
            return  # free-form map: contents validated by the handler
        sub_specs = {s.name: s for s in spec.properties.values()}
        for key in value:
            if key not in sub_specs:
                errors.append({"path": _join(path, key), "error": "unknown property"})
        for sub in spec.properties.values():
            sub_path = _join(path, sub.name)
            if sub.name not in value:
                if sub.required:
                    errors.append({"path": sub_path, "error": "missing required property"})
                continue
            _validate_value(value[sub.name], sub, sub_path, errors)


def _check_bounds(value: float, spec: ParamSpec, path: str, errors: List[dict]) -> None:
    if spec.min is not None and value < spec.min:
        errors.append({"path": path, "error": f"below minimum {spec.min}"})
    if spec.max is not None and value > spec.max:
        errors.append({"path": path, "error": f"above maximum {spec.max}"})


def _typename(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    return type(value).__name__