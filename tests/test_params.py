"""Tests for core/params.py — strict parameter validation."""

import pytest

from blender_artisan.core.errors import ValidationError
from blender_artisan.core.params import ParamGroup, ParamSpec


def make_group():
    return ParamGroup([
        ParamSpec(name="name", type="string", required=True, min=1, max=32),
        ParamSpec(name="radius", type="number", min=0.01, max=10.0, default=1.0),
        ParamSpec(name="count", type="integer", min=1, max=4),
        ParamSpec(name="flag", type="boolean", default=False),
        ParamSpec(name="mode", type="enum", enum=["a", "b"]),
        ParamSpec(name="center", type="array",
                  items=ParamSpec(name="c", type="number"),
                  min_items=3, max_items=3),
    ])


def test_defaults_and_optional():
    g = make_group()
    g.validate({"name": "x", "mode": "a", "center": [0, 1, 2], "count": 2})
    defaults = g.defaults()
    assert defaults["radius"] == 1.0
    assert defaults["flag"] is False


def test_missing_required():
    g = make_group()
    with pytest.raises(ValidationError) as ei:
        g.validate({"mode": "a", "center": [0, 0, 0], "count": 1})
    assert any(e["error"] == "missing required parameter" for e in ei.value.errors)


def test_unknown_param_rejected():
    g = make_group()
    with pytest.raises(ValidationError):
        g.validate({"name": "x", "mode": "a", "center": [0, 0, 0], "count": 1,
                    "bogus": True})


def test_type_errors():
    g = make_group()
    with pytest.raises(ValidationError) as ei:
        g.validate({"name": 5, "mode": "a", "center": [0, 0, 0], "count": "two",
                    "flag": 1, "radius": "big"})
    assert len(ei.value.errors) >= 4


def test_bool_is_not_int():
    g = make_group()
    with pytest.raises(ValidationError):
        g.validate({"name": "x", "mode": "a", "center": [0, 0, 0], "count": True})


def test_numeric_bounds():
    g = make_group()
    with pytest.raises(ValidationError):
        g.validate({"name": "x", "mode": "a", "center": [0, 0, 0], "count": 1,
                    "radius": 100.0})


def test_enum_choice():
    g = make_group()
    with pytest.raises(ValidationError):
        g.validate({"name": "x", "mode": "c", "center": [0, 0, 0], "count": 1})


def test_array_length():
    g = make_group()
    with pytest.raises(ValidationError):
        g.validate({"name": "x", "mode": "a", "center": [0, 0], "count": 1})
    with pytest.raises(ValidationError):
        g.validate({"name": "x", "mode": "a", "center": [0, "s", 2], "count": 1})


def test_not_a_dict():
    g = make_group()
    with pytest.raises(ValidationError):
        g.validate(["nope"])  # type: ignore[arg-type]


def test_nested_object_spec():
    inner = ParamSpec(name="size", type="object", properties={
        "x": ParamSpec(name="x", type="number", required=True),
        "y": ParamSpec(name="y", type="number", default=0.0),
    })
    g = ParamGroup([inner])
    g.validate({"size": {"x": 1.0}})
    with pytest.raises(ValidationError):
        g.validate({"size": {"y": 1.0}})
    with pytest.raises(ValidationError):
        g.validate({"size": {"x": 1.0, "z": 2.0}})


def test_schema_rendering():
    schema = make_group().to_schema()
    assert schema["radius"]["default"] == 1.0
    assert schema["mode"]["enum"] == ["a", "b"]
    assert schema["center"]["items"]["type"] == "number"
    assert schema["name"]["required"] is True


def test_invalid_spec_construction():
    with pytest.raises(ValueError):
        ParamSpec(name="e", type="enum")  # enum without choices
    with pytest.raises(ValueError):
        ParamSpec(name="a", type="array")  # array without items
    with pytest.raises(ValueError):
        ParamSpec(name="r", type="string", required=True, default="x")