"""Tests for the operation registry: discovery, description, execution."""

import pytest

from blender_artisan.core.params import ParamGroup, ParamSpec
from blender_artisan.core.registry import Operation, OperationRegistry


def make_registry():
    reg = OperationRegistry()
    calls = []

    reg.register(Operation(
        name="sculpt.local_deform",
        summary="Local deformation",
        description="Displace vertices in a falloff region.",
        tags=["sculpt", "deform"],
        params=ParamGroup([
            ParamSpec(name="radius", type="number", required=True, min=0.1),
        ]),
        handler=lambda ctx, p: calls.append(p) or {"done": True},
    ))
    reg.register(Operation(
        name="mesh.delete",
        summary="Delete object",
        description="Removes an object.",
        destructive=True,
        params=ParamGroup([ParamSpec(name="object", type="string", required=True)]),
        handler=lambda ctx, p: {"deleted": p["object"]},
    ))
    reg.register(Operation(
        name="boom.fail",
        summary="Always raises",
        description="Raises an ExecutionError.",
        params=ParamGroup([]),
        handler=lambda ctx, p: (_ for _ in ()).throw(RuntimeError("kaboom")),
    ))
    return reg, calls


def test_discover_filters():
    reg, _ = make_registry()
    names = [o["name"] for o in reg.discover()]
    assert names == ["boom.fail", "mesh.delete", "sculpt.local_deform"]
    assert [o["name"] for o in reg.discover(namespace="sculpt")] == ["sculpt.local_deform"]
    assert [o["name"] for o in reg.discover(query="deform")] == ["sculpt.local_deform"]
    assert reg.discover(query="nonexistent xyz") == []


def test_describe_schema():
    reg, _ = make_registry()
    schema = reg.describe("sculpt.local_deform")
    assert schema["parameters"]["radius"]["required"] is True
    assert schema["destructive"] is False


def test_execute_success_and_defaults():
    reg, calls = make_registry()
    result = reg.execute(None, "sculpt.local_deform", {"radius": 2.0})
    assert result.ok and result.data == {"done": True}
    assert calls[-1]["radius"] == 2.0
    assert result.duration_ms >= 0.0


def test_execute_validation_error_envelope():
    reg, _ = make_registry()
    result = reg.execute(None, "sculpt.local_deform", {"radius": "huge"})
    assert not result.ok
    assert result.error["code"] == "E_VALIDATION"
    assert result.to_dict()["ok"] is False


def test_execute_unknown_operation():
    reg, _ = make_registry()
    result = reg.execute(None, "sculpt.nope", {})
    assert not result.ok
    assert result.error["code"] == "E_UNKNOWN_OPERATION"


def test_execute_handler_exception_normalized():
    reg, _ = make_registry()
    result = reg.execute(None, "boom.fail", {})
    assert not result.ok
    assert "kaboom" in result.error["message"]


def test_destructive_gating():
    reg, _ = make_registry()
    blocked = reg.execute(None, "mesh.delete", {"object": "x"}, allow_destructive=False)
    assert not blocked.ok
    assert blocked.error["code"] == "E_PRECONDITIONS"
    allowed = reg.execute(None, "mesh.delete", {"object": "x"})
    assert allowed.ok and allowed.data == {"deleted": "x"}


def test_preconditions():
    reg = OperationRegistry()
    reg.register(Operation(
        name="t.op", summary="s", description="d",
        params=ParamGroup([]),
        preconditions=lambda ctx, p: ["ctx missing"] if ctx is None else [],
        handler=lambda ctx, p: {"ok": True},
    ))
    result = reg.execute(None, "t.op", {})
    assert not result.ok and result.error["code"] == "E_PRECONDITIONS"
    result = reg.execute(object(), "t.op", {})
    assert result.ok


def test_duplicate_and_bad_names():
    reg, _ = make_registry()
    with pytest.raises(ValueError):
        reg.register(Operation(name="sculpt.local_deform", summary="", description="",
                               params=ParamGroup([]), handler=lambda c, p: {}))
    with pytest.raises(ValueError):
        reg.register(Operation(name="nopublicnamespace", summary="", description="",
                               params=ParamGroup([]), handler=lambda c, p: {}))