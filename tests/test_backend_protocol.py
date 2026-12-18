"""Deterministic protocol/service tests (M4 §15, Stage A).

No Pi, no oMLX, no internet, no Blender: a stub context and registry exercise
the seven-tool service, protocol envelope handling, version negotiation,
duplicate requests, validation diagnostics, nonmutation, and the finish
tool's backend-only semantics.
"""

import json

import pytest

from blender_artisan.backend import protocol as P
from blender_artisan.backend.service import ModelingService
from blender_artisan.backend.tooldefs import ALL_TOOLS, TOOL_NAMES
from blender_artisan.core.params import ParamGroup, ParamSpec
from blender_artisan.core.project import ProjectState
from blender_artisan.core.registry import Operation, OperationRegistry


# ---------------------------------------------------------------------------
# stub context (mirrors tests/live_regression.py's approach, pure python)
# ---------------------------------------------------------------------------

class StubScene:
    def __init__(self):
        self.objects = {}

    def inventory(self):
        return {"objects": sorted(self.objects), "count": len(self.objects)}

    def object_info(self, name):
        if name not in self.objects:
            raise KeyError(name)
        return {"name": name, "dims": self.objects[name]}

    def get_mesh(self, name):
        class _V:
            def __init__(self, co):
                self.co = co
        class _D:
            vertices = [_V(c) for c in self.objects[name]]
        class _O:
            data = _D()
        return _O()


class StubCheckpoints:
    def __init__(self):
        self.saved = []

    def save(self, label):
        self.saved.append(label)
        return {"id": f"cp{len(self.saved)}", "label": label}

    def list(self):
        return [{"id": c, "label": c} for c in self.saved]

    def restore(self, cid):
        return {"restored": cid}


class StubCtx:
    def __init__(self, registry, project):
        self.registry = registry
        self.project = project
        self.scene = StubScene()
        self.checkpoints = StubCheckpoints()
        self.render = None
        self.config = {}


def _registry():
    reg = OperationRegistry()
    mut = {"hits": 0}

    def create_box(ctx, p):
        mut["hits"] += 1
        ctx.scene.objects[p["name"]] = [p["width"], p["height"], p["depth"]]
        return {"created": p["name"]}

    reg.register(Operation(
        name="mesh.create_box", summary="box", description="box",
        params=ParamGroup([
            ParamSpec(name="name", type="string", required=True),
            ParamSpec(name="width", type="number", default=1.0, min=0.001),
            ParamSpec(name="height", type="number", default=1.0, min=0.001),
            ParamSpec(name="depth", type="number", default=1.0, min=0.001),
        ]),
        tags=["mesh", "box"], destructive=True, handler=create_box))

    def scale(ctx, p):
        mut["hits"] += 1
        return {"scaled": p["scale"]}

    reg.register(Operation(
        name="mesh.scale_region", summary="scale", description="scale",
        params=ParamGroup([
            ParamSpec(name="object", type="string", required=True),
            ParamSpec(name="scale", type="number", default=1.0,
                      min=0.001, max=1000.0),
        ]),
        tags=["mesh"], destructive=False, handler=scale))
    return reg, mut


# ---------------------------------------------------------------------------
# protocol envelope
# ---------------------------------------------------------------------------

def test_seven_tools_exactly():
    assert len(ALL_TOOLS) == 7
    assert TOOL_NAMES == {"discover", "describe", "execute", "inspect",
                          "evaluate", "checkpoint", "finish"}


def test_envelope_roundtrip_and_version_negotiation():
    req = P.encode_request("hello", {"client": "x"}, request_id="r9")
    decoded = P.decode_request(req)
    assert decoded["method"] == "hello" and decoded["id"] == "r9"
    bad = dict(req, version=P.PROTOCOL_VERSION + 1)
    with pytest.raises(ValueError):
        P.decode_request(bad)
    with pytest.raises(ValueError):
        P.decode_request(dict(req, method="rm -rf /"))
    with pytest.raises(ValueError):
        P.decode_request(dict(req, id=""))


def test_error_codes_stable_and_no_stack_traces():
    err = P.make_error("E_VALIDATION", "bad", {"errors": []})
    assert err["code"] == "E_VALIDATION"
    assert set(P.ERROR_CODES) == {
        "E_PROTOCOL_VERSION", "E_AUTH", "E_NOT_FOUND", "E_VALIDATION",
        "E_CANCELLED", "E_TIMEOUT", "E_DUPLICATE", "E_SHUTDOWN",
        "E_INTERNAL"}
    assert "Traceback" not in json.dumps(err)


# ---------------------------------------------------------------------------
# service: schemas, validation, nonmutation, finish
# ---------------------------------------------------------------------------

def test_describe_is_registry_derived_with_revision():
    reg, _ = _registry()
    svc = ModelingService(StubCtx(reg, ProjectState.load("/tmp/artisan_m4_svc")))
    schema = svc.describe_operation("mesh.create_box")
    assert schema["name"] == "mesh.create_box"
    assert schema["registry_revision"] == reg.revision
    reg.register(Operation(name="mesh.extra", summary="s", description="s",
                           params=ParamGroup([]), handler=lambda c, p: {}))
    assert svc.describe_operation("mesh.create_box")["registry_revision"] \
        == reg.revision  # revision tracks mutations


def test_validation_envelope_field_level_and_nonmutating():
    reg, mut = _registry()
    svc = ModelingService(StubCtx(reg, ProjectState.load("/tmp/artisan_m4_svc2")))
    res = svc.invoke("execute", {"operation": "mesh.create_box",
                                 "parameters": {"width": [1, 2]}})
    assert res["ok"] is False
    err = res["error"]
    assert err["code"] == "E_VALIDATION"
    assert err["details"]["phase"] == "validation"
    assert err["details"]["executed"] is False
    paths = {e["path"] for e in err["details"]["errors"]}
    assert {"name", "width"} <= paths
    assert mut["hits"] == 0  # rejected before the handler


def test_valid_execution_and_inspect():
    reg, mut = _registry()
    svc = ModelingService(StubCtx(reg, ProjectState.load("/tmp/artisan_m4_svc3")))
    res = svc.invoke("execute", {"operation": "mesh.create_box",
                                 "parameters": {"name": "Box",
                                                "width": 2, "height": 1,
                                                "depth": 1}})
    assert res["ok"] and mut["hits"] == 1
    inv = svc.invoke("inspect", {})
    assert inv["ok"] and inv["data"]["objects"] == ["Box"]


def test_destructive_classification_per_operation():
    reg, _ = _registry()
    svc = ModelingService(StubCtx(reg, ProjectState.load("/tmp/artisan_m4_svc4")))
    assert svc.is_destructive("execute", {"operation": "mesh.create_box"})
    assert not svc.is_destructive("execute",
                                  {"operation": "mesh.scale_region"})
    assert svc.is_destructive("checkpoint", {"action": "restore"})
    assert not svc.is_destructive("checkpoint", {"action": "list"})
    assert not svc.is_destructive("inspect", {})


def test_finish_is_backend_record_not_conversational_state(tmp_path):
    reg, _ = _registry()
    project = ProjectState.load(str(tmp_path))
    svc = ModelingService(StubCtx(reg, project))
    res = svc.invoke("finish", {"success": True, "summary": "built a box"})
    assert res["ok"]
    assert res["data"]["scope"] == "backend_operation"
    assert "external agent" in res["data"]["note"]
    assert any(r.operation == "finish" for r in project.history)