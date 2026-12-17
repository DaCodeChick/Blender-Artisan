"""Blender integration tests for Milestone-2 construction operations.

Run headlessly:
    blender --background --python tests/blender/test_construct_ops.py
or via the wrapper:
    ./tests/run_construct_tests.sh

Covers the structured-construction catalog at the registry level against
real bmesh geometry: loft, extrude/inset/bridge/subdivide on selector-
identified regions, localized transforms, symmetrization, topology
reporting, construction plans, and the failure-safety contract (a failed
refinement must not corrupt accepted geometry).

bmesh op semantics asserted here were verified empirically against
Blender 5.3.1 before implementation (extrude keeps the original face
unless deleted; unequal bridge loops produce non-manifold garbage;
subdivide uses `use_grid_fill`; edge_percents keys are BMEdge objects).
"""

import os
import sys
import tempfile
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402
import bmesh  # noqa: E402

import blender_artisan  # noqa: E402
from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print(f"PASS  {name}")
    except Exception:
        RESULTS.append((name, False, traceback.format_exc()))
        print(f"FAIL  {name}\n{traceback.format_exc()}")


def make_ctx():
    project_dir = tempfile.mkdtemp(prefix="artisan_construct_")
    project = ProjectState.load(project_dir)
    registry = register_ops.get_registry()
    return BlenderContext(
        scene=SceneService(),
        render=RenderService(project_dir),
        checkpoints=CheckpointService(project, project_dir),
        project=project,
        registry=registry,
        project_dir=project_dir,
        config={"attach_images": False, "vision": False},
    ), project_dir


def fresh_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def mesh_checksum(obj):
    """Order-sensitive geometry fingerprint: counts + coordinate digest."""
    me = obj.data
    digest = 0.0
    for v in me.vertices:
        digest += v.co.x * 1.0 + v.co.y * 0.5 + v.co.z * 0.25
    return (len(me.vertices), len(me.edges), len(me.polygons),
            round(digest, 6))


def add_cube(ctx, name="Cube", size=2.0):
    r = ctx.registry.execute(ctx, "mesh.primitive_add",
                             {"type": "cube", "name": name, "radius": size / 2})
    assert r.ok, r.to_dict()
    return bpy.data.objects[name]


def add_two_cups(ctx, name="Cups", offset_z=0.0):
    """One mesh object containing two disjoint open-topped boxes.

    `offset_z` raises the second cup so its rim is not coplanar/collinear
    with the first — the realistic case for bridging (coplanar collinear
    rims would bridge into zero-area quads).
    """
    bm = bmesh.new()
    for i, dx in enumerate((-3.0, 3.0)):
        dz = offset_z if i == 1 else 0.0
        res = bmesh.ops.create_cube(bm, size=2.0)
        for v in res["verts"]:
            v.co.x += dx
            v.co.z += dz
        top = None
        for v in res["verts"]:
            for f in v.link_faces:
                if f.normal.z > 0.9:
                    top = f
        bmesh.ops.delete(bm, geom=[top], context="FACES_ONLY")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    ctx.project.register_object(name, "MESH", created_by="agent")
    return obj


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------

def test_catalog_includes_construction_ops():
    registry = register_ops.get_registry()
    names = {o["name"] for o in registry.discover()}
    expected = {
        "mesh.loft", "mesh.extrude_faces", "mesh.inset_faces",
        "mesh.bridge_loops", "mesh.subdivide_edges", "mesh.transform_region",
        "mesh.symmetrize", "mesh.topology",
        "plan.set", "plan.get", "plan.check",
    }
    missing = expected - names
    assert not missing, f"missing ops: {missing}"
    # discovery stays namespace-filterable without inflating context
    plan_ops = registry.discover(namespace="plan")
    assert {o["name"] for o in plan_ops} == {"plan.set", "plan.get",
                                             "plan.check"}
    schema = registry.describe("mesh.extrude_faces")
    assert schema["parameters"]["selector"]["type"] == "object"
    assert schema["parameters"]["direction"]["enum"] == ["normal", "custom"]


# ---------------------------------------------------------------------------
# loft
# ---------------------------------------------------------------------------

def _square_ring(radius, z):
    return [[-radius, -radius, z], [radius, -radius, z],
            [radius, radius, z], [-radius, radius, z]]


def test_loft_capped_is_closed_manifold():
    ctx, _ = make_ctx()
    fresh_scene()
    profiles = [_square_ring(1.0, 0.0), _square_ring(1.4, 1.0),
                _square_ring(0.8, 2.0)]
    r = ctx.registry.execute(ctx, "mesh.loft", {
        "profiles": profiles, "name": "Lofted",
        "cap_start": True, "cap_end": True})
    assert r.ok, r.to_dict()
    assert r.data["structure_verified"] is True
    assert r.data["vertices"] == 12
    assert r.data["faces"] == 10  # 2*4 side quads + 2 caps
    topo = r.data["topology"]
    assert topo["closed_manifold"] is True, topo
    assert topo["components"] == 1
    assert topo["euler_characteristic"] == 2


def test_loft_open_ends_have_boundary():
    ctx, _ = make_ctx()
    fresh_scene()
    profiles = [_square_ring(1.0, 0.0), _square_ring(1.0, 1.0)]
    r = ctx.registry.execute(ctx, "mesh.loft", {"profiles": profiles})
    assert r.ok, r.to_dict()
    assert r.data["topology"]["boundary_edges"] == 8  # both rim loops
    assert r.data["topology"]["closed_manifold"] is False


def test_loft_rejects_mismatched_rings_without_creating_object():
    ctx, _ = make_ctx()
    fresh_scene()
    before = set(bpy.data.objects.keys())
    r = ctx.registry.execute(ctx, "mesh.loft", {
        "profiles": [_square_ring(1.0, 0.0),
                     [[0, 0, 1], [1, 0, 1], [0, 1, 1]]]})
    assert not r.ok
    assert r.error["code"] == "E_VALIDATION"
    assert set(bpy.data.objects.keys()) == before


def test_loft_deterministic():
    ctx, _ = make_ctx()
    fresh_scene()
    profiles = [_square_ring(1.0, 0.0), _square_ring(1.2, 0.5),
                _square_ring(1.0, 1.0)]
    r1 = ctx.registry.execute(ctx, "mesh.loft",
                              {"profiles": profiles, "name": "A"})
    r2 = ctx.registry.execute(ctx, "mesh.loft",
                              {"profiles": profiles, "name": "B"})
    assert r1.ok and r2.ok
    a, b = bpy.data.objects["A"], bpy.data.objects["B"]
    assert mesh_checksum(a) == mesh_checksum(b)


# ---------------------------------------------------------------------------
# extrude / inset
# ---------------------------------------------------------------------------

TOP_BOX = {"kind": "box", "min": [-1.5, -1.5, 0.9], "max": [1.5, 1.5, 1.1]}


def test_extrude_top_face_stays_manifold():
    ctx, _ = make_ctx()
    fresh_scene()
    cube = add_cube(ctx)
    before = mesh_checksum(cube)
    r = ctx.registry.execute(ctx, "mesh.extrude_faces", {
        "object": "Cube",
        "selector": dict(TOP_BOX, normal_direction=[0, 0, 1], min_dot=0.9),
        "distance": 0.5, "direction": "normal"})
    assert r.ok, r.to_dict()
    assert r.data["faces_selected"] == 1
    delta = r.data["topology_delta"]
    assert delta["faces"]["delta"] == 4  # 6 -> 10 (4 side walls + cap)
    assert mesh_checksum(cube) != before
    topo = ctx.registry.execute(ctx, "mesh.topology", {"object": "Cube"})
    assert topo.data["closed_manifold"] is True, topo.data
    assert topo.data["euler_characteristic"] == 2


def test_extrude_empty_selector_is_error_and_leaves_geometry():
    ctx, _ = make_ctx()
    fresh_scene()
    cube = add_cube(ctx)
    before = mesh_checksum(cube)
    r = ctx.registry.execute(ctx, "mesh.extrude_faces", {
        "object": "Cube",
        "selector": {"kind": "sphere", "center": [50, 50, 50], "radius": 1.0},
        "distance": 0.5})
    assert not r.ok
    assert r.error["code"] == "E_PRECONDITIONS"
    assert mesh_checksum(cube) == before


def test_extrude_custom_direction_requires_vector():
    ctx, _ = make_ctx()
    fresh_scene()
    add_cube(ctx)
    r = ctx.registry.execute(ctx, "mesh.extrude_faces", {
        "object": "Cube", "selector": TOP_BOX,
        "distance": 0.5, "direction": "custom"})
    assert not r.ok
    assert r.error["code"] == "E_PRECONDITIONS"


def test_inset_top_face():
    ctx, _ = make_ctx()
    fresh_scene()
    cube = add_cube(ctx)
    r = ctx.registry.execute(ctx, "mesh.inset_faces", {
        "object": "Cube", "selector": TOP_BOX, "thickness": 0.3})
    assert r.ok, r.to_dict()
    assert r.data["faces_selected"] == 1
    assert r.data["topology_delta"]["faces"]["delta"] == 4  # border ring
    topo = ctx.registry.execute(ctx, "mesh.topology", {"object": "Cube"})
    assert topo.data["closed_manifold"] is True


# ---------------------------------------------------------------------------
# bridge / subdivide
# ---------------------------------------------------------------------------

CUP_A_BOX = {"kind": "box", "min": [-4.5, -1.5, 0.5], "max": [-1.5, 1.5, 1.5]}
# second cup is raised by 1.0 (offset_z), so its rim sits at z=2
CUP_B_BOX = {"kind": "box", "min": [1.5, -1.5, 1.5], "max": [4.5, 1.5, 2.5]}


def test_bridge_two_compatible_loops():
    ctx, _ = make_ctx()
    fresh_scene()
    cups = add_two_cups(ctx, offset_z=1.0)
    assert mesh_checksum(cups)[2] == 10  # 5 faces per cup
    r = ctx.registry.execute(ctx, "mesh.bridge_loops", {
        "object": "Cups", "selector_a": CUP_A_BOX, "selector_b": CUP_B_BOX})
    assert r.ok, r.to_dict()
    assert r.data["loop_edges"] == 4
    assert r.data["topology_delta"]["faces"]["delta"] == 4
    topo = ctx.registry.execute(ctx, "mesh.topology", {"object": "Cups"})
    assert topo.data["closed_manifold"] is True, topo.data
    assert topo.data["components"] == 1
    assert topo.data["euler_characteristic"] == 2
    assert topo.data["degenerate_faces"] == 0, topo.data


def test_bridge_unequal_loops_refused():
    ctx, _ = make_ctx()
    fresh_scene()
    cups = add_two_cups(ctx, offset_z=1.0)
    before = mesh_checksum(cups)
    # a narrow box catches exactly 2 of cup B's 4 rim edges (rim at z=2):
    # midpoints (3,-1,2) and (2,0,2) fall inside; (3,1,2) and (4,0,2) do not
    r = ctx.registry.execute(ctx, "mesh.bridge_loops", {
        "object": "Cups", "selector_a": CUP_A_BOX,
        "selector_b": {"kind": "box", "min": [1.5, -1.5, 1.5],
                       "max": [3.5, 0.5, 2.5]}})
    assert not r.ok
    assert r.error["code"] == "E_PRECONDITIONS"
    assert "incompatible" in r.error["message"]
    assert mesh_checksum(cups) == before


def test_subdivide_grid_fill():
    ctx, _ = make_ctx()
    fresh_scene()
    add_cube(ctx)
    r = ctx.registry.execute(ctx, "mesh.subdivide_edges", {
        "object": "Cube", "cuts": 1, "use_grid_fill": True})
    assert r.ok, r.to_dict()
    assert r.data["topology_delta"]["faces"]["after"] == 24  # 6 quads -> 4 each


def test_subdivide_edge_percent_places_loop():
    ctx, _ = make_ctx()
    fresh_scene()
    cube = add_cube(ctx)
    r = ctx.registry.execute(ctx, "mesh.subdivide_edges", {
        "object": "Cube",
        "selector": {"kind": "box", "min": [-1.1, -1.1, -1.1],
                     "max": [1.1, 1.1, 1.1]},
        "cuts": 1, "edge_percent": 0.25})
    assert r.ok, r.to_dict()
    # vertical edges subdivided at 25% -> new vertex rings at z = -0.5
    zs = {round(v.co.z, 3) for v in cube.data.vertices}
    assert -0.5 in zs, zs


# ---------------------------------------------------------------------------
# transform / symmetrize / topology
# ---------------------------------------------------------------------------

def test_transform_region_moves_only_selected():
    ctx, _ = make_ctx()
    fresh_scene()
    cube = add_cube(ctx)
    before = {tuple(round(c, 4) for c in v.co) for v in cube.data.vertices}
    r = ctx.registry.execute(ctx, "mesh.transform_region", {
        "object": "Cube",
        "selector": {"kind": "box", "min": [0, -2, -2], "max": [2, 2, 2]},
        "mode": "translate", "vector": [0, 0, 1]})
    assert r.ok, r.to_dict()
    assert r.data["vertices_selected"] == 4
    assert r.data["moved"] == 4
    after = {tuple(round(c, 4) for c in v.co) for v in cube.data.vertices}
    moved = {c for c in after if c not in before}
    assert len(moved) == 4
    # the +x side (x=1) was raised by 1: its z values moved 0->1... the
    # cube's +x vertices sit at z=-1 and z=+1, so after +1 they are 0 and 2
    assert all(c[0] == 1.0 for c in moved)
    assert all(c[2] in (0.0, 2.0) for c in moved), moved
    # topology unchanged by a rigid transform
    assert r.data["topology_delta"]["faces"]["delta"] == 0


def test_symmetrize_restores_bilateral_symmetry():
    ctx, _ = make_ctx()
    fresh_scene()
    cube = add_cube(ctx)
    # break symmetry: push the +x side out
    for v in cube.data.vertices:
        if v.co.x > 0:
            v.co.x += 0.4
    cube.data.update()
    score_before = ctx.registry.execute(
        ctx, "mesh.symmetry", {"object": "Cube"})
    assert score_before.data["symmetry_score"] < 1.0
    r = ctx.registry.execute(ctx, "mesh.symmetrize", {
        "object": "Cube", "axis": "x", "tolerance": 0.5})
    assert r.ok, r.to_dict()
    assert r.data["pairs"] == 4
    assert r.data["symmetry_score_after"] == 1.0, r.data
    # topology untouched
    assert r.data["topology_delta"]["vertices"]["delta"] == 0


def test_topology_report_open_box():
    ctx, _ = make_ctx()
    fresh_scene()
    add_two_cups(ctx)  # no offset: coplanar rims, both open
    r = ctx.registry.execute(ctx, "mesh.topology", {"object": "Cups"})
    assert r.ok
    d = r.data
    assert d["components"] == 2
    assert d["boundary_edges"] == 8  # 4 rim edges per cup
    assert d["closed_manifold"] is False


def test_inspect_includes_deep_topology_keys():
    ctx, _ = make_ctx()
    fresh_scene()
    add_cube(ctx)
    r = ctx.registry.execute(ctx, "mesh.inspect", {"object": "Cube"})
    assert r.ok
    topo = r.data["topology"]
    for key in ("components", "boundary_edges", "wire_edges",
                "degenerate_faces", "euler_characteristic"):
        assert key in topo, f"missing {key}"
    assert topo["components"] == 1
    assert topo["euler_characteristic"] == 2


# ---------------------------------------------------------------------------
# plans
# ---------------------------------------------------------------------------

def _head_plan_payload():
    return {
        "title": "Stylized head base",
        "components": [
            {"name": "cranium", "role": "skull mass",
             "target_dimensions": {"x": 1.44, "y": 1.48, "z": 1.2},
             "position": [0, 0, 1.5], "symmetry": "x"},
            {"name": "jaw", "role": "lower face mass",
             "target_dimensions": {"x": 1.04, "y": 1.1, "z": 0.5},
             "position": [0, 0, 0.5], "symmetry": "x"},
            {"name": "chin", "role": "forward projection",
             "position": [0, -0.6, 0.4], "symmetry": "x"},
            {"name": "neck", "role": "open connection rim",
             "target_dimensions": {"x": 0.64, "y": 0.6, "z": 0.2}},
        ],
        "stages": [
            {"name": "construct",
             "operations": ["mesh.loft", "mesh.symmetrize"]},
            {"name": "refine",
             "operations": ["mesh.extrude_faces"],
             "depends_on": ["construct"]},
            {"name": "evaluate",
             "operations": ["plan.check"], "depends_on": ["refine"]},
        ],
        "criteria": [
            {"metric": "height", "target": 2.15, "tolerance": 0.05},
            {"metric": "width", "target": 1.44, "tolerance": 0.05},
            {"metric": "symmetry_score", "target": 1.0, "tolerance": 0.02},
            {"metric": "components", "target": 1, "tolerance": 0},
        ],
    }


def test_plan_set_get_roundtrip():
    ctx, _ = make_ctx()
    fresh_scene()
    r = ctx.registry.execute(ctx, "plan.get", {})
    assert r.ok and r.data["plan"] is None and "hint" in r.data
    r = ctx.registry.execute(ctx, "plan.set", _head_plan_payload())
    assert r.ok, r.to_dict()
    assert r.data["components"] == 4
    assert r.data["stages"] == 3
    assert r.data["criteria"] == 4
    r = ctx.registry.execute(ctx, "plan.get", {})
    assert r.ok and r.data["plan"]["title"] == "Stylized head base"


def test_plan_set_rejects_invalid():
    ctx, _ = make_ctx()
    fresh_scene()
    bad = _head_plan_payload()
    bad["criteria"] = [{"metric": "good_vibes", "target": 1.0}]
    r = ctx.registry.execute(ctx, "plan.set", bad)
    assert not r.ok
    assert r.error["code"] == "E_VALIDATION"
    # criterion with both target forms
    bad2 = _head_plan_payload()
    bad2["criteria"] = [{"metric": "height", "target": 1.0,
                         "target_bool": True}]
    r = ctx.registry.execute(ctx, "plan.set", bad2)
    assert not r.ok


def test_plan_check_requires_plan():
    ctx, _ = make_ctx()
    fresh_scene()
    add_cube(ctx)
    r = ctx.registry.execute(ctx, "plan.check", {"object": "Cube"})
    assert not r.ok
    assert r.error["code"] == "E_PRECONDITIONS"


def test_plan_check_passes_and_fails_honestly():
    ctx, _ = make_ctx()
    fresh_scene()
    add_cube(ctx, size=2.0)  # dimensions 2 x 2 x 2
    ctx.registry.execute(ctx, "plan.set", {
        "title": "cube check",
        "criteria": [
            {"metric": "height", "target": 2.0, "tolerance": 0.01},
            {"metric": "width", "target": 2.0, "tolerance": 0.01},
            {"metric": "components", "target": 1, "tolerance": 0},
            {"metric": "closed_manifold", "target_bool": True},
        ]})
    r = ctx.registry.execute(ctx, "plan.check", {"object": "Cube"})
    assert r.ok, r.to_dict()
    assert r.data["passed"] is True, r.data["results"]
    assert r.data["evaluation_id"]
    # now a plan that cannot pass
    ctx.registry.execute(ctx, "plan.set", {
        "title": "cube check 2",
        "criteria": [{"metric": "height", "target": 9.0, "tolerance": 0.1}]})
    r = ctx.registry.execute(ctx, "plan.check", {"object": "Cube"})
    assert r.ok
    assert r.data["passed"] is False
    assert r.data["results"][0]["status"] == "measured"
    assert abs(r.data["results"][0]["delta"] + 7.0) < 1e-6
    # the failing check is recorded in project state as an evaluation
    assert any(e["kind"] == "plan_check" for e in ctx.project.evaluations)


def test_plan_persists_in_project_state():
    ctx, project_dir = make_ctx()
    fresh_scene()
    ctx.registry.execute(ctx, "plan.set", _head_plan_payload())
    reloaded = ProjectState.load(project_dir)
    assert reloaded.plan is not None
    assert reloaded.plan["title"] == "Stylized head base"


# ---------------------------------------------------------------------------
# end-to-end: stylized head base (Milestone 2 demonstration)
# ---------------------------------------------------------------------------

import math  # noqa: E402


def _ellipse_ring(rx, ry, z, n=16):
    return [[rx * math.cos(2 * math.pi * k / n),
             ry * math.sin(2 * math.pi * k / n), z] for k in range(n)]


HEAD_PROFILES = [
    _ellipse_ring(0.32, 0.30, 0.00),   # neck rim (open)
    _ellipse_ring(0.52, 0.55, 0.45),   # jaw
    _ellipse_ring(0.66, 0.68, 0.95),   # cheeks
    _ellipse_ring(0.72, 0.74, 1.55),   # cranium
    _ellipse_ring(0.40, 0.42, 2.15),   # crown
]


def test_head_base_end_to_end():
    """Construct -> inspect -> measure vs plan -> targeted refinement ->
    failed refinement must not corrupt -> checkpoint."""
    ctx, project_dir = make_ctx()
    fresh_scene()

    # 1. plan
    r = ctx.registry.execute(ctx, "plan.set", _head_plan_payload())
    assert r.ok, r.to_dict()

    # 2. construct: loft the head base (open neck rim, capped crown)
    r = ctx.registry.execute(ctx, "mesh.loft", {
        "profiles": HEAD_PROFILES, "name": "HeadBase", "cap_end": True})
    assert r.ok, r.to_dict()
    assert r.data["structure_verified"] is True
    head = bpy.data.objects["HeadBase"]

    # 3. inspect topology: one component, open neck rim = 16 boundary edges
    topo = ctx.registry.execute(ctx, "mesh.topology", {"object": "HeadBase"})
    assert topo.ok
    assert topo.data["components"] == 1
    assert topo.data["boundary_edges"] == 16, topo.data
    assert topo.data["non_manifold_edges"] == 0

    # 4. enforce symmetry (loft rings are already symmetric; verify and
    #    report honestly rather than assume)
    r = ctx.registry.execute(ctx, "mesh.symmetrize", {
        "object": "HeadBase", "axis": "x", "tolerance": 0.01})
    assert r.ok, r.to_dict()
    assert r.data["symmetry_score_after"] >= 0.99, r.data

    # 5. targeted refinement: project the chin forward (-Y is front)
    accepted = mesh_checksum(head)
    r = ctx.registry.execute(ctx, "mesh.extrude_faces", {
        "object": "HeadBase",
        "selector": {"kind": "sphere", "center": [0.0, -0.6, 0.5],
                     "radius": 0.45},
        "distance": 0.12, "direction": "custom", "vector": [0, -1, 0]})
    assert r.ok, r.to_dict()
    assert r.data["faces_selected"] > 0
    assert mesh_checksum(head) != accepted
    chin_accepted = mesh_checksum(head)
    # refinement kept the surface manifold (neck rim still the only border)
    topo = ctx.registry.execute(ctx, "mesh.topology", {"object": "HeadBase"})
    assert topo.data["boundary_edges"] == 16, topo.data
    assert topo.data["non_manifold_edges"] == 0, topo.data

    # 6. failed refinement: selector matches nothing -> error envelope and
    #    the accepted geometry is byte-identical afterwards
    r = ctx.registry.execute(ctx, "mesh.extrude_faces", {
        "object": "HeadBase",
        "selector": {"kind": "sphere", "center": [50, 50, 50], "radius": 1.0},
        "distance": 0.2})
    assert not r.ok
    assert mesh_checksum(head) == chin_accepted

    # 7. evaluate against the plan
    r = ctx.registry.execute(ctx, "plan.check", {"object": "HeadBase",
                                                  "axis": "x"})
    assert r.ok, r.to_dict()
    assert r.data["passed"] is True, r.data["results"]
    assert r.data["n_unmeasured"] == 0

    # 8. checkpoint the accepted progress
    r = ctx.registry.execute(ctx, "checkpoint.save",
                             {"label": "head_base_v1"})
    assert r.ok, r.to_dict()
    cp_id = r.data["id"]
    listing = ctx.registry.execute(ctx, "checkpoint.list", {})
    assert any(cp["id"] == cp_id for cp in listing.data["checkpoints"])
    assert os.path.exists(r.data["blend_path"])


def main():
    print(f"blender {bpy.app.version_string} — construction ops integration")
    check("catalog_includes_construction_ops",
          test_catalog_includes_construction_ops)
    check("loft_capped_is_closed_manifold", test_loft_capped_is_closed_manifold)
    check("loft_open_ends_have_boundary", test_loft_open_ends_have_boundary)
    check("loft_rejects_mismatched_rings",
          test_loft_rejects_mismatched_rings_without_creating_object)
    check("loft_deterministic", test_loft_deterministic)
    check("extrude_top_face_stays_manifold",
          test_extrude_top_face_stays_manifold)
    check("extrude_empty_selector_safe",
          test_extrude_empty_selector_is_error_and_leaves_geometry)
    check("extrude_custom_direction_requires_vector",
          test_extrude_custom_direction_requires_vector)
    check("inset_top_face", test_inset_top_face)
    check("bridge_two_compatible_loops", test_bridge_two_compatible_loops)
    check("bridge_unequal_loops_refused", test_bridge_unequal_loops_refused)
    check("subdivide_grid_fill", test_subdivide_grid_fill)
    check("subdivide_edge_percent_places_loop",
          test_subdivide_edge_percent_places_loop)
    check("transform_region_moves_only_selected",
          test_transform_region_moves_only_selected)
    check("symmetrize_restores_bilateral_symmetry",
          test_symmetrize_restores_bilateral_symmetry)
    check("topology_report_open_box", test_topology_report_open_box)
    check("inspect_includes_deep_topology_keys",
          test_inspect_includes_deep_topology_keys)
    check("plan_set_get_roundtrip", test_plan_set_get_roundtrip)
    check("plan_set_rejects_invalid", test_plan_set_rejects_invalid)
    check("plan_check_requires_plan", test_plan_check_requires_plan)
    check("plan_check_passes_and_fails_honestly",
          test_plan_check_passes_and_fails_honestly)
    check("plan_persists_in_project_state",
          test_plan_persists_in_project_state)
    check("head_base_end_to_end", test_head_base_end_to_end)

    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} construction "
          f"integration checks passed")
    if failed:
        print("FAILED:", ", ".join(failed))
        sys.exit(1)


main()