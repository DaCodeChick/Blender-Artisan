"""Milestone-2 construction operations: structured mesh building,
topology-aware refinement, and construction plans.

Registered into the same OperationRegistry as the Milestone-1 ops — the
agent-facing surface stays the generic seven tools (discover/describe/
execute/inspect/evaluate/checkpoint/finish); these operations are simply
more of the catalog, found through `discover`.

Division of labour (unchanged from Milestone 1):
  * geometry algorithms live in the pure engine modules (`loft`,
    `selection`, `topology`, `mirror`, `transform`) and are unit-tested
    without bpy;
  * this module only adapts them to bmesh on the main thread.

Region identification always uses *spatial selectors* (sphere/box, optional
normal-direction filter) — never vertex/face indices, which are unstable
across topology-changing operations.

Safety contract for every mutating operation:
  * parameters are schema-validated by the registry *and* semantically
    validated here before any mutation;
  * an empty selection is an error, never a silent no-op;
  * bmesh work happens on a copy — the object's mesh data is only replaced
    after every step succeeded, so a failed refinement cannot corrupt
    earlier accepted geometry;
  * results carry a `topology_delta` (vertex/edge/face/component counts
    before -> after) so topology changes are reported, per operation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import bpy
import bmesh
from mathutils import Vector

from ..core.errors import ExecutionError, PreconditionsError, ValidationError
from ..core.params import ParamGroup, ParamSpec
from ..core.plan import (AcceptanceCriterion, ALL_METRICS, ConstructionPlan,
                         PlanComponent, PlanError, PlanStage)
from ..core.registry import Operation, OperationRegistry
from ..engine import loft as loft_engine
from ..engine import metrics as gm
from ..engine import mirror as mirror_engine
from ..engine import selection as sel_engine
from ..engine import topology as topo_engine
from ..engine import transform as xf_engine
from .register_ops import (_finish_mesh, _obj_spec, _positions_normals,
                           _write_back)
from .services import BlenderContext

# ---------------------------------------------------------------------------
# shared parameter specs
# ---------------------------------------------------------------------------


def _vec3_prop(name: str, description: str, required: bool = False) -> ParamSpec:
    return ParamSpec(
        name=name, type="array",
        items=ParamSpec(name="c", type="number", min=-100000, max=100000),
        min_items=3, max_items=3, description=description, required=required)


def _props(*specs: ParamSpec) -> Dict[str, ParamSpec]:
    """Build the name->spec mapping ParamSpec.properties requires."""
    return {s.name: s for s in specs}


def _selector_spec(name: str, required: bool = True,
                   description: str = "Spatial region selector.",
                   allow_normal_filter: bool = True) -> ParamSpec:
    """Typed selector object. Semantic validation (sphere needs center+
    radius, box needs min<=max, ...) happens in the handler via
    `engine.selection.validate_selector`. When `allow_normal_filter` is
    False the schema omits the face-only normal-filter properties."""
    props = [
        ParamSpec(name="kind", type="enum", enum=["sphere", "box"],
                  required=True, description="Region shape."),
        _vec3_prop("center", "Sphere center (kind=sphere)."),
        ParamSpec(name="radius", type="number", min=1e-6, max=1e6,
                  description="Sphere radius (kind=sphere)."),
        _vec3_prop("min", "Box corner minimum (kind=box)."),
        _vec3_prop("max", "Box corner maximum (kind=box)."),
    ]
    if allow_normal_filter:
        props += [
            _vec3_prop("normal_direction",
                       "Optional face filter: keep faces whose normal points "
                       "roughly along this direction (face-selection ops only)."),
            ParamSpec(name="min_dot", type="number", min=-1.0, max=1.0,
                      description="Minimum dot(normal, normal_direction) to "
                                  "keep a face (default 0.0)."),
        ]
    return ParamSpec(
        name=name, type="object", required=required, description=description,
        properties=_props(*props))


def _resolve_selector(p: dict, key: str = "selector",
                      allow_normal_filter: bool = True) -> dict:
    raw = p.get(key)
    if raw is None:
        raise PreconditionsError(f"parameter {key!r} is required")
    try:
        sel = sel_engine.validate_selector(dict(raw))
    except ValueError as exc:
        raise PreconditionsError(f"invalid {key}: {exc}") from exc
    if not allow_normal_filter and (sel.get("normal_direction") is not None
                                    or sel.get("min_dot") is not None):
        raise PreconditionsError(
            f"{key}: normal_direction/min_dot only apply to face-selection "
            f"operations, not to {key} here")
    return sel


def _bm_from_obj(obj) -> bmesh.BMesh:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    # Blender 5.3.1: index_update() alone does NOT enable indexed access
    # (bm.faces[i] raises "outdated internal index table"); the sequences
    # also need ensure_lookup_table().
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm


def _mesh_structures(obj) -> Tuple[List[float], List[Tuple[int, int]],
                                   List[List[int]]]:
    """(positions, edges, faces) plain-python views of mesh data."""
    me = obj.data
    positions = [0.0] * (len(me.vertices) * 3)
    for i, v in enumerate(me.vertices):
        positions[3 * i:3 * i + 3] = (v.co.x, v.co.y, v.co.z)
    edges = [(e.vertices[0], e.vertices[1]) for e in me.edges]
    faces = [list(poly.vertices) for poly in me.polygons]
    return positions, edges, faces


def _snapshot(obj) -> dict:
    """Counts + components for topology-delta reporting."""
    positions, edges, faces = _mesh_structures(obj)
    return {
        "vertices": len(positions) // 3,
        "edges": len(edges),
        "faces": len(faces),
        "components": topo_engine.components(len(positions) // 3, edges),
    }


def _delta(before: dict, after: dict) -> dict:
    return {k: {"before": before[k], "after": after[k],
                "delta": after[k] - before[k]}
            for k in ("vertices", "edges", "faces", "components")}


def _write_bmesh(obj, bm: bmesh.BMesh) -> None:
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def _bmesh_faces(bm: bmesh.BMesh) -> List[List[int]]:
    return [[v.index for v in f.verts] for f in bm.faces]


def _bmesh_positions(bm: bmesh.BMesh) -> List[float]:
    return [c for v in bm.verts for c in (v.co.x, v.co.y, v.co.z)]


def _select_bm_faces(bm: bmesh.BMesh, sel: dict) -> List[bmesh.types.BMFace]:
    positions = _bmesh_positions(bm)
    faces = _bmesh_faces(bm)
    idx = sel_engine.select_faces(positions, faces, sel)
    return [bm.faces[i] for i in idx]


def _select_bm_verts(bm: bmesh.BMesh, sel: dict) -> List[bmesh.types.BMVert]:
    positions = _bmesh_positions(bm)
    idx = sel_engine.select_vertices(positions, sel)
    return [bm.verts[i] for i in idx]


def _select_bm_edges(bm: bmesh.BMesh, sel: dict) -> List[bmesh.types.BMEdge]:
    positions = _bmesh_positions(bm)
    edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges]
    idx = sel_engine.select_edges(positions, edges, sel)
    return [bm.edges[i] for i in idx]


def _record(ctx: BlenderContext, obj, label: str) -> str:
    ctx.project.new_revision(label=label)
    ctx.project.save()
    return ctx.project.current_revision


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

def register_construction_ops(reg: OperationRegistry) -> None:
    _register_construction_mesh_ops(reg)
    _register_plan_ops(reg)


# -- mesh construction / refinement ------------------------------------------

def _register_construction_mesh_ops(reg: OperationRegistry) -> None:
    reg.register(Operation(
        name="mesh.loft",
        summary="Build a connected surface through cross-section profiles.",
        description="Lofts (skins) a connected mesh through a stack of "
                    "cross-section rings, bottom to top. All rings must have "
                    "the same point count (>= 3); side walls are bridged with "
                    "Blender's bridge_loops facility and ends can be capped "
                    "with n-gon faces. Deterministic: same profiles -> same "
                    "mesh. The result is verified against the expected "
                    "vertex/face structure before it is accepted.",
        params=ParamGroup([
            ParamSpec(name="profiles", type="array",
                      items=ParamSpec(name="ring", type="array",
                                      items=_vec3_prop("p", "point xyz"),
                                      min_items=3, max_items=64),
                      min_items=2, max_items=64,
                      description="Ordered cross-section rings; each ring is "
                                  ">= 3 points and every ring must have the "
                                  "same point count."),
            ParamSpec(name="name", type="string", default="Loft",
                      description="Object name."),
            ParamSpec(name="cap_start", type="boolean", default=False,
                      description="Cap the bottom ring with an n-gon face."),
            ParamSpec(name="cap_end", type="boolean", default=False,
                      description="Cap the top ring with an n-gon face."),
            ParamSpec(name="smooth", type="boolean", default=True,
                      description="Smooth shading."),
            ParamSpec(name="closed", type="boolean", default=True,
                      description="True (default): rings are closed loops "
                                  "(wrap edge between first and last point). "
                                  "False: rings are open polylines (garment "
                                  "sheets, e.g. a cape) bridged without "
                                  "wrap; caps are then invalid."),
        ]),
        tags=["mesh", "loft", "construction", "profiles", "cross-section",
              "connected", "structure"],
        handler=_op_loft,
    ))

    reg.register(Operation(
        name="mesh.extrude_faces",
        summary="Extrude the faces identified by a spatial selector.",
        description="Selects faces whose centroid lies inside the selector "
                    "(optionally filtered by normal direction) and extrudes "
                    "them by `distance` along `direction` ('normal' = average "
                    "normal of the selected faces, 'custom' = `vector`). The "
                    "original faces are removed so the result stays manifold. "
                    "An empty selection is an error and changes nothing.",
        params=ParamGroup([
            _obj_spec(),
            _selector_spec("selector", description="Faces to extrude."),
            ParamSpec(name="distance", type="number", min=-1000.0, max=1000.0,
                      required=True, description="Extrusion distance (signed "
                                                 "along the direction)."),
            ParamSpec(name="direction", type="enum", enum=["normal", "custom"],
                      default="normal", description="Extrusion direction mode."),
            _vec3_prop("vector", "Extrusion direction (direction='custom')."),
        ]),
        tags=["mesh", "extrude", "faces", "region", "construction",
              "topology"],
        handler=_op_extrude_faces,
    ))

    reg.register(Operation(
        name="mesh.inset_faces",
        summary="Inset the faces identified by a spatial selector.",
        description="Insets selected faces (centroid inside selector, "
                    "optional normal filter) creating a border ring. "
                    "mode='region' insets the whole selection as one region; "
                    "mode='individual' insets each face separately. Empty "
                    "selection is an error and changes nothing.",
        params=ParamGroup([
            _obj_spec(),
            _selector_spec("selector", description="Faces to inset."),
            ParamSpec(name="thickness", type="number", min=1e-6, max=1000.0,
                      required=True, description="Border ring width."),
            ParamSpec(name="depth", type="number", min=-1000.0, max=1000.0,
                      default=0.0, description="Inward/outward offset of the "
                                               "inner face."),
            ParamSpec(name="mode", type="enum", enum=["region", "individual"],
                      default="region",
                      description="Inset the selection as one region or per "
                                  "face."),
        ]),
        tags=["mesh", "inset", "faces", "region", "construction",
              "topology"],
        handler=_op_inset_faces,
    ))

    reg.register(Operation(
        name="mesh.bridge_loops",
        summary="Bridge two compatible boundary edge loops.",
        description="Selects boundary edges (used by exactly one face) whose "
                    "midpoints fall inside selector_a and selector_b, and "
                    "bridges them with Blender's bridge_loops facility. Both "
                    "loops must be non-empty and have equal edge counts — "
                    "unequal loops bridge into non-manifold garbage, so the "
                    "operation refuses instead (verified against Blender "
                    "5.3.1).",
        params=ParamGroup([
            _obj_spec(),
            _selector_spec("selector_a", description="First loop region.",
                           allow_normal_filter=False),
            _selector_spec("selector_b", description="Second loop region.",
                           allow_normal_filter=False),
        ]),
        tags=["mesh", "bridge", "loops", "edges", "construction",
              "topology"],
        handler=_op_bridge_loops,
    ))

    reg.register(Operation(
        name="mesh.subdivide_edges",
        summary="Subdivide edges with controlled cuts and loop placement.",
        description="Subdivides the selected edges (edges whose midpoint is "
                    "inside the selector, or all edges when no selector is "
                    "given). `cuts` adds edge loops; `use_grid_fill` splits "
                    "faces into quads; `edge_percent` places the new loop at "
                    "a fixed fraction along each selected edge — explicit "
                    "edge-loop placement control.",
        params=ParamGroup([
            _obj_spec(),
            ParamSpec(name="selector", type="object", required=False,
                      description="Region of edges to subdivide; omit for all "
                                  "edges.",
                      properties=_props(
                          ParamSpec(name="kind", type="enum",
                                    enum=["sphere", "box"], required=True),
                          _vec3_prop("center", "Sphere center."),
                          ParamSpec(name="radius", type="number", min=1e-6,
                                    max=1e6),
                          _vec3_prop("min", "Box min corner."),
                          _vec3_prop("max", "Box max corner."),
                      )),
            ParamSpec(name="cuts", type="integer", min=1, max=64, default=1,
                      description="Number of cut loops per edge."),
            ParamSpec(name="use_grid_fill", type="boolean", default=False,
                      description="Fill subdivided faces with a quad grid."),
            ParamSpec(name="smooth", type="number", min=0.0, max=1.0,
                      default=0.0, description="Smoothing factor of new "
                                               "geometry."),
            ParamSpec(name="edge_percent", type="number", min=0.001,
                      max=0.999, required=False,
                      description="Place the first cut loop at this fraction "
                                  "along each selected edge (0..1)."),
        ]),
        tags=["mesh", "subdivide", "edges", "loops", "construction",
              "topology"],
        handler=_op_subdivide_edges,
    ))

    reg.register(Operation(
        name="mesh.transform_region",
        summary="Rigid transform (translate/rotate/scale) of a selected region.",
        description="Applies a rigid transform to the vertices whose positions "
                    "fall inside the selector. Vertices outside the region are "
                    "not touched. Rotation uses Rodrigues' formula about an "
                    "arbitrary axis through an arbitrary pivot; scale is "
                    "uniform about the pivot.",
        params=ParamGroup([
            _obj_spec(),
            _selector_spec("selector", description="Vertices to transform.",
                           allow_normal_filter=False),
            ParamSpec(name="mode", type="enum",
                      enum=["translate", "rotate", "scale"], required=True),
            _vec3_prop("vector", "Translation vector (mode=translate)."),
            ParamSpec(name="angle_deg", type="number", min=-3600.0,
                      max=3600.0, default=0.0,
                      description="Rotation angle in degrees (mode=rotate)."),
            _vec3_prop("axis", "Rotation axis (mode=rotate, default +Z).",
                       required=False),
            ParamSpec(name="scale", type="number", min=0.001, max=1000.0,
                      default=1.0, description="Uniform scale (mode=scale)."),
            _vec3_prop("pivot", "Pivot point for rotate/scale.",
                       required=False),
        ]),
        tags=["mesh", "transform", "region", "translate", "rotate", "scale",
              "construction"],
        handler=_op_transform_region,
    ))

    reg.register(Operation(
        name="mesh.symmetrize",
        summary="Enforce bilateral symmetry by pairing mirror vertices.",
        description="Pairs each vertex with the vertex at its mirror position "
                    "(within tolerance) and moves the pair to a symmetric "
                    "consensus: mode='average' moves both to the midpoint of "
                    "the mirror-consistent positions; mode='snap' takes exact "
                    "mirrored coordinates. Vertices without a partner are "
                    "reported as `unmatched` and left untouched — geometry is "
                    "never invented. Reports symmetry score before/after.",
        params=ParamGroup([
            _obj_spec(),
            ParamSpec(name="axis", type="enum", enum=["x", "y", "z"],
                      default="x", description="Mirror plane normal axis."),
            ParamSpec(name="tolerance", type="number", min=1e-5, max=1.0,
                      default=0.01, description="Mirror-partner match "
                                                "distance in world units."),
            ParamSpec(name="mode", type="enum", enum=["average", "snap"],
                      default="average"),
        ]),
        tags=["mesh", "symmetrize", "symmetry", "mirror", "character",
              "construction"],
        handler=_op_symmetrize,
    ))

    reg.register(Operation(
        name="mesh.topology",
        summary="Full topology report: components, boundaries, degenerates.",
        description="Detailed topology analysis: vertex/edge/face counts, "
                    "connected components, boundary edges, non-manifold and "
                    "wire edges, loose vertices, degenerate (zero-area) "
                    "faces, Euler characteristic, and closed-manifold "
                    "status. Use after every topology-changing operation to "
                    "verify the result.",
        params=ParamGroup([_obj_spec()]),
        tags=["mesh", "topology", "inspect", "components", "manifold",
              "boundary", "degenerate"],
        handler=_op_topology,
    ))


# -- plan ---------------------------------------------------------------------

def _register_plan_ops(reg: OperationRegistry) -> None:
    criterion_spec = ParamSpec(
        name="criteria", type="array",
        items=ParamSpec(name="criterion", type="object",
                        properties=_props(
                            ParamSpec(name="metric", type="enum",
                                      enum=list(ALL_METRICS), required=True,
                                      description="Measured quantity."),
                            ParamSpec(name="target", type="number",
                                      description="Numeric target value."),
                            ParamSpec(name="target_bool", type="boolean",
                                      description="Boolean target (for "
                                                  "closed_manifold)."),
                            ParamSpec(name="tolerance", type="number",
                                      min=0.0, max=1000.0, default=0.0,
                                      description="Absolute tolerance."),
                            ParamSpec(name="description", type="string",
                                      default=""),
                            ParamSpec(name="severity", type="enum",
                                      enum=["mandatory", "preference",
                                            "informational"],
                                      default="mandatory",
                                      description="Only mandatory criteria "
                                                  "gate acceptance."),
                            ParamSpec(name="view", type="string",
                                      default="",
                                      description="View role for "
                                                  "silhouette_iou."),
                            ParamSpec(name="landmark", type="string",
                                      default="",
                                      description="Landmark name for "
                                                  "landmark_gap."),
                        )),
        min_items=0, max_items=32,
        description="Measurable acceptance criteria checked against "
                    "measurements, never against opinions.")

    reg.register(Operation(
        name="plan.set",
        summary="Store the construction plan (components, stages, criteria).",
        description="Validates and stores a reusable geometric construction "
                    "plan in the project state: named components with intended "
                    "spatial relationships and dimensional targets, symmetry "
                    "requirements, ordered construction stages with "
                    "dependencies, and measurable acceptance criteria. Plans "
                    "persist across sessions and are checked with plan.check "
                    "against measured geometry.",
        params=ParamGroup([
            ParamSpec(name="title", type="string", required=True,
                      description="Plan title."),
            ParamSpec(name="components", type="array",
                      items=ParamSpec(name="component", type="object",
                                      properties=_props(
                                          ParamSpec(name="name", type="string",
                                                    required=True),
                                          ParamSpec(name="role", type="string",
                                                    default=""),
                                          ParamSpec(
                                              name="target_dimensions",
                                              type="object",
                                              properties=_props(
                                                  ParamSpec(name="x", type="number",
                                                            min=1e-6, max=1e6),
                                                  ParamSpec(name="y", type="number",
                                                            min=1e-6, max=1e6),
                                                  ParamSpec(name="z", type="number",
                                                            min=1e-6, max=1e6),
                                              )),
                                          _vec3_prop("position",
                                                     "Intended center."),
                                          ParamSpec(name="symmetry", type="enum",
                                                    enum=["x", "y", "z"],
                                                    description="Bilateral "
                                                                "symmetry "
                                                                "requirement."),
                                          ParamSpec(name="notes", type="string",
                                                    default=""),
                                          ParamSpec(name="references",
                                                    type="array",
                                                    items=ParamSpec(
                                                        name="r",
                                                        type="string"),
                                                    description="Reference "
                                                                "image ids "
                                                                "constraining "
                                                                "this "
                                                                "component."),
                                          ParamSpec(name="required_views",
                                                    type="array",
                                                    items=ParamSpec(
                                                        name="v",
                                                        type="string"),
                                                    description="View roles "
                                                                "this "
                                                                "component "
                                                                "must be "
                                                                "verifiable "
                                                                "from."),
                                          ParamSpec(name="silhouette_tolerance",
                                                    type="number",
                                                    min=0.0, max=1.0,
                                                    description="Silhouette "
                                                                "IoU floor "
                                                                "(0=unset)."),
                                          ParamSpec(name="landmark_targets",
                                                    type="array",
                                                    items=ParamSpec(
                                                        name="l",
                                                        type="string"),
                                                    description="Landmarks "
                                                                "this "
                                                                "component "
                                                                "owns."),
                                      )),
                      min_items=0, max_items=32,
                      description="Named components of the intended shape."),
            ParamSpec(name="stages", type="array",
                      items=ParamSpec(name="stage", type="object",
                                      properties=_props(
                                          ParamSpec(name="name", type="string",
                                                    required=True),
                                          ParamSpec(
                                              name="operations", type="array",
                                              items=ParamSpec(name="op",
                                                               type="string"),
                                              min_items=1, max_items=32),
                                          ParamSpec(
                                              name="depends_on", type="array",
                                              items=ParamSpec(name="dep",
                                                               type="string"),
                                              min_items=0, max_items=32),
                                          ParamSpec(name="note", type="string",
                                                    default=""),
                                          ParamSpec(name="component",
                                                    type="string",
                                                    description="Component "
                                                                "this stage "
                                                                "builds."),
                                      )),
                      min_items=0, max_items=32,
                      description="Ordered construction stages."),
            criterion_spec,
        ]),
        tags=["plan", "construction", "components", "stages", "criteria",
              "acceptance"],
        handler=_op_plan_set,
    ))

    reg.register(Operation(
        name="plan.get",
        summary="Return the current construction plan.",
        description="Returns the stored plan (or null with a hint when none "
                    "is set).",
        params=ParamGroup([]),
        tags=["plan", "construction", "inspect"],
        handler=_op_plan_get,
    ))

    reg.register(Operation(
        name="plan.check",
        summary="Measure an object and evaluate it against the plan criteria.",
        description="Measures the target object (dimensions, volume, surface "
                    "area, mirror symmetry, topology) and evaluates every "
                    "plan criterion against the measurements. Unmeasurable "
                    "criteria are reported as `unmeasured`, never silently "
                    "passed. The report is recorded in project state as an "
                    "evaluation.",
        params=ParamGroup([
            _obj_spec(),
            ParamSpec(name="axis", type="enum", enum=["x", "y", "z"],
                      default="x", description="Symmetry axis to measure."),
            ParamSpec(name="symmetry_tolerance", type="number", min=1e-5,
                      max=1.0, default=0.01,
                      description="Symmetry match quantization."),
            ParamSpec(name="silhouettes", type="object",
                      description="Optional measured silhouette IoU per "
                                  "view role, e.g. {\"front\": 0.93}. "
                                  "Omitted views stay unmeasured."),
            ParamSpec(name="landmark_gaps", type="object",
                      description="Optional measured landmark gaps per "
                                  "landmark name, e.g. {\"top\": 0.02}."),
        ]),
        tags=["plan", "construction", "evaluate", "criteria", "measure",
              "acceptance"],
        handler=_op_plan_check,
    ))


# ---------------------------------------------------------------------------
# handlers: construction
# ---------------------------------------------------------------------------

def _build_loft(ctx: BlenderContext, rings: List[List[tuple]], name: str,
                cap_start: bool, cap_end: bool, smooth: bool,
                closed: bool = True) -> dict:
    """Build and verify a lofted object from validated rings.

    Shared by ``mesh.loft`` and ``mesh.loft_contour`` (contour-driven
    cross-sections reuse the exact same bmesh construction path — there
    is no second geometry engine). Raises ExecutionError if the produced
    structure does not match the deterministic expectation.
    """
    ring_size = len(rings[0])
    expected = loft_engine.loft_face_indices(
        ring_size, len(rings), cap_start=cap_start, cap_end=cap_end,
        closed=closed)

    bm = bmesh.new()
    try:
        ring_verts: List[List[bmesh.types.BMVert]] = []
        for ring in rings:
            ring_verts.append([bm.verts.new(pt) for pt in ring])
        span = ring_size if closed else ring_size - 1
        ring_edges: List[List[bmesh.types.BMEdge]] = []
        for rv in ring_verts:
            ring_edges.append([
                bm.edges.new((rv[k], rv[(k + 1) % ring_size] if closed
                              else rv[k + 1]))
                for k in range(span)])
        # side walls: Blender's established bridging facility
        for i in range(len(ring_verts) - 1):
            bmesh.ops.bridge_loops(bm, edges=ring_edges[i] + ring_edges[i + 1])
        # caps: n-gon faces from the ordered ring vertices
        if cap_start:
            bm.faces.new(list(reversed(ring_verts[0])))
        if cap_end:
            bm.faces.new(ring_verts[-1])
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        # verify the produced structure matches the deterministic expectation
        if len(bm.verts) != expected["vertex_count"] or \
                len(bm.faces) != expected["face_count"]:
            raise ExecutionError(
                f"loft structure mismatch: produced v={len(bm.verts)} "
                f"f={len(bm.faces)}, expected v={expected['vertex_count']} "
                f"f={expected['face_count']}")
        result = _finish_mesh(ctx, name, bm, smooth=smooth)
        bm = None  # _finish_mesh freed it
    finally:
        if bm is not None:
            bm.free()

    obj = bpy.data.objects.get(result["object"])
    report = topo_engine.topology_report(*_mesh_structures(obj))
    result.update({
        "rings": len(rings),
        "ring_size": ring_size,
        "caps": expected["caps"],
        "closed": bool(closed),
        "structure_verified": True,
        "topology": report,
        # _finish_mesh already recorded the "created:" revision
        "revision": ctx.project.current_revision,
    })
    return result


def _op_loft(ctx: BlenderContext, p: dict) -> dict:
    closed = bool(p.get("closed", True))
    try:
        rings = loft_engine.validate_profiles(p["profiles"], closed=closed)
    except loft_engine.LoftError as exc:
        raise ValidationError(f"invalid profiles: {exc}") from exc
    if not closed and (p["cap_start"] or p["cap_end"]):
        raise PreconditionsError(
            "open rings cannot be capped; set closed=true or remove the "
            "cap flags")
    return _build_loft(ctx, rings, p["name"], p["cap_start"], p["cap_end"],
                       p["smooth"], closed=closed)


def _op_extrude_faces(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    sel = _resolve_selector(p, "selector")
    if p["direction"] == "custom":
        # NOTE: ParamGroup.defaults() injects [] for unset array params,
        # so falsy-check, not None-check.
        if not p.get("vector"):
            raise PreconditionsError(
                "direction='custom' requires a 'vector'")
        direction = Vector(p["vector"])
        if direction.length < 1e-9:
            raise PreconditionsError("vector must be non-zero")
        direction.normalize()
    before = _snapshot(obj)
    bm = _bm_from_obj(obj)
    try:
        bm.normal_update()
        selected = _select_bm_faces(bm, sel)
        if not selected:
            raise PreconditionsError(
                "selector matched no faces; geometry unchanged")
        if p["direction"] == "normal":
            avg = Vector((0.0, 0.0, 0.0))
            for f in selected:
                avg += f.normal
            if avg.length < 1e-9:
                raise ExecutionError(
                    "selected face normals cancel out; use direction='custom' "
                    "with an explicit vector")
            direction = avg.normalized()
        offset = direction * float(p["distance"])
        ret = bmesh.ops.extrude_face_region(bm, geom=selected)
        new_verts = [g for g in ret["geom"]
                     if isinstance(g, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, verts=new_verts, vec=offset)
        # remove the original faces so the surface stays manifold (verified
        # against Blender 5.3.1: keeping them yields non-manifold edges)
        bmesh.ops.delete(bm, geom=selected, context="FACES_ONLY")
        _write_bmesh(obj, bm)
        bm = None
    finally:
        if bm is not None:
            bm.free()
    after = _snapshot(obj)
    rev = _record(ctx, obj, f"extrude:{obj.name}")
    return {
        "object": obj.name,
        "faces_selected": len(selected),
        "direction": [round(c, 6) for c in direction],
        "distance": p["distance"],
        "topology_delta": _delta(before, after),
        "revision": rev,
    }


def _op_inset_faces(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    sel = _resolve_selector(p, "selector")
    before = _snapshot(obj)
    bm = _bm_from_obj(obj)
    try:
        selected = _select_bm_faces(bm, sel)
        if not selected:
            raise PreconditionsError(
                "selector matched no faces; geometry unchanged")
        if p["mode"] == "region":
            bmesh.ops.inset_region(bm, faces=selected,
                                   thickness=float(p["thickness"]),
                                   depth=float(p["depth"]))
        else:
            bmesh.ops.inset_individual(bm, faces=selected,
                                       thickness=float(p["thickness"]),
                                       depth=float(p["depth"]))
        _write_bmesh(obj, bm)
        bm = None
    finally:
        if bm is not None:
            bm.free()
    after = _snapshot(obj)
    rev = _record(ctx, obj, f"inset:{obj.name}")
    return {
        "object": obj.name,
        "faces_selected": len(selected),
        "mode": p["mode"],
        "topology_delta": _delta(before, after),
        "revision": rev,
    }


def _op_bridge_loops(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    sel_a = _resolve_selector(p, "selector_a", allow_normal_filter=False)
    sel_b = _resolve_selector(p, "selector_b", allow_normal_filter=False)
    before = _snapshot(obj)
    bm = _bm_from_obj(obj)
    try:
        boundary = [e for e in bm.edges if len(e.link_faces) == 1]
        positions = _bmesh_positions(bm)
        edges_idx = [(e.verts[0].index, e.verts[1].index) for e in boundary]
        idx_a = set(sel_engine.select_edges(positions, edges_idx, sel_a))
        idx_b = set(sel_engine.select_edges(positions, edges_idx, sel_b))
        edges_a = [boundary[i] for i in sorted(idx_a)]
        edges_b = [boundary[i] for i in sorted(idx_b)]
        if not edges_a or not edges_b:
            raise PreconditionsError(
                f"selector_a matched {len(edges_a)} boundary edges, "
                f"selector_b matched {len(edges_b)}; both loops must be "
                f"non-empty; geometry unchanged")
        if len(edges_a) != len(edges_b):
            raise PreconditionsError(
                f"loops are incompatible: selector_a has {len(edges_a)} "
                f"boundary edges, selector_b has {len(edges_b)}; bridging "
                f"unequal loops produces non-manifold geometry, refusing; "
                f"geometry unchanged")
        shared = set(edges_a) & set(edges_b)
        if shared:
            raise PreconditionsError(
                "selector_a and selector_b overlap; the loops must be "
                "disjoint; geometry unchanged")
        bmesh.ops.bridge_loops(bm, edges=edges_a + edges_b)
        _write_bmesh(obj, bm)
        bm = None
    finally:
        if bm is not None:
            bm.free()
    after = _snapshot(obj)
    rev = _record(ctx, obj, f"bridge:{obj.name}")
    return {
        "object": obj.name,
        "loop_edges": len(edges_a),
        "topology_delta": _delta(before, after),
        "revision": rev,
    }


def _op_subdivide_edges(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    # NOTE: an unset object param arrives as {} (ParamGroup.defaults()),
    # which means "no selector" here.
    raw_sel = p.get("selector")
    before = _snapshot(obj)
    bm = _bm_from_obj(obj)
    try:
        if raw_sel:
            sel = _resolve_selector(p, "selector", allow_normal_filter=False)
            edges = _select_bm_edges(bm, sel)
            if not edges:
                raise PreconditionsError(
                    "selector matched no edges; geometry unchanged")
        else:
            edges = list(bm.edges)
            if not edges:
                raise PreconditionsError("mesh has no edges")
        kwargs: Dict[str, Any] = {
            "edges": edges,
            "cuts": int(p["cuts"]),
            "use_grid_fill": bool(p["use_grid_fill"]),
            "smooth": float(p["smooth"]),
        }
        if p.get("edge_percent") is not None:
            kwargs["edge_percents"] = {e: float(p["edge_percent"])
                                       for e in edges}
        bmesh.ops.subdivide_edges(bm, **kwargs)
        _write_bmesh(obj, bm)
        bm = None
    finally:
        if bm is not None:
            bm.free()
    after = _snapshot(obj)
    rev = _record(ctx, obj, f"subdivide:{obj.name}")
    return {
        "object": obj.name,
        "edges_subdivided": len(edges),
        "cuts": p["cuts"],
        "edge_percent": p.get("edge_percent"),
        "topology_delta": _delta(before, after),
        "revision": rev,
    }


def _op_transform_region(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    sel = _resolve_selector(p, "selector", allow_normal_filter=False)
    before = _snapshot(obj)
    positions, normals = _positions_normals(obj)
    idx = sel_engine.select_vertices(positions, sel)
    if not idx:
        raise PreconditionsError("selector matched no vertices; "
                                 "geometry unchanged")
    try:
        result = xf_engine.transform_vertices(
            positions, idx, p["mode"],
            vector=p.get("vector"), angle_deg=float(p.get("angle_deg", 0.0)),
            axis=tuple(p["axis"]) if p.get("axis") else (0.0, 0.0, 1.0),
            scale=float(p.get("scale", 1.0)),
            pivot=tuple(p["pivot"]) if p.get("pivot") else (0.0, 0.0, 0.0))
    except ValueError as exc:
        raise PreconditionsError(f"invalid transform: {exc}") from exc
    _write_back(obj, result["positions"])
    after = _snapshot(obj)
    rev = _record(ctx, obj, f"transform:{obj.name}:{p['mode']}")
    return {
        "object": obj.name,
        "mode": p["mode"],
        "vertices_selected": len(idx),
        "moved": result["moved"],
        "max_displacement": result["max_displacement"],
        "topology_delta": _delta(before, after),
        "revision": rev,
    }


def _op_symmetrize(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    positions, _ = _positions_normals(obj)
    score_before = gm.mirror_symmetry(positions, axis=p["axis"],
                                      quantization=p["tolerance"])
    before = _snapshot(obj)
    try:
        result = mirror_engine.enforce_symmetry(
            positions, axis=p["axis"], tolerance=float(p["tolerance"]),
            mode=p["mode"])
    except ValueError as exc:
        raise PreconditionsError(f"invalid symmetrize: {exc}") from exc
    _write_back(obj, result["positions"])
    score_after = gm.mirror_symmetry(result["positions"], axis=p["axis"],
                                     quantization=p["tolerance"])
    after = _snapshot(obj)
    rev = _record(ctx, obj, f"symmetrize:{obj.name}")
    return {
        "object": obj.name,
        "axis": p["axis"],
        "mode": p["mode"],
        "pairs": result["pairs"],
        "moved": result["moved"],
        "unmatched": result["unmatched"],
        "max_shift": result["max_shift"],
        "symmetry_score_before": score_before.get("symmetry_score"),
        "symmetry_score_after": score_after.get("symmetry_score"),
        "topology_delta": _delta(before, after),
        "revision": rev,
    }


def _op_topology(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    report = topo_engine.topology_report(*_mesh_structures(obj))
    report["object"] = obj.name
    return report


# ---------------------------------------------------------------------------
# handlers: plan
# ---------------------------------------------------------------------------

def _build_plan(p: dict) -> ConstructionPlan:
    criteria = []
    for cr in p.get("criteria") or []:
        target = cr.get("target")
        target_bool = cr.get("target_bool")
        if target is not None and target_bool is not None:
            raise ValidationError(
                f"criterion {cr.get('metric')!r}: provide either 'target' or "
                f"'target_bool', not both")
        if target_bool is not None:
            target = target_bool
        if target is None:
            raise ValidationError(
                f"criterion {cr.get('metric')!r}: missing 'target' "
                f"(or 'target_bool' for closed_manifold)")
        criteria.append(AcceptanceCriterion(
            metric=cr["metric"], target=target,
            tolerance=float(cr.get("tolerance") or 0.0),
            description=cr.get("description", ""),
            severity=cr.get("severity", "mandatory"),
            view=cr.get("view", ""),
            landmark=cr.get("landmark", "")))
    plan = ConstructionPlan(
        title=p["title"],
        components=[PlanComponent.from_dict(c)
                    for c in (p.get("components") or [])],
        stages=[PlanStage.from_dict(s) for s in (p.get("stages") or [])],
        criteria=criteria,
    )
    try:
        plan.validate()
    except PlanError as exc:
        raise ValidationError(f"invalid plan: {exc}") from exc
    return plan


def _op_plan_set(ctx: BlenderContext, p: dict) -> dict:
    plan = _build_plan(p)
    ctx.project.plan = plan.to_dict()
    ctx.project.save()
    return {
        "plan": ctx.project.plan,
        "components": len(plan.components),
        "stages": len(plan.stages),
        "criteria": len(plan.criteria),
    }


def _op_plan_get(ctx: BlenderContext, p: dict) -> dict:
    if ctx.project.plan is None:
        return {"plan": None,
                "hint": "no plan set; use plan.set to store one"}
    return {"plan": ctx.project.plan}


def _op_plan_check(ctx: BlenderContext, p: dict) -> dict:
    if ctx.project.plan is None:
        raise PreconditionsError("no plan set; use plan.set first")
    obj = ctx.scene.get_mesh(p["object"])
    positions, edges, faces = _mesh_structures(obj)
    me = obj.data
    me.calc_loop_triangles()
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    vol = gm.mesh_volume_and_area(positions, tris)
    sym = gm.mirror_symmetry(positions, axis=p["axis"],
                             quantization=p["symmetry_tolerance"])
    topo = topo_engine.topology_report(positions, edges, faces)
    measurements = {
        "dimensions": [round(v, 6) for v in obj.dimensions],
        "volume": vol["volume"],
        "surface_area": vol["surface_area"],
        "symmetry_score": sym.get("symmetry_score"),
        "components": topo["components"],
        "closed_manifold": topo["closed_manifold"],
        "vertices": topo["vertices"],
        "faces": topo["faces"],
    }
    if p.get("silhouettes"):
        measurements["silhouettes"] = dict(p["silhouettes"])
    if p.get("landmark_gaps"):
        measurements["landmark_gaps"] = dict(p["landmark_gaps"])
    plan = ConstructionPlan.from_dict(ctx.project.plan)
    report = plan.evaluate(measurements)
    entry = ctx.project.record_evaluation(
        target=obj.name, kind="plan_check",
        summary={"plan": plan.title, "measurements": measurements,
                 "passed": report["passed"],
                 "n_passed": report["n_passed"],
                 "n_criteria": report["n_criteria"]})
    ctx.project.save()
    return {
        "object": obj.name,
        "plan": plan.title,
        "measurements": measurements,
        "evaluation_id": entry["id"],
        **report,
    }