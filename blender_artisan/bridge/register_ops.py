"""Operation catalog: registers engine algorithms into the internal API.

Namespaces: scene, mesh (construction/inspection), sculpt (localized
organic operations), render, checkpoint, plan (construction plans).
Every handler receives the BlenderContext and validated params; every
mutation goes through the registry so it is logged, validated, and
recoverable.
"""

from __future__ import annotations

import math
import os
from typing import Any

import bpy
import bmesh
from mathutils import Vector

from ..core.params import ParamGroup, ParamSpec
from ..core.registry import Operation, OperationRegistry
from ..engine import deform, metrics as gm, organic
from .services import AGENT_COLLECTION, BlenderContext, SceneService

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

Vec3Spec = ParamSpec(
    name="_vec3", type="array", items=ParamSpec(name="c", type="number", min=-10000, max=10000),
    min_items=3, max_items=3, description="xyz tuple")


def _vec3(name: str, description: str, required: bool = True,
          default=None) -> ParamSpec:
    return ParamSpec(
        name=name, type="array",
        items=ParamSpec(name="c", type="number", min=-100000, max=100000),
        min_items=3, max_items=3, description=description,
        required=required, default=default)


def _obj_spec(required: bool = True) -> ParamSpec:
    return ParamSpec(name="object", type="string", required=required,
                     description="Target mesh object name.")


def _ensure_collection(ctx: BlenderContext) -> bpy.types.Collection:
    coll = bpy.data.collections.get(AGENT_COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(AGENT_COLLECTION)
        bpy.context.scene.collection.children.link(coll)
    return coll


def _finish_mesh(ctx: BlenderContext, name: str, bm: bmesh.BMesh,
                 smooth: bool = True, location=(0, 0, 0)) -> dict:
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for poly in me.polygons:
            poly.use_smooth = True
    obj = bpy.data.objects.new(name, me)
    obj.location = location
    _ensure_collection(ctx).objects.link(obj)
    ctx.project.register_object(obj.name, "MESH", created_by="agent")
    ctx.project.new_revision(label=f"created:{obj.name}")
    ctx.project.save()
    return {"object": obj.name, "vertices": len(me.vertices), "faces": len(me.polygons)}


def _positions_normals(obj) -> tuple:
    me = obj.data
    positions = [0.0] * (len(me.vertices) * 3)
    for i, v in enumerate(me.vertices):
        positions[3 * i:3 * i + 3] = (v.co.x, v.co.y, v.co.z)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.normal_update()
    normals = [0.0] * (len(bm.verts) * 3)
    for i, v in enumerate(bm.verts):
        normals[3 * i:3 * i + 3] = (v.normal.x, v.normal.y, v.normal.z)
    bm.free()
    return positions, normals


def _write_back(obj, positions) -> None:
    me = obj.data
    for i, v in enumerate(me.vertices):
        v.co = (positions[3 * i], positions[3 * i + 1], positions[3 * i + 2])
    me.update()


def _adjacency(obj) -> list:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    adj = [[] for _ in bm.verts]
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        adj[a].append(b)
        adj[b].append(a)
    bm.free()
    return adj


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

def register_all() -> None:
    """Create the process-wide registry and populate it."""
    registry = OperationRegistry()
    _register_scene_ops(registry)
    _register_mesh_ops(registry)
    _register_sculpt_ops(registry)
    _register_render_ops(registry)
    _register_checkpoint_ops(registry)
    # Milestone 2: structured construction + plans. Imported here (not at
    # module top) because construction.py reuses this module's helpers.
    from .construction import register_construction_ops
    register_construction_ops(registry)
    # Milestone 3: references, calibration, landmarks, silhouettes.
    from .reference_ops import register_reference_ops
    register_reference_ops(registry)
    # Milestone 4: external-agent reference acquisition (§8/§9).
    from .acquisition import register_all as register_acquisition_ops
    register_acquisition_ops(registry)
    # Milestone 6: multi-view sheet interpretation (deterministic CV +
    # provenance-tracked reporter observations).
    from .sheet_ops import register_sheet_ops
    register_sheet_ops(registry)
    # Milestone 7: contour-driven cross-section construction (reuses the
    # mesh.loft construction path; no second geometry engine).
    from .contour_ops import register_contour_ops
    register_contour_ops(registry)
    global REGISTRY
    REGISTRY = registry


REGISTRY: OperationRegistry = None  # type: ignore[assignment]


def get_registry() -> OperationRegistry:
    if REGISTRY is None:
        register_all()
    return REGISTRY


def unregister() -> None:
    global REGISTRY
    if REGISTRY is not None:
        REGISTRY.clear()
    REGISTRY = None


# -- scene -------------------------------------------------------------------

def _register_scene_ops(reg: OperationRegistry) -> None:
    reg.register(Operation(
        name="scene.list_objects",
        summary="List all scene objects with basic stats.",
        description="Full scene inventory: names, types, locations, dimensions, "
                    "vertex/face counts for meshes. Start here to understand "
                    "the current state.",
        params=ParamGroup([]),
        tags=["scene", "inventory", "inspect"],
        handler=lambda ctx, p: ctx.scene.inventory(),
    ))


# -- mesh --------------------------------------------------------------------

def _register_mesh_ops(reg: OperationRegistry) -> None:
    reg.register(Operation(
        name="mesh.primitive_add",
        summary="Add a primitive as a construction aid.",
        description="Creates a base primitive (icosphere, cube, cylinder, cone). "
                    "Primitives are intermediate construction aids for organic "
                    "workflows, not final representations. Prefer mesh.create_organic "
                    "for organic subjects.",
        params=ParamGroup([
            ParamSpec(name="type", type="enum", enum=["icosphere", "cube", "cylinder", "cone"],
                      required=True, description="Primitive type."),
            ParamSpec(name="name", type="string", required=False, default="Primitive",
                      description="Object name."),
            _vec3("location", "World location.", required=False, default=[0.0, 0.0, 0.0]),
            ParamSpec(name="radius", type="number", min=0.001, max=1000.0,
                      default=1.0, description="Radius/size of the primitive."),
            ParamSpec(name="subdivisions", type="integer", min=1, max=6, default=3,
                      description="Subdivisions (icosphere) or segments (cylinder/cone)."),
            ParamSpec(name="height", type="number", min=0.001, max=1000.0, default=2.0,
                      description="Height for cylinder/cone."),
        ]),
        tags=["mesh", "primitive", "construction"],
        handler=_op_primitive_add,
    ))

    reg.register(Operation(
        name="mesh.create_organic",
        summary="Create a continuous organic mesh from a seeded radial field.",
        description="Builds a closed, continuous organic surface: an icosphere "
                    "modulated by deterministic multi-lobe deformation plus smooth "
                    "value noise, then relaxed. Same seed + parameters reproduces "
                    "the identical mesh. Good starting point for creatures, "
                    "blobs, anatomical blockouts.",
        params=ParamGroup([
            ParamSpec(name="name", type="string", default="OrganicBlob", required=False,
                      description="Object name."),
            ParamSpec(name="radius", type="number", min=0.01, max=100.0, default=1.0,
                      description="Base radius."),
            ParamSpec(name="subdivisions", type="integer", min=2, max=6, default=4,
                      description="Icosphere subdivisions (higher = denser mesh)."),
            ParamSpec(name="seed", type="integer", min=0, max=999999, default=42,
                      description="Deterministic shape seed."),
            ParamSpec(name="lobe_count", type="integer", min=0, max=12, default=5,
                      description="Number of radial bulge/dent lobes."),
            ParamSpec(name="lobe_strength", type="number", min=0.0, max=0.6, default=0.22,
                      description="Amplitude of lobe modulation (fraction of radius)."),
            ParamSpec(name="noise_strength", type="number", min=0.0, max=0.5, default=0.10,
                      description="Amplitude of smooth surface noise."),
            ParamSpec(name="relax_iterations", type="integer", min=0, max=20, default=3,
                      description="Global Laplacian relax iterations to blend lobes."),
        ]),
        tags=["mesh", "organic", "creature", "blob", "anatomy", "continuous"],
        handler=_op_create_organic,
    ))

    reg.register(Operation(
        name="mesh.measure",
        summary="Measured dimensions, volume, area, proportions.",
        description="Objective measurements of a mesh: world-space dimensions, "
                    "bounding box, mesh volume and surface area, and axis "
                    "proportions relative to the largest axis.",
        params=ParamGroup([_obj_spec()]),
        tags=["mesh", "measure", "metrics", "proportion"],
        handler=_op_measure,
    ))

    reg.register(Operation(
        name="mesh.inspect",
        summary="Topology quality report.",
        description="Mesh integrity analysis: non-manifold edges, loose "
                    "vertices, face-size histogram, closed-manifold status, "
                    "plus connected components, boundary/wire edges, "
                    "degenerate faces, and Euler characteristic.",
        params=ParamGroup([_obj_spec()]),
        tags=["mesh", "inspect", "topology", "integrity", "components"],
        handler=lambda ctx, p: ctx.scene.object_info(p["object"]),
    ))

    reg.register(Operation(
        name="mesh.symmetry",
        summary="Measured mirror symmetry across an axis.",
        description="Computes the fraction of vertices whose mirror position has "
                    "a match (quantized spatial hash). Use to verify bilateral "
                    "symmetry of characters without eyeballing.",
        params=ParamGroup([
            _obj_spec(),
            ParamSpec(name="axis", type="enum", enum=["x", "y", "z"], default="x",
                      description="Mirror axis plane."),
            ParamSpec(name="tolerance", type="number", min=0.0001, max=0.1, default=0.01,
                      description="Match quantization in world units."),
        ]),
        tags=["mesh", "symmetry", "metrics", "character"],
        handler=_op_symmetry,
    ))

    reg.register(Operation(
        name="mesh.voxel_remesh",
        summary="Voxel-remesh into a uniform continuous surface.",
        description="Rebuilds the mesh as a single continuous voxel surface, "
                    "erasing topology seams between blended masses. Destructive "
                    "to the existing topology (checkpoint first).",
        params=ParamGroup([
            _obj_spec(),
            ParamSpec(name="voxel_size", type="number", min=0.001, max=10.0, default=0.05,
                      description="Voxel size in world units (smaller = denser)."),
            ParamSpec(name="adaptivity", type="number", min=0.0, max=10.0, default=0.0,
                      description="0 disables adaptive remeshing."),
        ]),
        destructive=True,
        tags=["mesh", "remesh", "voxel", "continuous", "blend"],
        handler=_op_voxel_remesh,
    ))

    reg.register(Operation(
        name="mesh.shade_smooth",
        summary="Set smooth/flat shading.",
        description="Toggles smooth shading across all polygons of the mesh.",
        params=ParamGroup([
            _obj_spec(),
            ParamSpec(name="smooth", type="boolean", default=True,
                      description="True = smooth shading."),
        ]),
        tags=["mesh", "shading"],
        handler=_op_shade_smooth,
    ))

    reg.register(Operation(
        name="mesh.duplicate",
        summary="Duplicate a mesh object (safe copy before risky edits).",
        description="Creates an independent copy of the object and its mesh data.",
        params=ParamGroup([
            _obj_spec(),
            ParamSpec(name="name", type="string", required=False, default="",
                      description="New object name (auto-suffixed if empty)."),
        ]),
        tags=["mesh", "duplicate", "safety"],
        handler=_op_duplicate,
    ))

    reg.register(Operation(
        name="mesh.delete",
        summary="Delete an object from the scene. DESTRUCTIVE.",
        description="Removes the object and its orphaned mesh data. Checkpoint first.",
        params=ParamGroup([_obj_spec()]),
        destructive=True,
        tags=["mesh", "delete", "cleanup"],
        handler=_op_delete,
    ))


# -- sculpt ------------------------------------------------------------------

def _register_sculpt_ops(reg: OperationRegistry) -> None:
    reg.register(Operation(
        name="sculpt.local_deform",
        summary="Localized inflation / translation within a falloff region.",
        description="Displaces vertices inside a radial field around `center`. "
                    "mode=inflate pushes along vertex normals (adds volume); "
                    "mode=move translates along a direction (reshape mass); "
                    "mode=shrink pulls toward the center. Smooth falloff and an "
                    "optional per-vertex displacement cap protect surrounding "
                    "proportions — e.g. narrow a jaw while preserving the "
                    "cheekbones by keeping the radius tight and capping displacement.",
        params=ParamGroup([
            _obj_spec(),
            ParamSpec(name="mode", type="enum", enum=["inflate", "move", "shrink"],
                      required=True, description="Deformation mode."),
            _vec3("center", "Region center in object space."),
            ParamSpec(name="radius", type="number", min=0.001, max=1000.0, required=True,
                      description="Region radius in object space."),
            ParamSpec(name="magnitude", type="number", min=-100.0, max=100.0, required=True,
                      description="Peak displacement (sign matters for inflate/shrink)."),
            ParamSpec(name="direction", type="array",
                      items=ParamSpec(name="c", type="number"), min_items=3, max_items=3,
                      default=[0.0, 0.0, 1.0],
                      description="Translation direction (mode=move only, normalized)."),
            ParamSpec(name="falloff", type="enum", enum=["smooth", "smoother", "linear", "gaussian"],
                      default="smooth", description="Falloff profile at region edge."),
            ParamSpec(name="max_displacement", type="number", min=0.0001, max=100.0,
                      required=False,
                      description="Per-vertex displacement cap; protects global proportions."),
        ]),
        tags=["sculpt", "deform", "inflate", "anatomy", "jaw", "region", "carve"],
        handler=_op_local_deform,
    ))

    reg.register(Operation(
        name="sculpt.smooth_region",
        summary="Localized Laplacian smoothing that preserves volume character.",
        description="Smooths topology inside a radial region using weighted "
                    "Laplacian relaxation. Vertices at the region boundary are "
                    "pulled by outside neighbors, avoiding hard seams; a low "
                    "factor with several iterations smooths without collapsing "
                    "volume.",
        params=ParamGroup([
            _obj_spec(),
            _vec3("center", "Region center in object space."),
            ParamSpec(name="radius", type="number", min=0.001, max=1000.0, required=True,
                      description="Region radius."),
            ParamSpec(name="iterations", type="integer", min=1, max=50, default=6,
                      description="Relaxation iterations."),
            ParamSpec(name="factor", type="number", min=0.05, max=1.0, default=0.5,
                      description="Smoothing strength per iteration; lower preserves volume."),
        ]),
        tags=["sculpt", "smooth", "topology", "surface", "region"],
        handler=_op_smooth_region,
    ))

    reg.register(Operation(
        name="sculpt.blend_masses",
        summary="Blend overlapping masses into one continuous surface.",
        description="Voxel-remeshes the object (merging intersecting geometry "
                    "into a single watertight surface) then applies a global "
                    "light relax pass to heal the union. Checkpoint first: "
                    "topology is replaced.",
        params=ParamGroup([
            _obj_spec(),
            ParamSpec(name="voxel_size", type="number", min=0.001, max=10.0, default=0.05,
                      description="Voxel size for the merge."),
            ParamSpec(name="relax_factor", type="number", min=0.0, max=0.6, default=0.15,
                      description="Global relax strength after merging."),
        ]),
        destructive=True,
        tags=["sculpt", "blend", "union", "continuous", "surface", "anatomy"],
        handler=_op_blend_masses,
    ))


# -- render ------------------------------------------------------------------

def _register_render_ops(reg: OperationRegistry) -> None:
    reg.register(Operation(
        name="render.views",
        summary="Diagnostic multi-view renders of an object.",
        description="Renders orthographic-ish diagnostic views (front, side, "
                    "rear, left, top, three_quarter) to PNG files under the "
                    "project directory. Images are attached to your context "
                    "only if vision is enabled; otherwise the result honestly "
                    "notes that renders were saved but not sent.",
        params=ParamGroup([
            ParamSpec(name="object", type="string", required=True,
                      description="Object to render."),
            ParamSpec(name="views", type="array",
                      items=ParamSpec(name="v", type="string"), min_items=1, max_items=6,
                      default=["front", "side", "three_quarter"],
                      description="View subset."),
            ParamSpec(name="resolution", type="integer", min=128, max=2048, default=512,
                      description="Square render resolution in pixels."),
            ParamSpec(name="wireframe", type="boolean", default=False,
                      description="Overlay the mesh's real edge topology as "
                                  "thin tubes over the solid shading."),
            ParamSpec(name="orthographic", type="boolean", default=False,
                      description="Use an orthographic camera (comparison "
                                  "views keep identical framing)."),
            ParamSpec(name="show_landmarks", type="boolean", default=False,
                      description="Mark project landmarks with small green "
                                  "spheres."),
            ParamSpec(name="show_symmetry_plane", type="boolean", default=False,
                      description="Translucent plane at the object's X "
                                  "symmetry plane."),
            ParamSpec(name="show_component_boundaries", type="boolean", default=False,
                      description="Highlight edges with face-link count != 2 "
                                  "(boundary/non-manifold) as red tubes."),
            ParamSpec(name="overlay_reference", type="string", default="",
                      description="Reference id whose silhouette boundary is "
                                  "drawn over the render (separate overlay "
                                  "file)."),
            ParamSpec(name="overlay_background", type="array",
                      items=ParamSpec(name="c", type="number", min=0, max=1),
                      min_items=3, max_items=3,
                      description="Background color when the reference has "
                                  "no alpha channel (explicit, never "
                                  "inferred)."),
            ParamSpec(name="isolate", type="boolean", default=False,
                      description="Hide every non-target object from the "
                                  "render (restored afterwards); required "
                                  "for reference-quality captures."),
        ]),
        tags=["render", "diagnostic", "view", "evaluate", "clay"],
        handler=_op_render_views,
    ))


# -- checkpoint -----------------------------------------------------------------

def _register_checkpoint_ops(reg: OperationRegistry) -> None:
    reg.register(Operation(
        name="checkpoint.save",
        summary="Save a scene checkpoint. Do before risky operations.",
        description="Captures the full scene into a checkpoint blend file "
                    "recorded in the project state.",
        params=ParamGroup([
            ParamSpec(name="label", type="string", default="checkpoint", required=False,
                      description="Human-readable label."),
        ]),
        tags=["checkpoint", "save", "safety", "history"],
        handler=lambda ctx, p: ctx.checkpoints.save(p["label"]),
    ))

    reg.register(Operation(
        name="checkpoint.list",
        summary="List available checkpoints.",
        description="Enumerates saved checkpoints with labels and availability.",
        params=ParamGroup([]),
        tags=["checkpoint", "list", "history"],
        handler=lambda ctx, p: ctx.checkpoints.list(),
    ))

    reg.register(Operation(
        name="checkpoint.restore",
        summary="Roll the scene back to a checkpoint. DESTRUCTIVE.",
        description="Reopens the checkpointed blend file. Current unsaved "
                    "changes are discarded. Requires user approval by default.",
        params=ParamGroup([
            ParamSpec(name="checkpoint_id", type="string", required=True,
                      description="Checkpoint id from checkpoint.list."),
        ]),
        destructive=True,
        tags=["checkpoint", "restore", "rollback", "recovery"],
        handler=lambda ctx, p: ctx.checkpoints.restore(p["checkpoint_id"]),
    ))


# ---------------------------------------------------------------------------
# handlers
# ---------------------------------------------------------------------------

def _op_primitive_add(ctx: BlenderContext, p: dict) -> dict:
    bm = bmesh.new()
    kind = p["type"]
    if kind == "icosphere":
        bmesh.ops.create_icosphere(bm, subdivisions=p["subdivisions"], radius=p["radius"])
    elif kind == "cube":
        bmesh.ops.create_cube(bm, size=p["radius"] * 2.0)
    elif kind == "cylinder":
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=p["subdivisions"],
                              radius1=p["radius"], radius2=p["radius"], depth=p["height"])
    else:  # cone
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=p["subdivisions"],
                              radius1=p["radius"], radius2=0.0, depth=p["height"])
    return _finish_mesh(ctx, p["name"], bm, smooth=(kind != "cube"),
                        location=tuple(p["location"]))


def _op_create_organic(ctx: BlenderContext, p: dict) -> dict:
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=p["subdivisions"], radius=p["radius"])
    bm.verts.ensure_lookup_table()
    verts = list(bm.verts)
    unit = [0.0] * (len(verts) * 3)
    for i, v in enumerate(verts):
        unit[3 * i:3 * i + 3] = (v.co.x, v.co.y, v.co.z)
    shaped = organic.radial_displacement(
        unit, seed=p["seed"], lobe_count=p["lobe_count"],
        lobe_strength=p["lobe_strength"], noise_strength=p["noise_strength"])
    # global relax to blend lobe transitions into a smooth continuous surface
    adj = [[] for _ in verts]
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        adj[a].append(b)
        adj[b].append(a)
    center = (0.0, 0.0, 0.0)
    if p["relax_iterations"] > 0:
        deform.apply_local_smooth(
            shaped, adj, center, radius=p["radius"] * 10.0,  # effectively global
            iterations=p["relax_iterations"], factor=0.5)
    for i, v in enumerate(verts):
        v.co = (shaped[3 * i], shaped[3 * i + 1], shaped[3 * i + 2])
    bm.normal_update()
    result = _finish_mesh(ctx, p["name"], bm, smooth=True)
    result.update({"seed": p["seed"], "deterministic": True})
    return result


def _op_local_deform(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    positions, normals = _positions_normals(obj)
    profile = "smoother" if p["falloff"] == "smoother" else p["falloff"]
    stats = deform.apply_local_deform(
        positions, normals,
        center=tuple(p["center"]), radius=p["radius"], mode=p["mode"],
        magnitude=p["magnitude"], direction=tuple(p["direction"]),
        profile=profile, max_displacement=p.get("max_displacement"))
    _write_back(obj, positions)
    ctx.project.new_revision(label=f"deform:{obj.name}:{p['mode']}")
    ctx.project.save()
    return {"object": obj.name, **stats, "revision": ctx.project.current_revision}


def _op_smooth_region(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    positions, _ = _positions_normals(obj)
    adj = _adjacency(obj)
    stats = deform.apply_local_smooth(
        positions, adj, center=tuple(p["center"]), radius=p["radius"],
        iterations=p["iterations"], factor=p["factor"])
    _write_back(obj, positions)
    ctx.project.new_revision(label=f"smooth:{obj.name}")
    ctx.project.save()
    return {"object": obj.name, **stats, "revision": ctx.project.current_revision}


def _op_voxel_remesh(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    before = len(obj.data.vertices)
    obj.data.remesh_voxel_size = p["voxel_size"]
    with bpy.context.temp_override(object=obj, active_object=obj,
                                   selected_editable_objects=[obj]):
        bpy.ops.object.voxel_remesh()
    after = len(obj.data.vertices)
    ctx.project.new_revision(label=f"remesh:{obj.name}")
    ctx.project.save()
    return {"object": obj.name, "vertices_before": before, "vertices_after": after,
            "voxel_size": p["voxel_size"]}


def _op_blend_masses(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    # 1) merge via voxel remesh
    obj.data.remesh_voxel_size = p["voxel_size"]
    with bpy.context.temp_override(object=obj, active_object=obj,
                                   selected_editable_objects=[obj]):
        bpy.ops.object.voxel_remesh()
    # 2) light global relax to heal the union
    positions, _ = _positions_normals(obj)
    adj = _adjacency(obj)
    deform.apply_local_smooth(
        positions, adj, center=(0.0, 0.0, 0.0), radius=1e9,
        iterations=2, factor=p["relax_factor"])
    _write_back(obj, positions)
    ctx.project.new_revision(label=f"blend:{obj.name}")
    ctx.project.save()
    return {"object": obj.name, "vertices": len(obj.data.vertices),
            "method": "voxel-merge + relax"}


def _op_measure(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    me = obj.data
    positions = [c for v in me.vertices for c in v.co]
    me.calc_loop_triangles()
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    vol = gm.mesh_volume_and_area(positions, tris)
    bb = gm.bounding_box(positions)
    return {
        "object": obj.name,
        "dimensions": [round(v, 5) for v in obj.dimensions],
        "local_bbox": {"min": bb["min"], "max": bb["max"], "size": bb["size"]},
        "vertices": len(me.vertices), "faces": len(me.polygons),
        **vol,
        "proportions": gm.proportions(positions),
    }


def _op_symmetry(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    positions = [c for v in obj.data.vertices for c in v.co]
    result = gm.mirror_symmetry(positions, axis=p["axis"], quantization=p["tolerance"])
    result["object"] = obj.name
    return result


def _op_shade_smooth(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    for poly in obj.data.polygons:
        poly.use_smooth = p["smooth"]
    obj.data.update()
    return {"object": obj.name, "smooth": p["smooth"]}


def _op_duplicate(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    name = p["name"] or f"{obj.name}_copy"
    base = name
    i = 1
    while name in bpy.data.objects:
        name = f"{base}_{i}"
        i += 1
    new_obj = obj.copy()
    new_obj.data = obj.data.copy()
    new_obj.name = name
    _ensure_collection(ctx).objects.link(new_obj)
    ctx.project.register_object(name, "MESH", created_by="agent")
    ctx.project.save()
    return {"object": name, "source": obj.name}


def _op_delete(ctx: BlenderContext, p: dict) -> dict:
    obj = ctx.scene.get_mesh(p["object"])
    name = obj.name
    me = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if me.users == 0:
        bpy.data.meshes.remove(me)
    ctx.project.forget_object(name)
    ctx.project.new_revision(label=f"deleted:{name}")
    ctx.project.save()
    return {"deleted": name}


def _op_render_views(ctx: BlenderContext, p: dict) -> dict:
    from . import reference_ops
    overlay_mask_path = None
    overlay_error = None
    if p.get("overlay_reference"):
        try:
            spec, mask, mw, mh, _method = reference_ops._ref_mask(
                ctx, p["overlay_reference"],
                p.get("overlay_background"), 0.5)
            os.makedirs(os.path.join(ctx.project_dir, "references",
                                     "masks"), exist_ok=True)
            overlay_mask_path = os.path.join(
                ctx.project_dir, "references", "masks",
                f"{spec.id}_overlaymask.png")
            reference_ops._save_mask(overlay_mask_path, mw, mh, mask)
        except Exception as exc:
            overlay_error = f"{type(exc).__name__}: {exc}"
    result = ctx.render.render_views(
        p["object"], list(p["views"]), resolution=p["resolution"],
        wireframe=bool(p.get("wireframe", False)),
        orthographic=bool(p.get("orthographic", False)),
        show_landmarks=bool(p.get("show_landmarks", False)),
        show_symmetry_plane=bool(p.get("show_symmetry_plane", False)),
        show_component_boundaries=bool(
            p.get("show_component_boundaries", False)),
        overlay_mask_path=overlay_mask_path,
        landmarks=[lm["world"] for lm in ctx.project.landmarks
                   if lm.get("world")],
        isolate=bool(p.get("isolate", False)))
    if overlay_error:
        result["overlay_error"] = overlay_error
    return result