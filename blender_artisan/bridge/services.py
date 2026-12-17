"""Blender services: scene inspection, diagnostic rendering, checkpoints.

All run on the main thread. The execution context passed to operation
handlers bundles these with the project state.
"""

from __future__ import annotations

import base64
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import List, Optional

import bpy
import bmesh
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from ..core.errors import ArtisanError, ExecutionError, PreconditionsError
from ..core.project import ProjectState
from ..core.registry import OperationRegistry
from ..engine import imaging
from ..engine import metrics as gm
from ..engine import topology as gt

AGENT_COLLECTION = "ArtisanAgent"

VIEW_DIRECTIONS = {
    # name: (azimuth_deg, elevation_deg) — camera looks at target center
    "front": (0.0, 5.0),
    "side": (90.0, 5.0),
    "left": (-90.0, 5.0),
    "rear": (180.0, 5.0),
    "top": (0.0, 88.0),
    "three_quarter": (45.0, 25.0),
}


# ---------------------------------------------------------------------------
# scene
# ---------------------------------------------------------------------------

class SceneService:
    def get_mesh(self, name: str) -> bpy.types.Object:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise PreconditionsError(f"Object {name!r} not found in scene",
                                     known=[o.name for o in bpy.data.objects][:30])
        if obj.type != "MESH":
            raise PreconditionsError(f"Object {name!r} is {obj.type}, not MESH")
        return obj

    def inventory(self) -> dict:
        items = []
        selected = []
        active = None
        context_sel = getattr(bpy.context, "selected_objects", []) or []
        selected_names = {o.name for o in context_sel}
        active_obj = getattr(bpy.context, "active_object", None)
        active = active_obj.name if active_obj else None
        for obj in bpy.context.scene.objects:
            entry = {
                "name": obj.name,
                "type": obj.type,
                "location": [round(v, 4) for v in obj.location],
                "dimensions": [round(v, 4) for v in obj.dimensions],
                "selected": obj.name in selected_names,
            }
            if obj.type == "MESH":
                me = obj.data
                entry["vertices"] = len(me.vertices)
                entry["faces"] = len(me.polygons)
            items.append(entry)
        if active_obj:
            selected.append(active_obj.name)
        return {"scene": bpy.context.scene.name, "object_count": len(items),
                "active_object": active, "selected": selected,
                "objects": items}

    def selection_summary(self) -> Optional[str]:
        """Short human-readable selection line injected into follow-up
        messages so the model can reference 'the selected object'."""
        sel = list(getattr(bpy.context, "selected_objects", []) or [])
        active = getattr(bpy.context, "active_object", None)
        if not sel and active is None:
            return "nothing selected"
        parts = []
        for obj in sel[:8]:
            desc = f"{obj.name} ({obj.type}"
            if obj.type == "MESH" and obj.data is not None:
                desc += f", {len(obj.data.vertices)} verts"
            parts.append(desc + ")")
        text = "selected: " + ", ".join(parts) if parts else ""
        if active is not None:
            text += (f"; active: {active.name}" if text
                     else f"active: {active.name}")
        return text

    def object_info(self, name: str) -> dict:
        obj = self.get_mesh(name)
        me = obj.data
        positions = [c for v in me.vertices for c in v.co]
        bm = bmesh.new()
        try:
            bm.from_mesh(me)
            non_manifold = sum(1 for e in bm.edges if len(e.link_faces) != 2)
            loose_verts = sum(1 for v in bm.verts if not v.link_edges)
            face_sizes = {}
            for f in bm.faces:
                face_sizes[len(f.verts)] = face_sizes.get(len(f.verts), 0) + 1
        finally:
            bm.free()
        bb = gm.bounding_box(positions)
        edges = [(e.vertices[0], e.vertices[1]) for e in me.edges]
        faces = [list(poly.vertices) for poly in me.polygons]
        deep = gt.topology_report(positions, edges, faces)
        return {
            "name": obj.name,
            "vertices": len(me.vertices),
            "edges": len(me.edges),
            "faces": len(me.polygons),
            "dimensions": [round(v, 4) for v in obj.dimensions],
            "world_bbox": {"min": bb["min"], "max": bb["max"]},
            "proportions": gm.proportions(positions),
            "topology": {
                "non_manifold_edges": non_manifold,
                "loose_vertices": loose_verts,
                "face_size_histogram": {str(k): v for k, v in sorted(face_sizes.items())},
                "closed_manifold": non_manifold == 0 and loose_verts == 0,
                # deep analysis (pure engine.topology) — additive keys
                "components": deep["components"],
                "boundary_edges": deep["boundary_edges"],
                "wire_edges": deep["wire_edges"],
                "degenerate_faces": deep["degenerate_faces"],
                "euler_characteristic": deep["euler_characteristic"],
            },
        }


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def _image_to_data_url(path: str) -> str:
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")


class RenderService:
    def __init__(self, project_dir: str):
        self.project_dir = project_dir
        self.renders_dir = os.path.join(project_dir, "renders")

    def _ensure_dirs(self) -> None:
        os.makedirs(self.renders_dir, exist_ok=True)

    def _camera_rig(self, target: bpy.types.Object) -> tuple:
        """Create or reuse an artisan camera + sun light. Returns (cam, light)."""
        cam = bpy.data.objects.get("ArtisanDiagnosticCam")
        if cam is None or cam.type != "CAMERA":
            cam_data = bpy.data.cameras.new("ArtisanDiagnosticCam")
            cam_data.lens = 50.0
            cam = bpy.data.objects.new("ArtisanDiagnosticCam", cam_data)
            bpy.context.scene.collection.objects.link(cam)
        light = bpy.data.objects.get("ArtisanDiagnosticSun")
        if light is None or light.type != "LIGHT":
            light_data = bpy.data.lights.new("ArtisanDiagnosticSun", type="SUN")
            light_data.energy = 3.0
            light = bpy.data.objects.new("ArtisanDiagnosticSun", light_data)
            bpy.context.scene.collection.objects.link(light)
        return cam, light

    def render_views(self, target_name: str, views: List[str],
                     resolution: int = 512, wireframe: bool = False) -> dict:
        """Diagnostic multi-view renders with a self-checking visual rig.

        Lighting is camera-relative: a key sun placed behind/above/right of
        the camera and aimed at the target, plus a uniform ambient world
        fill, so no view leaves large unlit regions invisible against the
        transparent film. Framing uses the object's world-space bounding
        sphere (size- and orientation-agnostic) with clip planes scaled to
        the camera distance. Every render is measured afterwards with
        `engine.imaging` (coverage, unlit area, silhouette connectivity,
        border contact) and cross-checked against the projected bounding
        box; the measurements travel with the result as `visual`.

        Materials are never touched: the rig renders whatever material the
        object has (Blender's neutral default when none).
        """
        self._ensure_dirs()
        scene = bpy.context.scene
        obj = bpy.data.objects.get(target_name)
        if obj is None or obj.type != "MESH":
            raise PreconditionsError(f"Cannot render: object {target_name!r} not a mesh")

        center = obj.matrix_world @ (sum((Vector(c) for c in obj.bound_box), Vector()) / 8.0)
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        radius = max((c - center).length for c in corners) or 1e-3

        cam, light = self._camera_rig(target=obj)
        half_fov = math.atan((cam.data.sensor_width * 0.5) / cam.data.lens)
        dist = radius / math.sin(half_fov) * 1.15

        old_engine = scene.render.engine
        old_camera = scene.camera
        old_res = (scene.render.resolution_x, scene.render.resolution_y,
                   scene.render.resolution_percentage)
        oldfilepath = scene.render.filepath
        old_transform = scene.view_settings.view_transform
        old_world = scene.world
        scene.camera = cam
        outputs: List[dict] = []
        stamp = time.strftime("%Y%m%d_%H%M%S")
        try:
            scene.render.engine = self._pick_engine(scene)
            scene.render.resolution_x = resolution
            scene.render.resolution_y = resolution
            scene.render.resolution_percentage = 100
            scene.render.image_settings.file_format = "PNG"
            scene.render.film_transparent = True
            # predictable, neutral luminance for diagnostics
            scene.view_settings.view_transform = "Standard"
            # uniform ambient fill so unlit faces stay dim, never black
            world = bpy.data.worlds.get("ArtisanDiagnosticWorld")
            if world is None:
                world = bpy.data.worlds.new("ArtisanDiagnosticWorld")
            world.use_nodes = True
            nodes = world.node_tree.nodes
            bg = nodes.get("Background")
            out = nodes.get("World Output")
            if bg is None:
                bg = nodes.new("ShaderNodeBackground")
            if out is None:
                out = nodes.new("ShaderNodeOutputWorld")
            world.node_tree.links.new(bg.outputs["Background"],
                                      out.inputs["Surface"])
            bg.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
            bg.inputs[1].default_value = 0.35
            scene.world = world

            for view in views:
                if view not in VIEW_DIRECTIONS:
                    raise PreconditionsError(
                        f"Unknown view {view!r}", allowed=sorted(VIEW_DIRECTIONS))
                az, el = VIEW_DIRECTIONS[view]
                azr, elr = math.radians(az), math.radians(el)
                offset = Vector((
                    math.cos(elr) * math.sin(azr),
                    -math.cos(elr) * math.cos(azr),
                    math.sin(elr),
                )) * dist
                cam.location = center + offset
                cam.rotation_euler = (
                    center - cam.location).to_track_quat("-Z", "Y").to_euler()
                cam.data.clip_start = max(dist / 100.0, 0.01)
                cam.data.clip_end = dist * 10.0

                # camera-relative key light: behind/above/right of camera,
                # aimed at the target, so every view shows a lit side
                rot = cam.rotation_euler.to_matrix()
                back = rot @ Vector((0.0, 0.0, 1.0))
                up = rot @ Vector((0.0, 1.0, 0.0))
                right = rot @ Vector((1.0, 0.0, 0.0))
                key = (back * 0.7 + up * 0.55 + right * 0.3).normalized()
                light.location = center + key * dist * 0.9
                light.rotation_euler = (
                    center - light.location).to_track_quat("-Z", "Y").to_euler()
                light.data.energy = 3.0

                path = os.path.join(self.renders_dir, f"{stamp}_{target_name}_{view}.png")
                scene.render.filepath = path
                with bpy.context.temp_override(scene=scene):
                    bpy.ops.render.render(write_still=True)
                bpy.context.view_layer.update()
                visual = self._analyze_render(path, scene, cam, corners, resolution)
                outputs.append({"view": view, "path": path, "visual": visual})
        finally:
            scene.render.engine = old_engine
            scene.camera = old_camera
            (scene.render.resolution_x, scene.render.resolution_y,
             scene.render.resolution_percentage) = old_res
            scene.render.filepath = oldfilepath
            scene.view_settings.view_transform = old_transform
            scene.world = old_world

        visual_ok = all(o["visual"]["ok"] for o in outputs)
        return {"target": target_name, "renders": outputs,
                "engine": scene.render.engine, "wireframe": wireframe,
                "visual_ok": visual_ok,
                "framing": {"radius": round(radius, 4),
                            "distance": round(dist, 4)}}

    @staticmethod
    def _analyze_render(path: str, scene, cam, corners,
                        resolution: int) -> dict:
        """Measure a written render and cross-check it against the
        projected object bounds. Returns mechanical checks only — presence,
        framing, alignment, illumination, connectivity. Never claims
        likeness or artistic quality."""
        if not os.path.exists(path):
            raise PreconditionsError(f"render was not written: {path}")
        img = bpy.data.images.load(path)
        try:
            w, h = img.size
            px = list(img.pixels)
        finally:
            bpy.data.images.remove(img)
        m = imaging.analyze(px, w, h)
        xs, ys = [], []
        for c in corners:
            co = world_to_camera_view(scene, cam, c)
            xs.append(co.x)
            ys.append(co.y)
        exp = [min(xs), min(ys), max(xs), max(ys)]
        bb = m["foreground_bbox"]
        checks = {
            "present": 0.02 <= m["foreground_fraction"] <= 0.85,
            "framed": all(0.02 <= v <= 0.98 for v in exp),
            "aligned": imaging.bbox_within(
                bb, [exp[0] * w, exp[1] * h, exp[2] * w, exp[3] * h],
                tolerance=max(4.0, 0.02 * min(w, h))),
            "lit": m["dark_foreground_fraction"] <= 0.15,
            "connected": m["components"] == 1,
            "not_border": not m["touches_border"],
        }
        m["expected_bbox_norm"] = [round(v, 4) for v in exp]
        m["checks"] = checks
        m["ok"] = all(checks.values())
        return m

    @staticmethod
    def _pick_engine(scene) -> str:
        candidates = ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH")
        available = {item.identifier
                     for item in scene.render.bl_rna.properties["engine"].enum_items}
        for c in candidates:
            if c in available:
                return c
        return scene.render.engine

    @staticmethod
    def attach_images(renders: List[dict], limit: int = 2) -> List[str]:
        preferred = [r for name in ("front", "three_quarter")
                     for r in renders if r["view"] == name]
        chosen = (preferred or renders)[:limit]
        return [_image_to_data_url(r["path"]) for r in chosen
                if os.path.exists(r["path"])]


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------

class CheckpointService:
    def __init__(self, project: ProjectState, project_dir: str):
        self.project = project
        self.checkpoints_dir = os.path.join(project_dir, "checkpoints")
        self.original_saved = False

    def _ensure_dirs(self) -> None:
        os.makedirs(self.checkpoints_dir, exist_ok=True)

    def protect_original(self) -> Optional[str]:
        """Save a pre-agent copy of the user's file, once. Returns path or None."""
        if self.original_saved:
            return None
        blend_path = bpy.data.filepath
        if not blend_path:
            return None  # unsaved file — nothing to protect yet
        self._ensure_dirs()
        path = os.path.join(self.checkpoints_dir, "pre_agent.blend")
        if not os.path.exists(path):
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        self.original_saved = True
        return path

    def save(self, label: str) -> dict:
        self._ensure_dirs()
        cp_id = f"cp_{time.strftime('%Y%m%d_%H%M%S')}"
        path = os.path.join(self.checkpoints_dir, f"{cp_id}.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        record = self.project.add_checkpoint(label, path, note=f"objects={len(bpy.data.objects)}")
        self.project.save()
        return record

    def list(self) -> dict:
        return {"checkpoints": [
            {"id": cp["id"], "label": cp["label"], "ts": cp["ts"],
             "revision": cp.get("revision"), "exists": os.path.exists(cp["blend_path"])}
            for cp in self.project.checkpoints
        ]}

    def restore(self, checkpoint_id: str) -> dict:
        cp = self.project.get_checkpoint(checkpoint_id)
        if cp is None:
            raise PreconditionsError(f"Checkpoint {checkpoint_id!r} not found",
                                     known=[c["id"] for c in self.project.checkpoints])
        if not os.path.exists(cp["blend_path"]):
            raise PreconditionsError(f"Checkpoint file missing: {cp['blend_path']}")
        self.project.new_revision(label=f"restored:{cp['label']}", parent=None)
        bpy.ops.wm.open_mainfile(filepath=cp["blend_path"])
        self.project.save()
        return {"restored": cp["id"], "label": cp["label"], "path": cp["blend_path"]}


# ---------------------------------------------------------------------------
# execution context
# ---------------------------------------------------------------------------

@dataclass
class BlenderContext:
    """Injected into every operation handler as `ctx`."""

    scene: SceneService
    render: RenderService
    checkpoints: CheckpointService
    project: ProjectState
    registry: OperationRegistry
    project_dir: str = ""
    config: dict = field(default_factory=dict)


def default_project_dir() -> str:
    blend = bpy.data.filepath
    if blend:
        return os.path.join(os.path.dirname(blend), ".artisan")
    return os.path.join(tempfile.gettempdir(), "artisan_project")