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
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import bpy
import bmesh
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from ..core.errors import (ArtisanError, ExecutionError, PreconditionsError,
                           as_error_dict)
from ..core.project import ProjectState
from ..core.restore import RestoreStore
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
    # axis-aligned orthographic views (elevation 0/90): used for reference
    # images whose calibration must match the default view axes exactly
    "ortho_front": (0.0, 0.0),
    "ortho_left": (-90.0, 0.0),
    "ortho_side": (90.0, 0.0),
    "ortho_top": (0.0, 90.0),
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
                     resolution: int = 512, wireframe: bool = False,
                     orthographic: bool = False,
                     show_landmarks: bool = False,
                     show_symmetry_plane: bool = False,
                     show_component_boundaries: bool = False,
                     overlay_mask_path: Optional[str] = None,
                     overlay_color: Optional[Tuple[float, float, float]] = None,
                     landmarks: Optional[List[List[float]]] = None,
                     isolate: bool = False) -> dict:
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

        With `isolate=True`, every object other than the target is hidden
        from the render for the duration of the call (restored afterwards).
        Reference-quality captures and diagnostic overlays must use this:
        stray scene objects (e.g. a startup file's default cube) would
        otherwise contaminate silhouettes and visual checks.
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
        old_cam_type = cam.data.type
        old_ortho_scale = cam.data.ortho_scale
        scene.camera = cam
        if orthographic:
            cam.data.type = "ORTHO"
            cam.data.ortho_scale = 2.0 * radius * 1.15
        outputs: List[dict] = []
        temp_objs: List = []
        temp_mats: List = []
        hidden_objs: List = []
        if isolate:
            for ob in scene.objects:
                if ob is obj:
                    continue
                if not ob.hide_render:
                    ob.hide_render = True
                    hidden_objs.append(ob)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        try:
            temp_objs, temp_mats = self._add_diagnostic_overlays(
                obj, radius, wireframe=wireframe,
                show_landmarks=show_landmarks,
                show_symmetry_plane=show_symmetry_plane,
                show_component_boundaries=show_component_boundaries,
                landmarks=landmarks or [], temp_mats=temp_mats)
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
                entry = {"view": view, "path": path, "visual": visual}
                if overlay_mask_path and os.path.exists(overlay_mask_path):
                    entry["overlay_path"] = self._overlay_silhouette(
                        path, overlay_mask_path,
                        overlay_color or (0.1, 0.9, 0.2))
                outputs.append(entry)
        finally:
            for ob in hidden_objs:
                try:
                    ob.hide_render = False
                except Exception:
                    pass
            for ob in temp_objs:
                try:
                    bpy.data.objects.remove(ob, do_unlink=True)
                except Exception:
                    pass
            for mat in temp_mats:
                try:
                    bpy.data.materials.remove(mat, do_unlink=True)
                except Exception:
                    pass
            cam.data.type = old_cam_type
            cam.data.ortho_scale = old_ortho_scale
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

    # -- diagnostic overlays (§8) -------------------------------------------

    def _emission_mat(self, name: str, color: Tuple[float, float, float],
                      alpha: float = 1.0):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        for n in list(nodes):
            nodes.remove(n)
        out = nodes.new("ShaderNodeOutputMaterial")
        if alpha >= 1.0:
            em = nodes.new("ShaderNodeEmission")
            em.inputs[0].default_value = (*color, 1.0)
            mat.node_tree.links.new(em.outputs[0], out.inputs[0])
        else:
            bsdf = nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.inputs["Base Color"].default_value = (*color, 1.0)
            bsdf.inputs["Alpha"].default_value = alpha
            mat.node_tree.links.new(bsdf.outputs[0], out.inputs[0])
            mat.blend_method = 'BLEND'
        return mat

    def _add_diagnostic_overlays(self, obj, radius, wireframe,
                                 show_landmarks, show_symmetry_plane,
                                 show_component_boundaries, landmarks,
                                 temp_mats):
        """Create temporary, topology-faithful diagnostic geometry. Every
        object/material returned here is removed after rendering; the user's
        object is never modified."""
        temp_objs: List = []
        scene_coll = bpy.context.scene.collection
        if wireframe:
            dup = obj.copy()
            dup.data = obj.data.copy()
            dup.name = obj.name + "_ArtisanWire"
            mod = dup.modifiers.new("artisan_wire", 'WIREFRAME')
            mod.thickness = max(radius * 0.006, 1e-4)
            mod.use_replace = True
            mat = self._emission_mat("ArtisanWireMat", (0.05, 0.05, 0.05))
            dup.data.materials.clear()
            dup.data.materials.append(mat)
            scene_coll.objects.link(dup)
            temp_objs.append(dup)
            temp_mats.append(mat)
        if show_component_boundaries:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bnd_keys = {frozenset((e.verts[0].index, e.verts[1].index))
                        for e in bm.edges if len(e.link_faces) != 2}
            if bnd_keys:
                for e in list(bm.edges):
                    if frozenset((e.verts[0].index, e.verts[1].index)) \
                            not in bnd_keys:
                        bm.edges.remove(e)
                keep = set()
                for key in bnd_keys:
                    keep.update(key)
                for v in list(bm.verts):
                    if v.index not in keep:
                        bm.verts.remove(v)
                me = bpy.data.meshes.new(obj.name + "_ArtisanBounds")
                bm.to_mesh(me)
                bm.free()
                ob = bpy.data.objects.new(me.name, me)
                ob.modifiers.new("skin", 'SKIN')
                r = max(radius * 0.01, 1e-4)
                for sv in me.skin_vertices[0].data:
                    sv.radius = (r, r)
                mat = self._emission_mat("ArtisanBoundsMat", (0.9, 0.1, 0.1))
                me.materials.append(mat)
                scene_coll.objects.link(ob)
                temp_objs.append(ob)
                temp_mats.append(mat)
            else:
                bm.free()
        if show_landmarks and landmarks:
            bm = bmesh.new()
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
            me = bpy.data.meshes.new("ArtisanMarkMesh")
            bm.to_mesh(me)
            bm.free()
            mat = self._emission_mat("ArtisanMarkMat", (0.1, 0.9, 0.2))
            me.materials.append(mat)
            r = max(radius * 0.02, 1e-3)
            for co in landmarks:
                ob = bpy.data.objects.new("ArtisanMark", me)
                ob.location = (co[0], co[1], co[2])
                ob.scale = (r, r, r)
                scene_coll.objects.link(ob)
                temp_objs.append(ob)
            temp_mats.append(mat)
        if show_symmetry_plane:
            ext = max(obj.dimensions) * 0.75 + radius * 0.2
            bm = bmesh.new()
            v1 = bm.verts.new((0, -ext, -ext))
            v2 = bm.verts.new((0, ext, -ext))
            v3 = bm.verts.new((0, ext, ext))
            v4 = bm.verts.new((0, -ext, ext))
            bm.faces.new((v1, v2, v3, v4))
            me = bpy.data.meshes.new("ArtisanSymPlane")
            bm.to_mesh(me)
            bm.free()
            ob = bpy.data.objects.new(me.name, me)
            ob.location = obj.location
            mat = self._emission_mat("ArtisanPlaneMat", (0.2, 0.4, 0.9),
                                     alpha=0.3)
            me.materials.append(mat)
            scene_coll.objects.link(ob)
            temp_objs.append(ob)
            temp_mats.append(mat)
        return temp_objs, temp_mats

    def _overlay_silhouette(self, render_path: str, mask_path: str,
                            color: Tuple[float, float, float]) -> str:
        """Draw the reference silhouette boundary over a render and save a
        separate overlay file (the render itself is left untouched)."""
        from ..engine import silhouette as sil_engine
        img = bpy.data.images.load(render_path)
        try:
            w, h = img.size
            buf = list(img.pixels)
        finally:
            bpy.data.images.remove(img)
        mimg = bpy.data.images.load(mask_path)
        try:
            mw, mh = mimg.size
            mpx = list(mimg.pixels)
        finally:
            bpy.data.images.remove(mimg)
        if (mw, mh) != (w, h):
            # nearest resample of the mask to the render resolution
            res_mask = bytearray(w * h)
            for y in range(h):
                for x in range(w):
                    sx = min(x * mw // w, mw - 1)
                    sy = min(y * mh // h, mh - 1)
                    res_mask[y * w + x] = 1 if mpx[4 * (sy * mw + sx) + 3] \
                        >= 0.5 else 0
            mask = res_mask
        else:
            mask = bytearray(1 if mpx[4 * i + 3] >= 0.5 else 0
                             for i in range(w * h))
        for (x, y) in sil_engine.boundary_pixels(mask, w, h):
            i = 4 * (y * w + x)
            buf[i] = color[0]
            buf[i + 1] = color[1]
            buf[i + 2] = color[2]
            buf[i + 3] = max(buf[i + 3], 1.0)
        out_path = render_path[:-4] + "_overlay.png" \
            if render_path.endswith(".png") else render_path + "_overlay.png"
        out = bpy.data.images.new("overlay", w, h, alpha=True)
        out.pixels = buf
        out.filepath_raw = out_path
        out.file_format = "PNG"
        out.save()
        bpy.data.images.remove(out)
        return out_path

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
        self.project_dir = project_dir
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
        # unique suffix: second-granularity timestamps collide when two saves
        # land in the same second (e.g. base + emergency pre-restore), which
        # would silently overwrite the earlier checkpoint file
        cp_id = (f"cp_{time.strftime('%Y%m%d_%H%M%S')}"
                 f"_{uuid.uuid4().hex[:8]}")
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

    def restore(self, checkpoint_id: str, request_id: Optional[str] = None,
                client: Optional[str] = None) -> dict:
        """Restore the scene to a checkpoint (M4.2 safe-restore architecture).

        Mechanism: in-process APPEND restore via ``bpy.data.libraries.load``.
        The previous implementation called ``bpy.ops.wm.open_mainfile``
        synchronously inside the backend's timer pump; that discards the
        running session (and the Python frame executing the timer) from
        inside the event loop, which silently kills a live GUI process.
        The append path performs a controlled data-level transition instead:
        the transport, timer pump, approvals, and listener all survive, and
        the terminal outcome is published in-band over the protocol.

        Transaction lifecycle (durable record in ``core.restore``):
        requested -> accepted -> transitioning -> verified | failed.
        A pre-restore emergency checkpoint protects the current scene, so a
        failed or interrupted restore never destroys user work without a
        rollback path. Success is only reported after the restored scene is
        verified (object inventory + geometry presence); it is never inferred
        from transport-level facts.
        """
        cp = self.project.get_checkpoint(checkpoint_id)
        if cp is None:
            raise PreconditionsError(f"Checkpoint {checkpoint_id!r} not found",
                                     known=[c["id"] for c in self.project.checkpoints])
        blend_path = self._safe_checkpoint_path(cp["blend_path"])
        store = RestoreStore(self.project_dir)
        generation = self._backend_generation()
        txn = store.create(cp["id"], cp["label"], blend_path,
                           request_id=request_id, client=client,
                           generation=generation)
        # approval was granted by the transport before this ran; record it
        store.set_state(txn, "accepted")
        try:
            # 1. safety net: checkpoint the CURRENT scene before touching it
            pre = self.save(f"pre_restore_{cp['label']}")
            txn.emergency_checkpoint_id = pre["id"]
            txn.before_manifest = self._scene_manifest()
            store.save(txn)
            # 2. transition: clear the scene, append the checkpoint's objects
            store.set_state(txn, "transitioning")
            names = self._file_object_names(blend_path)
            self._clear_scene_objects()
            self._append_objects(blend_path, names)
            bpy.context.view_layer.update()
            # 3. verify the restored state before claiming success
            txn.after_manifest = self._scene_manifest()
            self._verify_restore(cp["id"], names, txn)
            # 4. durable record + project history, only after verification
            store.set_state(txn, "verified",
                            note=f"restored {len(names)} object(s) "
                                 f"and verified the scene state")
            revision = self.project.new_revision(
                label=f"restored:{cp['label']}")
            from ..core.project import OpRecord
            self.project.record_op(OpRecord(
                operation="checkpoint.restore",
                params={"checkpoint_id": cp["id"], "label": cp["label"],
                        "transaction_id": txn.id},
                ok=True, revision=revision))
            self.project.save()
            return {"restored": cp["id"], "label": cp["label"],
                    "path": blend_path, "transaction_id": txn.id,
                    "state": txn.state,
                    "emergency_checkpoint_id": txn.emergency_checkpoint_id,
                    "objects_restored": len(names),
                    "revision": revision,
                    "note": "In-process append restore; the backend session, "
                            "transport, and approvals survived the "
                            "transition. Emergency pre-restore checkpoint: "
                            f"{txn.emergency_checkpoint_id}."}
        except Exception as exc:  # noqa: BLE001 — record honestly, re-raise
            store.set_state(txn, "failed",
                            note="restore transition failed; scene state is "
                                 "reported by the error, not assumed")
            txn.error = as_error_dict(exc)
            store.save(txn)
            raise

    def restore_status(self, transaction_id: Optional[str] = None) -> dict:
        """Durable restore-transaction status (reconciliation path)."""
        store = RestoreStore(self.project_dir)
        data = store.status(transaction_id)
        data["states"] = {
            "terminal": ["verified", "failed", "cancelled", "indeterminate"],
            "non_terminal": ["requested", "awaiting_approval", "accepted",
                             "transitioning"],
            "note": "An 'indeterminate' transaction means the process died "
                    "mid-restore; the outcome was NOT retried and must not "
                    "be assumed successful. Inspect the scene or restore "
                    "from the emergency checkpoint.",
        }
        return data

    # -- restore helpers (main thread only) -----------------------------------

    def _safe_checkpoint_path(self, blend_path: str) -> str:
        """Resolve a checkpoint path and refuse anything outside the managed
        checkpoint directory (no traversal, no substitution)."""
        if not blend_path:
            raise PreconditionsError("Checkpoint has no blend_path")
        real_root = os.path.realpath(self.checkpoints_dir)
        real = os.path.realpath(blend_path)
        if real != os.path.join(real_root, os.path.basename(real)):
            raise PreconditionsError(
                "Checkpoint path escapes the managed checkpoint directory",
                path=blend_path)
        if not os.path.exists(real):
            raise PreconditionsError(f"Checkpoint file missing: {blend_path}")
        if not real.endswith(".blend"):
            raise PreconditionsError(
                "Checkpoint file is not a .blend file", path=blend_path)
        return real

    @staticmethod
    def _backend_generation() -> Optional[str]:
        try:
            from ..backend import transport as backend_transport
            t = backend_transport.get_transport()
            return getattr(t, "generation", None)
        except Exception:  # noqa: BLE001 — generation is diagnostic only
            return None

    @staticmethod
    def _file_object_names(blend_path: str) -> List[str]:
        """Read-only inventory of the checkpoint file's objects."""
        with bpy.data.libraries.load(blend_path, link=False) as (src, _dst):
            return [n for n in src.objects if n]

    @staticmethod
    def _clear_scene_objects() -> None:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)

    @staticmethod
    def _append_objects(blend_path: str, names: List[str]) -> None:
        """Append the checkpoint's objects and link them into the scene.

        NOTE: ``dst.objects = names`` resolves the names to datablocks, but
        the destination collection's contents are only valid while the
        library context is open; names must be passed as a COPY (the RNA
        assignment mutates the list in place) and datablocks re-resolved by
        name afterwards — verified empirically on Blender 5.3.1.
        """
        with bpy.data.libraries.load(blend_path, link=False) as (src, dst):
            dst.objects = list(names)
        scene = bpy.context.scene
        missing: List[str] = []
        for name in names:
            obj = bpy.data.objects.get(name)
            if obj is None:
                missing.append(name)
                continue
            if obj.name not in scene.objects:
                scene.collection.objects.link(obj)
        if missing:
            raise ExecutionError(
                "Checkpoint objects could not be resolved after append",
                missing=missing)

    def _scene_manifest(self) -> dict:
        objects = {}
        for obj in bpy.data.objects:
            entry = {"type": obj.type,
                     "location": [round(float(c), 4) for c in obj.location]}
            if obj.type == "MESH" and obj.data is not None:
                entry["vertices"] = len(obj.data.vertices)
                entry["faces"] = len(obj.data.polygons)
            objects[obj.name] = entry
        return {"objects": objects, "count": len(objects)}

    @staticmethod
    def _verify_restore(checkpoint_id: str, names: List[str],
                        txn) -> None:
        """Verify the post-restore scene before success is claimed.

        Checks: every checkpoint object is present in the scene with geometry
        (meshes have vertices), and no objects outside the checkpoint
        survived the transition (exact-rollback requirement).
        """
        scene_names = {o.name for o in bpy.context.scene.objects}
        missing = sorted(set(names) - scene_names)
        if missing:
            raise ExecutionError(
                "Restore verification failed: checkpoint objects missing "
                "from the scene",
                checkpoint_id=checkpoint_id, missing=missing,
                transaction_id=txn.id)
        empty_meshes = []
        for name in names:
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.type == "MESH" and obj.data is not None:
                if len(obj.data.vertices) == 0:
                    empty_meshes.append(name)
        if empty_meshes:
            raise ExecutionError(
                "Restore verification failed: appended meshes have no "
                "geometry",
                checkpoint_id=checkpoint_id, empty_meshes=empty_meshes,
                transaction_id=txn.id)
        extras = sorted(scene_names - set(names))
        if extras:
            # objects outside the checkpoint survived the transition — the
            # scene is not an exact rollback; report, do not claim verified
            raise ExecutionError(
                "Restore verification failed: scene contains objects not in "
                "the checkpoint",
                checkpoint_id=checkpoint_id, extras=extras,
                transaction_id=txn.id)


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