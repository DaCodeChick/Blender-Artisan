"""Milestone-3 reference-driven modeling operations.

Adds the reference/calibration/landmark/silhouette catalog to the same
OperationRegistry as Milestones 1-2 — the agent-facing surface stays the
generic seven tools; these are more of the catalog, found via `discover`.

Division of labour (unchanged):
  * metadata model, coordinate math, landmark constraints, silhouette
    extraction/comparison and mesh projection live in pure engine modules
    (`references`, `coords`, `landmarks`, `silhouette`) and are unit-tested
    without bpy;
  * this module adapts them to Blender on the main thread: file checks,
    managed copies, image pixel IO, measured landmarks, mask PNGs.

Ownership: reference images are *not* embedded in project.json. A
reference either points at a user path (owned_copy=False) or at a copy
made into <project_dir>/references/ at registration time
(owned_copy=True). Removal deletes a managed copy only when the project
owns it.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

import bpy
from mathutils import Vector

from ..core.errors import ExecutionError, PreconditionsError
from ..core.params import ParamGroup, ParamSpec
from ..core.registry import Operation, OperationRegistry
from ..engine import coords as coords_engine
from ..engine import landmarks as lm_engine
from ..engine import references as ref_engine
from ..engine import silhouette as sil_engine
from .services import BlenderContext

_MASK_DIR = os.path.join("references", "masks")


# ---------------------------------------------------------------------------
# image IO helpers
# ---------------------------------------------------------------------------

def _image_pixels(path: str) -> Tuple[int, int, List[float]]:
    if not os.path.exists(path):
        raise PreconditionsError(
            f"reference file not found: {path!r} — provide an existing "
            f"image path; the file must exist when the operation runs")
    img = bpy.data.images.load(path)
    try:
        w, h = img.size
        if w == 0 or h == 0:
            raise ExecutionError(f"{path!r} is not a readable image")
        px = list(img.pixels)
    finally:
        bpy.data.images.remove(img)
    return w, h, px


def _has_alpha(px: List[float], w: int, h: int) -> bool:
    n = w * h
    step = max(1, n // 4096)
    for i in range(0, n, step):
        a = px[4 * i + 3]
        if a < 0.999:
            return True
    return False


def _save_rgba(path: str, w: int, h: int, buf: List[float]) -> None:
    """Write a flat RGBA buffer (bottom-up rows) to PNG via Blender."""
    img = bpy.data.images.new(os.path.basename(path) or "mask", w, h,
                              alpha=True)
    img.pixels = buf
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def _save_mask(path: str, w: int, h: int, mask: bytearray) -> None:
    buf = [0.0] * (w * h * 4)
    for y in range(h):
        for x in range(w):
            if mask[y * w + x]:
                i = 4 * ((h - 1 - y) * w + x)  # flip to bottom-up
                buf[i:i + 4] = [1.0, 1.0, 1.0, 1.0]
    _save_rgba(path, w, h, buf)


def _store(ctx: BlenderContext) -> ref_engine.ReferenceStore:
    return ref_engine.ReferenceStore.from_payload(ctx.project.references)


def _persist(ctx: BlenderContext, store: ref_engine.ReferenceStore) -> None:
    ctx.project.references = store.to_payload()
    ctx.project.save()


def _obj_world_geometry(obj) -> Tuple[List[float], List[List[int]]]:
    mw = obj.matrix_world
    positions = [0.0] * (len(obj.data.vertices) * 3)
    for i, v in enumerate(obj.data.vertices):
        co = mw @ v.co
        positions[3 * i:3 * i + 3] = (co.x, co.y, co.z)
    faces = [list(poly.vertices) for poly in obj.data.polygons]
    return positions, faces


def _ref_mask(ctx: BlenderContext, reference_id: str,
              background_rgb: Optional[List[float]],
              alpha_threshold: float) -> Tuple[ref_engine.ReferenceSpec,
                                               bytearray, int, int, str]:
    store = _store(ctx)
    spec = store.get(reference_id)
    if spec is None:
        raise PreconditionsError(f"unknown reference {reference_id!r}")
    path = spec.effective_path(ctx.project_dir)
    if not os.path.exists(path):
        raise PreconditionsError(
            f"reference {reference_id!r} file missing: {path} — re-register "
            f"or restore the image")
    w, h, px = _image_pixels(path)
    if _has_alpha(px, w, h):
        mask = sil_engine.mask_from_alpha(px, w, h, alpha_threshold)
        method = "alpha"
    elif background_rgb:
        mask = sil_engine.mask_from_solid_background(
            px, w, h, background_rgb)
        method = "solid_background"
    else:
        raise PreconditionsError(
            f"reference {reference_id!r} has an opaque background and no "
            f"alpha channel: foreground is ambiguous; provide "
            f"background_rgb or register an explicit mask")
    return spec, mask, w, h, method


# ---------------------------------------------------------------------------
# handlers
# ---------------------------------------------------------------------------

def _op_reference_set(ctx: BlenderContext, p: dict) -> dict:
    src = p.get("source_path", "")
    rid = (p.get("id") or "").strip()
    warnings: List[str] = []
    if not rid:
        rid = f"ref_{len(ctx.project.references) + 1:03d}"
    w = h = 0
    if src:
        w, h, _ = _image_pixels(src)
    d = {
        "id": rid,
        "target_name": p.get("target_name", ""),
        "role": p.get("role", "front"),
        "custom_role": p.get("custom_role", ""),
        "projection": p.get("projection", "unknown"),
        "source_path": src,
        "owned_copy": False,
        "width_px": p.get("width_px", 0) or w,
        "height_px": p.get("height_px", 0) or h,
        "coordinate": p.get("coordinate") or {},
        "scale": p.get("scale") or {},
        "calibration": p.get("calibration"),
        "provenance": p.get("provenance", "user"),
        "notes": p.get("notes", ""),
    }
    if p.get("width_px") and int(p["width_px"]) != w:
        warnings.append(f"provided width_px {p['width_px']} != measured {w}")
    if p.get("height_px") and int(p["height_px"]) != h:
        warnings.append(f"provided height_px {p['height_px']} != measured {h}")
    # managed copy when the source lives outside the project directory
    managed = None
    real_src = os.path.realpath(src) if src else ""
    real_dir = os.path.realpath(ctx.project_dir)
    if real_src and not real_src.startswith(real_dir + os.sep):
        ext = os.path.splitext(src)[1] or ".png"
        managed = os.path.join("references", f"{rid}{ext}")
        os.makedirs(os.path.join(ctx.project_dir, "references"),
                    exist_ok=True)
        dst = os.path.join(ctx.project_dir, managed)
        shutil.copy2(src, dst)
        d["managed_path"] = managed
        d["owned_copy"] = True
    store = _store(ctx)
    spec = store.add(d)
    _persist(ctx, store)
    return {"reference": spec.to_dict(), "warnings": warnings}


def _op_reference_get(ctx: BlenderContext, p: dict) -> dict:
    store = _store(ctx)
    items = store.list(target_name=p.get("target_name"))
    if p.get("id"):
        items = [d for d in items if d["id"] == p["id"]]
        if not items:
            raise PreconditionsError(f"unknown reference {p['id']!r}")
    out = []
    for d in items:
        spec = ref_engine.ReferenceSpec.from_dict(d)
        path = spec.effective_path(ctx.project_dir)
        d = dict(d)
        d["file_exists"] = os.path.exists(path)
        d["effective_path"] = path
        out.append(d)
    return {"references": out, "count": len(out)}


def _op_reference_remove(ctx: BlenderContext, p: dict) -> dict:
    rid = p.get("id", "")
    store = _store(ctx)
    removed = store.remove(rid)
    if removed is None:
        raise PreconditionsError(f"unknown reference {rid!r}")
    spec = ref_engine.ReferenceSpec.from_dict(removed)
    file_deleted = False
    if spec.owned_copy and spec.managed_path:
        managed = os.path.join(ctx.project_dir, spec.managed_path)
        if os.path.exists(managed):
            os.remove(managed)
            file_deleted = True
    _persist(ctx, store)
    return {"removed": removed, "managed_file_deleted": file_deleted}


def _op_reference_calibrate(ctx: BlenderContext, p: dict) -> dict:
    rid = p.get("id", "")
    store = _store(ctx)
    spec = store.get(rid)
    if spec is None:
        raise PreconditionsError(f"unknown reference {rid!r}")
    if spec.projection != "orthographic":
        return {
            "calibrated": False,
            "reference": rid,
            "uncertainty": coords_engine.perspective_uncertainty(
                {"projection": spec.projection}),
            "notes": ["perspective/unknown references are never calibrated "
                      "as orthographic; exact dimensional correspondence "
                      "cannot be claimed"],
        }
    try:
        if spec.role in coords_engine.DEFAULT_VIEW_AXES:
            u, d = coords_engine.default_axes(spec.role)
        else:
            u = d = None
        base = spec.calibration
        if base is None:
            if u is None:
                raise PreconditionsError(
                    f"role {spec.role!r} has no default axes; supply an "
                    f"explicit calibration")
            base = {"projection": "orthographic",
                    "u_axis": list(u), "d_axis": list(d),
                    "origin_world": [0.0, 0.0, 0.0],
                    "origin_px": [0.0, 0.0], "world_per_pixel": 1.0}
        base = dict(base)
        if p.get("calibration"):
            base = dict(p["calibration"])
        kd = p.get("known_dimension")
        if kd:
            base = coords_engine.solve_scale_from_known_dimension(
                base, float(kd["world_length"]), float(kd["pixel_length"]))
        corr = p.get("correspondences")
        if corr:
            if len(corr) < 2:
                raise PreconditionsError(
                    "landmark calibration needs at least 2 correspondences")
            for c in corr[:2]:
                if not isinstance(c, dict) or "image_px" not in c \
                        or "world" not in c:
                    raise PreconditionsError(
                        "correspondences need {image_px: [u, v], world: "
                        "[x, y, z]}")
            base = coords_engine.solve_ortho_from_two_points(
                corr[0]["image_px"], corr[1]["image_px"],
                corr[0]["world"], corr[1]["world"], base)
        calib = coords_engine.validate_calibration(base)
    except coords_engine.CalibrationError as exc:
        raise PreconditionsError(f"calibration invalid: {exc}") from exc
    spec = ref_engine.ReferenceSpec.from_dict(store.update_calibration(
        rid, calib))
    _persist(ctx, store)

    # Pairwise cross-view consistency always runs. Absolute-dimension
    # checking is intentionally not performed for rendered references
    # because the orthographic framing margin makes absolute extent checks
    # invalid; callers may still pass `dimensions` for reporting.
    role_calibs = {}
    role_extents = {}
    for other in _store(ctx).list(target_name=spec.target_name):
        o = ref_engine.ReferenceSpec.from_dict(other)
        if o.calibration and o.calibration.get("projection") == \
                "orthographic" and o.width_px and o.height_px:
            role_calibs[o.role] = o.calibration
            role_extents[o.role] = (o.width_px, o.height_px)
    consistency = coords_engine.check_view_consistency(
        role_calibs, role_extents,
        tolerance=float(p.get("consistency_tolerance", 0.05)))
    return {"calibrated": True, "reference": rid,
            "calibration": spec.calibration, "consistency": consistency}


def _measure_extremum(obj, rule: dict) -> List[float]:
    axis = rule.get("axis", "z")
    which = rule.get("which", "max")
    idx = {"x": 0, "y": 1, "z": 2}.get(axis)
    if idx is None:
        raise PreconditionsError(f"measure axis {axis!r} must be x/y/z")
    positions, _ = _obj_world_geometry(obj)
    best = None
    for i in range(len(positions) // 3):
        v = positions[3 * i + idx]
        if best is None or (v > best[0] if which == "max" else v < best[0]):
            best = (v, i)
    if best is None:
        raise PreconditionsError("cannot measure: empty mesh")
    co = [positions[3 * best[1] + k] for k in range(3)]
    return co


def _op_landmark_set(ctx: BlenderContext, p: dict) -> dict:
    d = {k: p.get(k) for k in ("name", "provenance", "confidence", "visible",
                               "occluded_by", "tolerance", "priority",
                               "symmetry_with", "relative_to", "notes")
         if p.get(k) is not None}
    d["world"] = p.get("world")
    d["ref_points"] = p.get("ref_points") or {}
    d["component"] = p.get("component", "")
    measure = p.get("measure")
    if measure:
        obj = bpy.data.objects.get(measure.get("object", ""))
        if obj is None or obj.type != "MESH":
            raise PreconditionsError(
                f"measure.object {measure.get('object')!r} is not a mesh")
        d["world"] = _measure_extremum(obj, measure)
        d["provenance"] = "measured"
        d["measure"] = measure
    validated = lm_engine.validate_landmark(d)
    items = [lm for lm in ctx.project.landmarks
             if lm.get("name") != validated["name"]]
    items.append(validated)
    ctx.project.landmarks = items
    ctx.project.save()
    return {"landmark": validated}


def _op_landmark_list(ctx: BlenderContext, p: dict) -> dict:
    items = list(ctx.project.landmarks)
    if p.get("name"):
        items = [lm for lm in items if lm.get("name") == p["name"]]
    if p.get("component"):
        items = [lm for lm in items
                 if lm.get("component") == p["component"]]
    return {"landmarks": items, "count": len(items)}


def _op_landmark_check(ctx: BlenderContext, p: dict) -> dict:
    obj = bpy.data.objects.get(p.get("object", "")) \
        if p.get("object") else None
    landmarks = [lm_engine.validate_landmark(lm)
                 for lm in ctx.project.landmarks]
    overrides: Dict[str, List[float]] = dict(p.get("overrides") or {})

    def _nearest_distance(obj, world):
        # M5: surface distance, not vertex distance — center-of-face
        # landmarks (e.g. the centre of a cap) have no vertex at their
        # position, and vertex-only verification reports false violations.
        # closest_point_on_mesh measures distance to the actual surface;
        # the vertex scan remains the fallback for contexts without it.
        try:
            hit = obj.closest_point_on_mesh(world)
            if hit and hit[0]:
                loc = hit[1]
                return math.sqrt(sum((loc[k] - world[k]) ** 2
                                     for k in range(3)))
        except (AttributeError, RuntimeError, TypeError):
            pass
        positions, _ = _obj_world_geometry(obj)
        best = None
        for i in range(len(positions) // 3):
            d = sum((positions[3 * i + k] - world[k]) ** 2
                    for k in range(3))
            if best is None or d < best:
                best = d
        return best ** 0.5

    def _applies_to(lm, obj) -> bool:
        # M5: a landmark carrying a component field is verified against
        # that component only. "A/B interface" landmarks apply to A (the
        # first named component); an empty component applies to any object.
        comp = (lm.get("component") or "").strip()
        if not comp or obj is None:
            return True
        first = comp.split("/")[0].strip()
        return first == obj.name

    # verification pass (also decides which stored positions constraints
    # may rely on: a user landmark whose position no longer exists on the
    # geometry is stale -> its constraints become unmeasured, never passed)
    verification = []
    constraint_positions: Dict[str, List[float]] = dict(overrides)
    for lm in landmarks:
        entry = {"name": lm["name"], "provenance": lm["provenance"]}
        if lm.get("measure") and obj is not None:
            measured = _measure_extremum(obj, lm["measure"])
            constraint_positions[lm["name"]] = measured
            entry["status"] = "measured"
            entry["world"] = [round(c, 6) for c in measured]
        elif lm["provenance"] == "inferred":
            entry["status"] = "inferred"
            entry["note"] = ("inferred landmark: never presented as "
                             "verified ground truth")
            if lm.get("world"):
                constraint_positions.setdefault(lm["name"],
                                               list(lm["world"]))
        elif obj is not None and lm.get("world"):
            if not _applies_to(lm, obj):
                # M5: belongs to another component — not a violation here;
                # constraints may still rely on its stored position, and the
                # per-component verification signal stays honest.
                entry["status"] = "not_applicable"
                entry["note"] = (
                    f"landmark belongs to {lm.get('component')!r}, not "
                    f"{obj.name!r}")
                constraint_positions.setdefault(lm["name"],
                                               list(lm["world"]))
            else:
                dist = _nearest_distance(obj, lm["world"])
                ok = dist <= lm["tolerance"]
                entry["status"] = "verified" if ok else "violated"
                entry["distance"] = round(dist, 6)
                if ok:
                    constraint_positions[lm["name"]] = list(lm["world"])
                else:
                    constraint_positions[lm["name"]] = None
        elif lm.get("world"):
            entry["status"] = "unverified"
            constraint_positions[lm["name"]] = list(lm["world"])
        else:
            entry["status"] = "unmeasured"
        verification.append(entry)
    constraints = p.get("constraints") or ctx.project.landmark_constraints
    validated_constraints = [lm_engine.validate_constraint(c)
                             for c in constraints]
    results = lm_engine.evaluate_constraints(landmarks,
                                             validated_constraints,
                                             constraint_positions)
    passed = bool(results) and all(r["passed"] for r in results
                                   if r["severity"] == "mandatory")
    out = {"results": results, "verification": verification,
           "passed": passed}
    if obj is None:
        out["verification_note"] = (
            "no object supplied: landmark positions are unverified; "
            "constraints were evaluated against stored positions only")
    return out


def _op_silhouette_extract(ctx: BlenderContext, p: dict) -> dict:
    rid = p.get("reference_id", "")
    spec, mask, w, h, method = _ref_mask(
        ctx, rid, p.get("background_rgb"),
        float(p.get("alpha_threshold", 0.5)))
    os.makedirs(os.path.join(ctx.project_dir, _MASK_DIR), exist_ok=True)
    out_rel = os.path.join(_MASK_DIR, f"{rid}_mask.png")
    out_path = os.path.join(ctx.project_dir, out_rel)
    _save_mask(out_path, w, h, mask)
    result = {
        "reference_id": rid,
        "method": method,
        "resolution": [w, h],
        "area": sil_engine.area(mask),
        "bbox": sil_engine.bbox(mask, w, h),
        "mask_path": out_path,
    }
    if spec.projection != "orthographic":
        result["warning"] = (
            f"reference projection is {spec.projection!r}: silhouette shape "
            f"usable, scale not metrically known")
    return result


def _op_silhouette_project(ctx: BlenderContext, p: dict) -> dict:
    obj = bpy.data.objects.get(p.get("object", ""))
    if obj is None or obj.type != "MESH":
        raise PreconditionsError(f"object {p.get('object')!r} is not a mesh")
    role = p.get("role", "front")
    calib = p.get("calibration")
    if calib is None and p.get("reference_id"):
        spec = _store(ctx).get(p["reference_id"])
        if spec is not None:
            calib = spec.calibration
    if calib is None:
        if role not in coords_engine.DEFAULT_VIEW_AXES:
            raise PreconditionsError(
                f"role {role!r} has no default axes; supply calibration")
        u, d = coords_engine.default_axes(role)
        # axes-only fallback: no world_per_pixel/origin_px, so the
        # projector stays in auto-fit mode (exact calibration mapping
        # requires a real calibration, never a synthetic one)
        calib = {"projection": "orthographic", "u_axis": list(u),
                 "d_axis": list(d)}
    positions, faces = _obj_world_geometry(obj)
    resolution = int(p.get("resolution", 256))
    mask = sil_engine.project_mesh_silhouette(
        positions, faces, projection="orthographic",
        resolution=resolution, calib=calib,
        margin=float(p.get("margin", 0.08)))
    os.makedirs(os.path.join(ctx.project_dir, _MASK_DIR), exist_ok=True)
    out_rel = os.path.join(_MASK_DIR, f"{obj.name}_{role}_proj.png")
    out_path = os.path.join(ctx.project_dir, out_rel)
    _save_mask(out_path, resolution, resolution, mask)
    return {"object": obj.name, "role": role,
            "resolution": [resolution, resolution],
            "area": sil_engine.area(mask),
            "bbox": sil_engine.bbox(mask, resolution, resolution),
            "mask_path": out_path}


def _op_silhouette_compare(ctx: BlenderContext, p: dict) -> dict:
    rid = p.get("reference_id", "")
    # M5 C2/C4: assembly comparison — `objects` projects the UNION of
    # several meshes against one reference (additive; `object` stays valid
    # for single-mesh comparison). A single projection of one component
    # cannot measure an assembly's silhouette agreement.
    obj_names = p.get("objects") or []
    if obj_names:
        if not isinstance(obj_names, list) or not obj_names:
            raise PreconditionsError("objects must be a non-empty list")
        objs = []
        for n in obj_names:
            o = bpy.data.objects.get(n)
            if o is None or o.type != "MESH":
                raise PreconditionsError(f"object {n!r} is not a mesh")
            objs.append(o)
        obj = objs[0]
    else:
        obj = bpy.data.objects.get(p.get("object", ""))
        if obj is None or obj.type != "MESH":
            raise PreconditionsError(f"object {p.get('object')!r} is not a mesh")
        objs = [obj]
    spec, ref_mask, w, h, method = _ref_mask(
        ctx, rid, p.get("background_rgb"),
        float(p.get("alpha_threshold", 0.5)))
    role = p.get("role", "front")
    calib = p.get("calibration") or (spec.calibration
                                     if spec.calibration else None)
    if calib is None:
        if role not in coords_engine.DEFAULT_VIEW_AXES:
            raise PreconditionsError(
                f"role {role!r} has no default axes; supply calibration")
        u, d = coords_engine.default_axes(role)
        # axes-only fallback: no world_per_pixel/origin_px, so the
        # projector stays in auto-fit mode (exact calibration mapping
        # requires a real calibration, never a synthetic one)
        calib = {"projection": "orthographic", "u_axis": list(u),
                 "d_axis": list(d)}
    # M7 metric-validation fix: project in the reference's TRUE (w, h)
    # pixel frame. The historical square min(w, h) buffer truncated any
    # content below the buffer height on non-square references (verified
    # by probe: a slab at 602-688px of a 309x688 reference vanished at
    # res=309 and landed correctly at res=688), and the resample then
    # stretched the survivors. Square references are unaffected
    # (min(w, h) == w == h), so M5-era results are unchanged.
    model_mask = bytearray(w * h)
    for o in objs:
        positions, faces = _obj_world_geometry(o)
        m = sil_engine.project_mesh_silhouette(
            positions, faces, projection="orthographic",
            resolution=(w, h), calib=calib,
            margin=float(p.get("margin", 0.08)))
        if len(objs) == 1:
            model_mask = m
        else:
            for i, v in enumerate(m):
                if v:
                    model_mask[i] = 1
    normalized = bool(p.get("normalized", True))
    res = sil_engine.compare_silhouettes(ref_mask, model_mask, w, h,
                                         normalized=normalized)
    diff = res.pop("diff_rgba")
    os.makedirs(os.path.join(ctx.project_dir, _MASK_DIR), exist_ok=True)
    tag = "_".join(o.name for o in objs) if len(objs) > 1 else obj.name
    # Filesystem-safe diff filename: macOS/EXT4 cap filenames at 255 bytes.
    # An assembly of many components (e.g. a 24-part character) would
    # otherwise overflow when their names are joined. Cap the tag and append
    # a short hash of the full tag so distinct object sets stay distinct.
    _MAX_TAG = 120
    if len(tag) > _MAX_TAG:
        digest = hashlib.sha1(tag.encode("utf-8")).hexdigest()[:8]
        tag = f"{tag[:_MAX_TAG]}_{digest}"
    diff_rel = os.path.join(_MASK_DIR, f"{rid}_{tag}_{role}_diff.png")
    diff_path = os.path.join(ctx.project_dir, diff_rel)
    _save_rgba(diff_path, w, h, diff)
    result = {
        "reference_id": rid, "object": obj.name, "role": role,
        "method": method, "normalized": normalized,
        "resolution": [w, h],
        "iou": res["iou"], "missing_fraction": res["missing_fraction"],
        "excess_fraction": res["excess_fraction"],
        "boundary": res["boundary"],
        "worst_regions": sorted(res["regions"],
                                key=lambda r: (r["iou"] is None,
                                               r["iou"] if r["iou"] is not None
                                               else 0.0))[:4],
        "diff_path": diff_path,
        "honesty_note": ("silhouette agreement is necessary but not "
                         "sufficient evidence of 3D shape correctness; a "
                         "single projection cannot uniquely determine a "
                         "3D model"),
    }
    if len(objs) > 1:
        result["objects"] = [o.name for o in objs]
        result["comparison"] = "union_projection"
    if spec.projection != "orthographic":
        result["warning"] = (
            f"reference projection is {spec.projection!r}: comparison is "
            f"shape-only; metric scale unknown")
    return result


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

def _vec3(name: str, desc: str, required: bool = False) -> ParamSpec:
    return ParamSpec(name=name, type="array",
                     items=ParamSpec(name="c", type="number",
                                     min=-100000, max=100000),
                     min_items=3, max_items=3, description=desc,
                     required=required)


def _vec2(name: str, desc: str) -> ParamSpec:
    return ParamSpec(name=name, type="array",
                     items=ParamSpec(name="c", type="number",
                                     min=-100000, max=100000),
                     min_items=2, max_items=2, description=desc)


def register_reference_ops(reg: OperationRegistry) -> None:
    reg.register(Operation(
        name="reference.set",
        summary="Register or update a modeling reference image.",
        description="Stores reference *metadata* (never the binary): view "
                    "role, projection type, coordinate axes, scale source "
                    "and calibration. Images outside the project directory "
                    "are copied into <project>/references/ (project-owned); "
                    "user paths are referenced in place. Missing or "
                    "unreadable files are reported as actionable errors.",
        params=ParamGroup([
            ParamSpec(name="id", type="string",
                      description="Stable reference id (auto-generated if "
                                  "omitted)."),
            ParamSpec(name="target_name", type="string", required=True,
                      description="Object/component this reference constrains."),
            ParamSpec(name="role", type="enum",
                      enum=["front", "back", "left", "right", "top",
                            "bottom", "three_quarter", "custom"],
                      default="front", description="Semantic view role."),
            ParamSpec(name="custom_role", type="string",
                      description="Free-form role label when role=custom."),
            ParamSpec(name="projection", type="enum",
                      enum=["orthographic", "perspective", "unknown"],
                      default="unknown",
                      description="Projection of the source artwork. Never "
                                  "assume orthographic."),
            ParamSpec(name="source_path", type="string",
                      description="Path to the image file."),
            ParamSpec(name="width_px", type="integer", min=0, max=100000,
                      description="Override recorded width (measured if 0)."),
            ParamSpec(name="height_px", type="integer", min=0, max=100000,
                      description="Override recorded height (measured if 0)."),
            ParamSpec(name="coordinate", type="object",
                      description="Optional {forward_axis[3], up_axis[3]} "
                                  "world axes of the reference's view."),
            ParamSpec(name="scale", type="object",
                      description="Optional scale source: kind "
                                  "known_dimension {axis, world_length, "
                                  "pixel_length} | landmarks {landmarks} | "
                                  "manual {world_per_pixel}."),
            ParamSpec(name="calibration", type="object",
                      description="Optional orthographic calibration dict "
                                  "(see reference.calibrate)."),
            ParamSpec(name="provenance", type="enum",
                      enum=["user", "measured", "inferred"], default="user"),
            ParamSpec(name="notes", type="string", default=""),
        ]),
        tags=["reference", "image", "register", "metadata"],
        handler=_op_reference_set,
    ))

    reg.register(Operation(
        name="reference.get",
        summary="Inspect registered references and file availability.",
        description="Lists reference definitions (filtered by id/target), "
                    "each with its effective path and whether the file "
                    "currently exists on disk.",
        params=ParamGroup([
            ParamSpec(name="id", type="string"),
            ParamSpec(name="target_name", type="string"),
        ]),
        tags=["reference", "inspect", "list"],
        handler=_op_reference_get,
    ))

    reg.register(Operation(
        name="reference.remove",
        summary="Remove a reference definition.",
        description="Deletes the definition; a project-owned managed copy is "
                    "deleted too, user files are never touched.",
        params=ParamGroup([
            ParamSpec(name="id", type="string", required=True),
        ]),
        tags=["reference", "remove", "cleanup"],
        handler=_op_reference_remove,
    ))

    reg.register(Operation(
        name="reference.calibrate",
        summary="Calibrate a reference view to world coordinates.",
        description="Sets orthographic image<->world calibration from an "
                    "explicit dict, a known dimension, or >=2 landmark "
                    "correspondences. Perspective/unknown references are "
                    "never calibrated orthographically — an uncertainty "
                    "report is returned instead. Optionally cross-checks "
                    "calibrated views of the same target against known "
                    "dimensions and reports conflicts.",
        params=ParamGroup([
            ParamSpec(name="id", type="string", required=True),
            ParamSpec(name="calibration", type="object",
                      description="Full orthographic calibration dict."),
            ParamSpec(name="known_dimension", type="object",
                      description="{axis, world_length, pixel_length}."),
            ParamSpec(name="correspondences", type="array",
                      items=ParamSpec(name="c", type="object"),
                      description="[{image_px:[u,v], world:[x,y,z]}, ...] "
                                  "(>=2)."),
            ParamSpec(name="dimensions", type="object",
                      description="Optional known {x,y,z} for cross-view "
                                  "consistency checks."),
            ParamSpec(name="consistency_tolerance", type="number",
                      default=0.05, min=0.0, max=1.0),
        ]),
        tags=["reference", "calibrate", "alignment", "orthographic"],
        handler=_op_reference_calibrate,
    ))

    reg.register(Operation(
        name="landmark.set",
        summary="Create or update a named geometric landmark.",
        description="Landmarks are generic geometry (extrema, corners, "
                    "joints, centers), not anatomy. Provenance is kept "
                    "strictly apart: user-provided, deterministically "
                    "measured (extremum rule against live geometry), or "
                    "inferred. Inferred landmarks are never verified "
                    "ground truth.",
        params=ParamGroup([
            ParamSpec(name="name", type="string", required=True),
            ParamSpec(name="world", type="array",
                      items=ParamSpec(name="c", type="number",
                                      min=-100000, max=100000),
                      min_items=3, max_items=3),
            ParamSpec(name="ref_points", type="object",
                      description="{reference_id: [u, v]} 2D positions."),
            ParamSpec(name="provenance", type="enum",
                      enum=["user", "measured", "inferred"], default="user"),
            ParamSpec(name="confidence", type="number", default=1.0,
                      min=0.0, max=1.0),
            ParamSpec(name="visible", type="boolean", default=True),
            ParamSpec(name="occluded_by", type="string", default=""),
            ParamSpec(name="tolerance", type="number", default=0.05, min=0.0),
            ParamSpec(name="priority", type="enum",
                      enum=["mandatory", "preference", "informational"],
                      default="mandatory"),
            ParamSpec(name="symmetry_with", type="string"),
            ParamSpec(name="relative_to", type="object",
                      description="{component, offset[3]}."),
            ParamSpec(name="component", type="string", default=""),
            ParamSpec(name="measure", type="object",
                      description="Deterministic measurement rule: "
                                  "{rule:'extremum', axis:'x|y|z', "
                                  "which:'max|min', object:name}."),
            ParamSpec(name="notes", type="string", default=""),
        ]),
        tags=["landmark", "geometry", "constraint", "provenance"],
        handler=_op_landmark_set,
    ))

    reg.register(Operation(
        name="landmark.list",
        summary="List landmarks.",
        description="Returns stored landmark definitions with provenance, "
                    "confidence, tolerances and priorities, optionally "
                    "filtered by name or component.",
        params=ParamGroup([
            ParamSpec(name="name", type="string"),
            ParamSpec(name="component", type="string"),
        ]),
        tags=["landmark", "list"],
        handler=_op_landmark_list,
    ))

    reg.register(Operation(
        name="landmark.check",
        summary="Evaluate landmark constraints against live geometry.",
        description="Re-measures deterministic landmarks, verifies user "
                    "landmark positions against nearby geometry within "
                    "tolerance, evaluates distance/alignment/symmetry "
                    "constraints. Unmeasured never passes; inferred "
                    "landmarks carry provenance warnings.",
        params=ParamGroup([
            ParamSpec(name="object", type="string",
                      description="Mesh to measure/verify against."),
            ParamSpec(name="overrides", type="object",
                      description="{landmark: [x,y,z]} measured positions."),
            ParamSpec(name="constraints", type="array",
                      items=ParamSpec(name="c", type="object"),
                      description="Defaults to stored project constraints."),
        ]),
        tags=["landmark", "check", "constraint", "measure"],
        handler=_op_landmark_check,
    ))

    reg.register(Operation(
        name="silhouette.extract",
        summary="Extract a foreground mask from a reference image.",
        description="Uses real alpha when present; otherwise requires an "
                    "explicit background color (dark pixels are never "
                    "assumed background). Writes the mask PNG into the "
                    "project references/masks directory.",
        params=ParamGroup([
            ParamSpec(name="reference_id", type="string", required=True),
            ParamSpec(name="background_rgb", type="array",
                      items=ParamSpec(name="c", type="number", min=0, max=1),
                      min_items=3, max_items=3),
            ParamSpec(name="alpha_threshold", type="number", default=0.5,
                      min=0.0, max=1.0),
        ]),
        tags=["silhouette", "mask", "reference", "extract"],
        handler=_op_silhouette_extract,
    ))

    reg.register(Operation(
        name="silhouette.project",
        summary="Project a mesh silhouette through a calibrated view.",
        description="Pure-python rasterization of the mesh's real faces "
                    "through an orthographic calibration (role default axes "
                    "or a reference calibration). Writes the mask PNG.",
        params=ParamGroup([
            ParamSpec(name="object", type="string", required=True),
            ParamSpec(name="role", type="enum",
                      enum=["front", "back", "left", "right", "top",
                            "bottom"], default="front"),
            ParamSpec(name="reference_id", type="string",
                      description="Use this reference's calibration."),
            ParamSpec(name="calibration", type="object"),
            ParamSpec(name="resolution", type="integer", default=256,
                      min=32, max=1024),
            ParamSpec(name="margin", type="number", default=0.08,
                      min=0.0, max=0.4),
        ]),
        tags=["silhouette", "projection", "mesh", "orthographic"],
        handler=_op_silhouette_project,
    ))

    reg.register(Operation(
        name="silhouette.compare",
        summary="Compare reference and projected mesh silhouettes.",
        description="IoU, missing/excessive mass fractions, symmetric "
                    "boundary distance, worst regions, and a saved "
                    "difference image (gray=match, red=missing, "
                    "blue=excessive). Normalized mode removes translation/"
                    "scale error. Reports that silhouette agreement does "
                    "not prove 3D correctness.",
        params=ParamGroup([
            ParamSpec(name="reference_id", type="string", required=True),
            ParamSpec(name="object", type="string",
                      description="Single mesh to project (or use "
                                  "`objects` for a union)."),
            ParamSpec(name="objects", type="array",
                      items=ParamSpec(name="n", type="string"),
                      description="M5: union projection of several meshes "
                                  "against one reference (assembly "
                                  "comparison). Overrides `object`."),
            ParamSpec(name="role", type="enum",
                      enum=["front", "back", "left", "right", "top",
                            "bottom"], default="front"),
            ParamSpec(name="background_rgb", type="array",
                      items=ParamSpec(name="c", type="number", min=0, max=1),
                      min_items=3, max_items=3),
            ParamSpec(name="alpha_threshold", type="number", default=0.5,
                      min=0.0, max=1.0),
            ParamSpec(name="normalized", type="boolean", default=True),
            ParamSpec(name="margin", type="number", default=0.08,
                      min=0.0, max=0.4),
        ]),
        tags=["silhouette", "compare", "iou", "reference"],
        handler=_op_silhouette_compare,
    ))