"""M7 contour-driven construction operations (registry → seven tools).

``mesh.loft_contour`` derives per-ring cross-sections from *measured*
silhouette extents of a component's own mask — front view supplies width
and center, side view supplies depth — and lofts them through the exact
same bmesh construction path as ``mesh.loft`` (there is no second
geometry engine). M6 built every component from generic capped lofts
with fixed profiles and depth = 0.7 * width; this op replaces the generic
profiles with contour evidence where evidence exists and flags the
assumption where it does not.

Honesty contract (M5 evidence rules):
  * side-view depth is an UPPER BOUND when the component is not the
    widest thing in its side-view rows; ``depth_source`` and
    ``depth_bound_note`` report this, never hide it
  * without side evidence, depth falls back to ``depth_ratio * width``
    and the result is flagged ``depth_source: "assumed_ratio"``
  * calibration (world units per pixel, centers) is declared by the
    caller and estimated; contour-derived rings are hypotheses from
    reference pixels, and silhouette agreement does not prove 3D
    correctness
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import bpy

from ..core.errors import PreconditionsError
from ..core.params import ParamGroup, ParamSpec
from ..core.registry import Operation, OperationRegistry
from ..engine import contour as contour_engine
from ..engine import sheet as sheet_engine
from .services import BlenderContext
from .sheet_ops import _load_topdown, _resolve_path


def _require_bbox(params: Dict[str, Any], key: str) -> List[int]:
    val = params.get(key)
    if not val or len(val) != 4:
        raise PreconditionsError(f"{key} must be [x, y, width, height]")
    if not all(isinstance(v, (int, float)) for v in val):
        raise PreconditionsError(f"{key} must contain numbers")
    return [int(v) for v in val]


def _resolve_region(p: Dict[str, Any], which: str,
                    analysis_holder: List[Optional[Dict]],
                    pixels, w, h) -> Tuple[List[int], str]:
    """Resolve a view region to [x, y, bw, bh] + source tag. Accepts an
    explicit bbox (``<which>_region``) or a region label from
    sheet.analyze (``<which>_region_label``)."""
    bbox = p.get(f"{which}_region")
    label = p.get(f"{which}_region_label")
    if bbox:
        return _require_bbox(p, f"{which}_region"), "bbox"
    if label is not None and label != "":
        if analysis_holder[0] is None:
            analysis_holder[0] = sheet_engine.analyze_sheet(
                pixels, w, h, min_area=400, max_dim=640)
        for reg in analysis_holder[0]["regions"]:
            if int(reg["classification"]["label"]) == int(label):
                return [int(v) for v in reg["bbox"]], "label"
        raise PreconditionsError(
            f"no region with label {label!r} in the sheet analysis; "
            "run sheet.analyze and use a reported label")
    raise PreconditionsError(
        f"{which}_region (bbox) or {which}_region_label is required")


def _intersect_mask_with_bbox(mask: bytearray, w: int, h: int,
                              bbox: List[int]) -> None:
    """Zero every mask pixel outside ``bbox`` (in place)."""
    x, y, bw, bh = bbox
    for row in range(h):
        if row < y or row >= y + bh:
            mask[row * w:(row + 1) * w] = bytes(w)
            continue
        base = row * w
        if x > 0:
            mask[base:base + x] = bytes(x)
        end = min(x + bw, w)
        if end < w:
            mask[base + end:base + w] = bytes(w - end)


def _save_mask_png(path: str, w: int, h: int, mask: bytearray) -> str:
    """Write a boolean mask as a white-on-black PNG (bottom-up pixels)."""
    img = bpy.data.images.new("contour_mask", w, h, alpha=False)
    try:
        buf = [0.0] * (w * h * 4)
        for row in range(h):
            sy = h - 1 - row  # img.pixels is bottom-up
            for col in range(w):
                if mask[sy * w + col]:
                    i = (row * w + col) * 4
                    buf[i] = buf[i + 1] = buf[i + 2] = 1.0
                    buf[i + 3] = 1.0
        img.pixels[:] = buf
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return path


def _op_loft_contour(ctx: BlenderContext, p: Dict[str, Any]) -> Dict[str, Any]:
    path, ref_id = _resolve_path(ctx, p)
    pixels, w, h = _load_topdown(path)

    analysis_holder: List[Optional[Dict]] = [None]
    front_bbox, front_src = _resolve_region(p, "front", analysis_holder,
                                            pixels, w, h)
    side_bbox: Optional[List[int]] = None
    if p.get("side_region") or (p.get("side_region_label") is not None
                                and p.get("side_region_label") != ""):
        side_bbox, _src = _resolve_region(p, "side", analysis_holder,
                                          pixels, w, h)
    comp_bbox = _require_bbox(p, "component_bbox")
    if comp_bbox[0] < 0 or comp_bbox[1] < 0 \
            or comp_bbox[2] <= 0 or comp_bbox[3] <= 0:
        raise PreconditionsError("component_bbox must be a positive box")

    wpp = float(p.get("world_units_per_pixel") or 0)
    if wpp <= 0:
        raise PreconditionsError("world_units_per_pixel must be > 0")
    ring_count = int(p.get("ring_count") or 8)
    ring_points = int(p.get("ring_points") or 12)
    if not (2 <= ring_count <= 64):
        raise PreconditionsError("ring_count must be within [2, 64]")
    if not (3 <= ring_points <= 64):
        raise PreconditionsError("ring_points must be within [3, 64]")
    spacing = p.get("spacing") or "feature"
    if spacing not in ("uniform", "feature"):
        raise PreconditionsError("spacing must be 'uniform' or 'feature'")
    shape = p.get("shape") or "auto"
    if shape not in ("auto", "ellipse", "box"):
        raise PreconditionsError("shape must be 'auto', 'ellipse' or 'box'")
    open_sheet = bool(p.get("open_sheet", False))
    cap_start = bool(p.get("cap_start", False))
    cap_end = bool(p.get("cap_end", False))
    if open_sheet and (cap_start or cap_end):
        raise PreconditionsError(
            "open_sheet components are open surfaces and cannot be capped")
    depth_ratio = float(p.get("depth_ratio", 0.7))
    depth_shrink = float(p.get("depth_shrink", 1.0))
    if not (0.05 <= depth_ratio <= 5.0):
        raise PreconditionsError("depth_ratio must be within [0.05, 5.0]")
    if not (0.1 <= depth_shrink <= 1.0):
        raise PreconditionsError("depth_shrink must be within [0.1, 1.0]")

    bg_info = sheet_engine.detect_background(pixels, w, h)
    bg = bg_info["rgb"]
    tol = bg_info["tolerance"]

    comp = contour_engine.component_mask(pixels, w, h, comp_bbox, bg, tol)
    _intersect_mask_with_bbox(comp, w, h, front_bbox)
    prof = contour_engine.width_profile(comp, w, comp_bbox)
    if not prof["rows"]:
        raise PreconditionsError(
            "component_bbox contains no foreground pixels within the front "
            "region; pick a box that actually covers the component")

    fill = contour_engine.fill_ratio(comp, w, comp_bbox)
    if shape == "auto":
        exponent = contour_engine.superellipse_exponent(fill)
    elif shape == "ellipse":
        exponent = 2.0
    else:
        exponent = 8.0

    side_rows: List = []
    depth_note = None
    if side_bbox is not None:
        side_mask = contour_engine.component_mask(pixels, w, h, side_bbox,
                                                  bg, tol)
        fy, fh = front_bbox[1], front_bbox[3]
        t0r = (comp_bbox[1] - fy) / max(fh - 1, 1)
        t1r = (comp_bbox[1] + comp_bbox[3] - 1 - fy) / max(fh - 1, 1)
        side_prof = contour_engine.depth_profile(side_mask, w, side_bbox,
                                                 t0r, t1r)
        span = t1r - t0r
        if span > 1e-6 and side_prof["rows"]:
            # remap side-region-normalized t onto the component's own
            # normalized span so ring rows correspond across views
            side_rows = [((t - t0r) / span, hw, c)
                         for (t, hw, c) in side_prof["rows"]]
            depth_note = ("side-view depth is an upper bound when the "
                          "component is not the widest thing in its "
                          "side-view rows; apply depth_shrink if needed")

    calib = {
        "wpp": wpp,
        "center_u_px": comp_bbox[0] + comp_bbox[2] / 2.0,
        "z_top": float(p.get("world_z_top", 0.0)),
        "component_height_px": float(comp_bbox[3]),
        "side_center_v_px": (side_bbox[0] + side_bbox[2] / 2.0
                             if side_bbox is not None else 0.0),
    }
    try:
        built = contour_engine.rings_from_profiles(
            prof["rows"], side_rows or None,
            ring_count=ring_count, ring_point_count=ring_points,
            spacing=spacing, exponent=exponent, open_ring=open_sheet,
            calib=calib, depth_ratio=depth_ratio,
            depth_shrink=depth_shrink)
    except contour_engine.ContourError as exc:
        raise PreconditionsError(f"contour construction failed: {exc}") from exc

    # diagnostics stored in the project directory (real geometry inputs)
    diag_dir = os.path.join(ctx.project_dir, "contour", p["name"])
    os.makedirs(diag_dir, exist_ok=True)
    mask_path = _save_mask_png(os.path.join(diag_dir, "component_mask.png"),
                               w, h, comp)
    rings_path = os.path.join(diag_dir, "rings.json")
    with open(rings_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump({"rings": built["rings"],
                   "ring_rows": built["ring_rows"],
                   "exponent": built["exponent"]}, fh, indent=1)
    os.replace(rings_path + ".tmp", rings_path)

    result = _build_loft_from_contour(ctx, built["rings"], p["name"],
                                      cap_start, cap_end,
                                      bool(p.get("smooth", True)),
                                      closed=not open_sheet)
    result.update({
        "image_path": path,
        "reference_id": ref_id,
        "front_region": front_bbox,
        "front_region_source": front_src,
        "side_region": side_bbox,
        "component_bbox": comp_bbox,
        "fill_ratio": round(fill, 4),
        "exponent": round(exponent, 3),
        "ring_rows": built["ring_rows"],
        "depth_source": built["depth_source"],
        "spacing": spacing,
        "open_sheet": open_sheet,
        "calibration": calib,
        "depth_bound_note": depth_note,
        "diagnostics": {"mask": mask_path, "rings": rings_path},
        "honesty_note": ("contour-derived rings are hypotheses from "
                         "reference pixels; calibration is declared and "
                         "estimated; silhouette agreement with the "
                         "reference does not prove 3D correctness"),
    })
    return result


def _build_loft_from_contour(ctx: BlenderContext, rings, name, cap_start,
                             cap_end, smooth, closed):
    """Bridge to the shared loft construction path (mesh.loft's engine)."""
    from . import construction
    try:
        validated = construction.loft_engine.validate_profiles(
            rings, closed=closed)
    except construction.loft_engine.LoftError as exc:
        raise PreconditionsError(f"invalid contour rings: {exc}") from exc
    return construction._build_loft(ctx, validated, name, cap_start, cap_end,
                                    smooth, closed=closed)


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

def register_contour_ops(reg: OperationRegistry) -> None:
    reg.register(Operation(
        name="mesh.loft_contour",
        summary="Build a component from contour-measured cross-sections of "
                "a reference view (front width + side depth).",
        description="Derives per-ring cross-sections from the component's "
                    "own silhouette mask: the front view supplies per-row "
                    "half-width and center, an optional side view supplies "
                    "per-row depth (an upper bound when the component is "
                    "not the widest in its rows), and the measured mask "
                    "fill ratio sets the superellipse exponent instead of "
                    "forcing circular profiles. Ring spacing can anchor on "
                    "contour features (brim/waist/hem extrema). Open "
                    "polylines (open_sheet=true) build garment sheets such "
                    "as a cape: bridged without wrap-around, uncapped, "
                    "valid as a manifold-with-boundary surface. Lofts "
                    "through the same construction path as mesh.loft; "
                    "component diagnostics (mask PNG, rings JSON) are "
                    "stored in the project directory.",
        params=ParamGroup([
            ParamSpec(name="image_path", type="string",
                      description="Absolute path to the sheet PNG (or use "
                                  "reference_id)."),
            ParamSpec(name="reference_id", type="string",
                      description="Stored reference id (alternative to "
                                  "image_path)."),
            ParamSpec(name="front_region", type="array",
                      items=ParamSpec(name="c", type="integer"),
                      min_items=4, max_items=4,
                      description="[x, y, w, h] of the front view region "
                                  "(or use front_region_label)."),
            ParamSpec(name="front_region_label", type="integer",
                      description="Region label from sheet.analyze "
                                  "(alternative to front_region)."),
            ParamSpec(name="side_region", type="array",
                      items=ParamSpec(name="c", type="integer"),
                      min_items=4, max_items=4,
                      description="[x, y, w, h] of the side view region "
                                  "(or use side_region_label). Omit to "
                                  "fall back to depth_ratio."),
            ParamSpec(name="side_region_label", type="integer",
                      description="Region label for the side view "
                                  "(alternative to side_region)."),
            ParamSpec(name="component_bbox", type="array",
                      items=ParamSpec(name="c", type="integer"),
                      min_items=4, max_items=4, required=True,
                      description="[x, y, w, h] of the component within "
                                  "the front region, full-image pixels."),
            ParamSpec(name="name", type="string", required=True,
                      description="Object name."),
            ParamSpec(name="world_units_per_pixel", type="number",
                      min=1e-6, max=1000.0, required=True,
                      description="Declared scale: world units per pixel "
                                  "(estimated calibration; report the "
                                  "uncertainty)."),
            ParamSpec(name="world_z_top", type="number", default=0.0,
                      description="World Z assigned to the component's "
                                  "top row (Z grows upward)."),
            ParamSpec(name="ring_count", type="integer", default=8, min=2,
                      max=64, description="Number of cross-section rings."),
            ParamSpec(name="ring_points", type="integer", default=12,
                      min=3, max=64,
                      description="Points per ring (same for every ring)."),
            ParamSpec(name="spacing", type="enum",
                      enum=["uniform", "feature"], default="feature",
                      description="'feature' anchors rings on contour "
                                  "extrema (non-uniform spacing)."),
            ParamSpec(name="shape", type="enum",
                      enum=["auto", "ellipse", "box"], default="auto",
                      description="'auto' measures the superellipse "
                                  "exponent from the mask fill ratio."),
            ParamSpec(name="open_sheet", type="boolean", default=False,
                      description="Build an open garment sheet (open "
                                  "polylines, no caps, manifold with "
                                  "boundary)."),
            ParamSpec(name="cap_start", type="boolean", default=False,
                      description="Cap the bottom ring (closed rings "
                                  "only)."),
            ParamSpec(name="cap_end", type="boolean", default=False,
                      description="Cap the top ring (closed rings only)."),
            ParamSpec(name="smooth", type="boolean", default=True,
                      description="Smooth shading."),
            ParamSpec(name="depth_ratio", type="number", default=0.7,
                      min=0.05, max=5.0,
                      description="Fallback depth = ratio * width when no "
                                  "side region is given (flagged as an "
                                  "assumption)."),
            ParamSpec(name="depth_shrink", type="number", default=1.0,
                      min=0.1, max=1.0,
                      description="Scale factor on measured side depth "
                                  "(side extent is an upper bound)."),
        ]),
        tags=["mesh", "loft", "contour", "cross-section", "reference",
              "sheet", "m7"],
        handler=_op_loft_contour,
    ))
