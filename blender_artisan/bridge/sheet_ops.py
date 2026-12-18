"""M6 sheet-analysis operations (registry → existing seven tools).

Deterministic multi-view-sheet interpretation lives in
:mod:`blender_artisan.engine.sheet` (pure Python). These bridge ops add
only the bpy boundary: PNG decode (bottom-up → top-down), crop saving,
and durable observation storage. Structured observations are model-
agnostic: the external agent (or a vision model behind it) may submit
interpretations via ``sheet.report_observation``; every submission is
stored with provenance and is never treated as a verified observation of
the 3D model (M5 evidence contract).

Op families (all reachable through discover/describe/execute):

* ``sheet.analyze``            — full bounded CV pipeline + crops on disk
* ``sheet.crop``               — extract one view crop at full resolution
* ``sheet.observations``       — read stored observations (filtered)
* ``sheet.report_observation`` — submit a structured interpretation
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy

from ..core.errors import ExecutionError, PreconditionsError
from ..core.params import ParamGroup, ParamSpec
from ..core.registry import Operation, OperationRegistry
from ..engine import references as ref_engine
from ..engine import sheet as sheet_engine
from .services import BlenderContext

# observation kinds accepted from reporters (Stage A vocabulary)
_OBS_KINDS = ("view_role", "component_candidate", "contour",
              "wireframe_link", "landmark", "relationship", "note")
_OBS_SOURCES = ("vision_model", "external_agent", "user")

# response bounds (full results are stored on disk)
_MAX_CONTOUR_LOOPS = 4
_MAX_CONTOUR_POINTS = 48
_MAX_SEGMENTS = 120
_MAX_COLOR_REGIONS = 30
_MAX_LANDMARKS = 30


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _require(params: Dict[str, Any], key: str) -> Any:
    if key not in params or params[key] in (None, ""):
        raise PreconditionsError(f"missing required parameter '{key}'")
    return params[key]


def _load_topdown(path: str) -> Tuple[List[float], int, int]:
    """Decode a PNG into row-major top-down RGBA floats (0..1)."""
    if not os.path.isfile(path):
        raise PreconditionsError(f"image not found: {path}")
    img = bpy.data.images.load(path)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        px = list(img.pixels)  # bottom-up
    finally:
        bpy.data.images.remove(img)
    stride = w * 4
    out = [0.0] * (w * h * 4)
    for y in range(h):
        src = (h - 1 - y) * stride
        out[y * stride:(y + 1) * stride] = px[src:src + stride]
    return out, w, h


def _resolve_path(ctx: BlenderContext,
                  params: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """Return (image_path, reference_id or None)."""
    ref_id = params.get("reference_id")
    if ref_id:
        store = ref_engine.ReferenceStore.from_payload(ctx.project.references)
        spec = store.get(str(ref_id))
        if spec is None:
            raise PreconditionsError(f"unknown reference {ref_id!r}")
        path = spec.effective_path(ctx.project_dir)
        if not os.path.isfile(path):
            raise PreconditionsError(
                f"reference file missing for {ref_id!r}: {path}")
        return path, str(ref_id)
    path = _require(params, "image_path")
    if not isinstance(path, str):
        raise PreconditionsError("image_path must be a string")
    return path, None


def _save_crop(pixels: Sequence[float], w: int, h: int,
               bbox: Sequence[int], path: str) -> str:
    x, y, bw, bh = (int(v) for v in bbox)
    x, y = max(0, x), max(0, y)
    bw = max(1, min(bw, w - x))
    bh = max(1, min(bh, h - y))
    img = bpy.data.images.new("sheet_crop", bw, bh, alpha=True)
    try:
        # img.pixels is bottom-up (row 0 = bottom); source `pixels` is
        # top-down, so read source rows in reverse order.
        buf = [0.0] * (bw * bh * 4)
        for row in range(bh):
            sy = y + (bh - 1 - row)
            src = (sy * w + x) * 4
            buf[row * bw * 4:(row + 1) * bw * 4] = \
                pixels[src:src + bw * 4]
        img.pixels[:] = buf
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return path


def _atomic_json(path: str, data: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _observations_path(ctx: BlenderContext) -> str:
    return os.path.join(ctx.project_dir, "sheet_observations.json")


def _trim_analysis(analysis: Dict) -> Dict:
    out = dict(analysis)
    regions = []
    for reg in analysis.get("regions", []):
        r = dict(reg)
        r["contours"] = [loop[:_MAX_CONTOUR_POINTS]
                         for loop in reg.get("contours",
                                             [])[:_MAX_CONTOUR_LOOPS]]
        r["contour_loop_count"] = len(reg.get("contours", []))
        r["wireframe_segments"] = reg.get("wireframe_segments",
                                          [])[:_MAX_SEGMENTS]
        r["wireframe_segment_count"] = len(reg.get("wireframe_segments", []))
        r["color_regions"] = reg.get("color_regions",
                                     [])[:_MAX_COLOR_REGIONS]
        r["color_region_count"] = len(reg.get("color_regions", []))
        r["landmark_candidates"] = reg.get("landmark_candidates",
                                           [])[:_MAX_LANDMARKS]
        r["landmark_count"] = len(reg.get("landmark_candidates", []))
        regions.append(r)
    out["regions"] = regions
    return out


# ---------------------------------------------------------------------------
# op handlers
# ---------------------------------------------------------------------------

def _op_sheet_analyze(ctx: BlenderContext, p: Dict[str, Any]) -> Dict[str, Any]:
    path, ref_id = _resolve_path(ctx, p)
    min_area = int(p.get("min_area") or 400)
    max_dim = int(p.get("max_dim") or 640)
    if min_area < 16:
        raise PreconditionsError("min_area must be >= 16")
    if not (64 <= max_dim <= 2048):
        raise PreconditionsError("max_dim must be within [64, 2048]")
    pixels, w, h = _load_topdown(path)
    t0 = time.monotonic()
    analysis = sheet_engine.analyze_sheet(pixels, w, h,
                                          min_area=min_area,
                                          max_dim=max_dim)
    elapsed = time.monotonic() - t0
    crop_dir = os.path.join(ctx.project_dir, "sheet_crops")
    os.makedirs(crop_dir, exist_ok=True)
    crops: List[Dict] = []
    for i, reg in enumerate(analysis["regions"]):
        primary = reg["classification"]["primary"]
        name = f"region_{i:02d}_{primary}"
        crop_path = os.path.join(crop_dir, name + ".png")
        _save_crop(pixels, w, h, reg["bbox"], crop_path)
        crops.append({"region_index": i,
                      "label": reg["classification"]["label"],
                      "primary_role": primary,
                      "bbox": reg["bbox"], "path": crop_path})
    analysis_path = os.path.join(ctx.project_dir, "sheet_analysis.json")
    _atomic_json(analysis_path, analysis)
    with open(path, "rb") as fh:
        sheet_sha = hashlib.sha256(fh.read()).hexdigest()
    return {
        "image_path": path,
        "reference_id": ref_id,
        "sheet_sha256": sheet_sha,
        "size": [w, h],
        "analysis_size": analysis["analysis_size"],
        "scale": analysis["scale"],
        "background": analysis["background"],
        "region_count": len(analysis["regions"]),
        "regions": _trim_analysis(analysis)["regions"],
        "crops": crops,
        "analysis_path": analysis_path,
        "elapsed_seconds": round(elapsed, 2),
        "provenance": "deterministic_cv",
        "honesty_note": analysis["honesty_note"],
    }


def _op_sheet_crop(ctx: BlenderContext, p: Dict[str, Any]) -> Dict[str, Any]:
    path, ref_id = _resolve_path(ctx, p)
    bbox = _require(p, "bbox")
    if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4
            or not all(isinstance(v, (int, float)) for v in bbox)):
        raise PreconditionsError("bbox must be [x, y, width, height]")
    out_name = p.get("out_name") or "crop.png"
    if not isinstance(out_name, str) or "/" in out_name or ".." in out_name:
        raise PreconditionsError("invalid out_name")
    if not out_name.endswith(".png"):
        out_name += ".png"
    pixels, w, h = _load_topdown(path)
    crop_dir = os.path.join(ctx.project_dir, "sheet_crops")
    os.makedirs(crop_dir, exist_ok=True)
    out_path = os.path.join(crop_dir, out_name)
    _save_crop(pixels, w, h, [int(v) for v in bbox], out_path)
    return {"path": out_path, "bbox": [int(v) for v in bbox],
            "sheet_size": [w, h], "reference_id": ref_id}


def _op_sheet_observations(ctx: BlenderContext,
                           p: Dict[str, Any]) -> Dict[str, Any]:
    path = _observations_path(ctx)
    if not os.path.isfile(path):
        return {"observations": [], "count": 0}
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    obs = data.get("observations", [])
    region = p.get("region_label")
    kind = p.get("kind")
    if region is not None:
        obs = [o for o in obs if o.get("region_label") == int(region)]
    if kind:
        obs = [o for o in obs if o.get("kind") == kind]
    return {"observations": obs, "count": len(obs), "path": path}


def _op_sheet_report_observation(ctx: BlenderContext,
                                 p: Dict[str, Any]) -> Dict[str, Any]:
    region = _require(p, "region_label")
    kind = _require(p, "kind")
    content = _require(p, "content")
    if not isinstance(region, int) or region < 0:
        raise PreconditionsError("region_label must be a non-negative integer")
    if kind not in _OBS_KINDS:
        raise PreconditionsError(f"kind must be one of {list(_OBS_KINDS)}")
    if not isinstance(content, dict) or not content:
        raise PreconditionsError("content must be a non-empty object")
    source = p.get("source") or "external_agent"
    if source not in _OBS_SOURCES:
        raise PreconditionsError(f"source must be one of {list(_OBS_SOURCES)}")
    confidence = p.get("confidence")
    basis = p.get("confidence_basis")
    if confidence is not None:
        if not isinstance(confidence, (int, float)) \
                or not (0.0 <= float(confidence) <= 1.0):
            raise PreconditionsError("confidence must be within [0, 1]")
        if not basis or not str(basis).strip():
            raise PreconditionsError("confidence requires confidence_basis")
    evidence = p.get("evidence")
    if evidence is not None and not isinstance(evidence, dict):
        raise PreconditionsError("evidence must be an object")
    path = _observations_path(ctx)
    data: Dict[str, Any] = {"observations": []}
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    entry = {
        "region_label": region,
        "kind": kind,
        "content": content,
        "evidence": evidence,
        "source": source,
        "provenance": ("vision_model_proposal" if source == "vision_model"
                       else "agent_reported"),
        # M5 evidence contract: reporter proposals are assumptions until a
        # deterministic measurement or the user confirms them.
        "evidence_class": "assumed",
        "confidence": float(confidence) if confidence is not None else None,
        "confidence_basis": str(basis) if basis else None,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": ("hypothesis recorded for reconciliation; not a verified "
                 "observation of 3D geometry"),
    }
    data["observations"].append(entry)
    _atomic_json(path, data)
    return {"recorded": True, "observation": entry,
            "total": len(data["observations"]), "path": path}


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

def register_sheet_ops(reg: OperationRegistry) -> None:
    reg.register(Operation(
        name="sheet.analyze",
        summary="Detect view regions, contours, wireframe line candidates, "
                "color regions and landmark candidates in a multi-view "
                "character sheet.",
        description="Deterministic computer-vision hypotheses only: view "
                    "roles are ranked candidates with explicit uncertainty, "
                    "wireframe segments are topology hypotheses (never "
                    "authoritative), and nothing here is a verified "
                    "observation of 3D geometry. View crops and the full "
                    "analysis JSON are stored in the project directory.",
        params=ParamGroup([
            ParamSpec(name="image_path", type="string",
                      description="Absolute path to the sheet PNG (or use "
                                  "reference_id)."),
            ParamSpec(name="reference_id", type="string",
                      description="Stored reference id (alternative to "
                                  "image_path)."),
            ParamSpec(name="min_area", type="integer", default=400, min=16,
                      description="Minimum region area in analysis pixels."),
            ParamSpec(name="max_dim", type="integer", default=640,
                      min=64, max=2048,
                      description="Analysis runs on a downscaled buffer "
                                  "with this max dimension (bounded "
                                  "runtime)."),
        ]),
        tags=["sheet", "reference", "vision", "analysis", "m6"],
        handler=_op_sheet_analyze,
    ))

    reg.register(Operation(
        name="sheet.crop",
        summary="Extract one rectangular crop of a sheet at full "
                "resolution.",
        description="Stores the crop PNG in <project>/sheet_crops/ and "
                    "returns its path. Coordinates use a top-left origin.",
        params=ParamGroup([
            ParamSpec(name="image_path", type="string",
                      description="Absolute path to the sheet PNG (or use "
                                  "reference_id)."),
            ParamSpec(name="reference_id", type="string",
                      description="Stored reference id (alternative)."),
            ParamSpec(name="bbox", type="array",
                      items=ParamSpec(name="coord", type="integer"),
                      min_items=4, max_items=4, required=True,
                      description="[x, y, width, height] in pixels."),
            ParamSpec(name="out_name", type="string", default="crop.png",
                      description="Output file name (PNG)."),
        ]),
        tags=["sheet", "reference", "crop", "m6"],
        handler=_op_sheet_crop,
    ))

    reg.register(Operation(
        name="sheet.observations",
        summary="Read stored sheet observations with provenance.",
        description="Lists observations submitted via "
                    "sheet.report_observation (view roles, component "
                    "candidates, wireframe links, landmarks), optionally "
                    "filtered by region label or kind.",
        params=ParamGroup([
            ParamSpec(name="region_label", type="integer",
                      description="Filter by region label."),
            ParamSpec(name="kind", type="string",
                      description="Filter by observation kind."),
        ]),
        tags=["sheet", "observation", "provenance", "m6"],
        handler=_op_sheet_observations,
    ))

    reg.register(Operation(
        name="sheet.report_observation",
        summary="Submit one structured interpretation of a sheet region.",
        description="Stores a hypothesis (view role, component candidate, "
                    "contour, wireframe link, landmark, relationship, "
                    "note) with provenance and timestamp. Reported "
                    "interpretations are evidence-class 'assumed' until a "
                    "deterministic measurement or the user confirms them; "
                    "they are never treated as verified observations of "
                    "the 3D model.",
        params=ParamGroup([
            ParamSpec(name="region_label", type="integer", required=True,
                      description="Region label from sheet.analyze."),
            ParamSpec(name="kind", type="string", required=True,
                      enum=list(_OBS_KINDS),
                      description="Observation kind."),
            ParamSpec(name="content", type="object", required=True,
                      description="Kind-specific payload, e.g. "
                                  "{\"role\": \"front\"} or "
                                  "{\"component\": \"cape\"}."),
            ParamSpec(name="evidence", type="object",
                      description="Optional pixel evidence, e.g. "
                                  "{\"bbox\": [x, y, w, h]}."),
            ParamSpec(name="source", type="string",
                      enum=list(_OBS_SOURCES), default="external_agent",
                      description="Who is reporting."),
            ParamSpec(name="confidence", type="number",
                      description="Optional confidence in [0, 1]; requires "
                                  "confidence_basis."),
            ParamSpec(name="confidence_basis", type="string",
                      description="Required when confidence is given."),
        ]),
        tags=["sheet", "observation", "provenance", "m6"],
        handler=_op_sheet_report_observation,
    ))