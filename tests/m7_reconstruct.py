"""M7 contour-driven reconstruction driver (headless).

Converts the M6 blockout into component-specific, contour-driven
geometry and measures whether that actually improves fidelity:

  * component hierarchy inferred per reference (M6 position/colour
    heuristics — never a hardcoded character template), each component
    carrying its own mask, category, and uncertainty;
  * M6 generic capped lofts AND M7 contour-driven rings are built for
    every component under the IDENTICAL calibration/crops/settings, so
    the comparison is attributable to geometry, not framing;
  * M7 rings come from measured silhouette extents: front view supplies
    per-row half-width/center, side view supplies depth (upper bound,
    flagged), mask fill ratio sets the superellipse exponent, contour
    extrema anchor ring spacing; garment components (skirt/cape) are
    built as OPEN sheets (manifold with boundary) where a closed loft
    would be the wrong topology;
  * per-component multi-metric evaluation: whole-view silhouette IoU,
    component-mask IoU per view, projected-edge alignment under BOTH
    the M6 endpoint metric and the M7 segment metric (validated by
    tests/m7_metric_fixtures.py), topology validity;
  * bounded per-component coordinate descent with a DOCUMENTED
    multi-objective acceptance rule (weakest required view improves,
    no required view regresses > 0.005, topology class unchanged);
  * pre-registered acceptance thresholds (see PRE_REGISTERED) recorded
    before the final acceptance run; never lowered post-hoc.

No ground truth exists for this benchmark: every number measures
agreement with the reference image, never 3D correctness.

Run headlessly via ./tests/run_m7_reconstruct.sh
"""

import json
import math
import os
import struct
import sys
import time
import zlib

REPO_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), ".."))
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, TESTS_DIR)

import bpy  # noqa: E402

from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402
from blender_artisan.engine import contour as ce  # noqa: E402
from blender_artisan.engine import silhouette as sil_engine  # noqa: E402
import m6_reconstruct as m6  # noqa: E402  (shared inference + generic lofts)
import m7_eval as ev  # noqa: E402  (independent evaluator)

CHAR_HEIGHT_WORLD = 1.6          # declared assumption (same as M6)
MAX_ITERATIONS = 6
MAX_CORRECTIONS = 12
NO_IMPROVEMENT_STOP = 2
# Full-character ceiling: the benchmark character segments into 24 vertical
# color bands; the previous cap of 10 silently truncated the entire lower
# body (legs/skirt/boots, ~51% of character pixels). Raised so every
# area>200 band is segmented; still a cap against pathological over-split.
MAX_COMPONENTS = 32
# Evidence-based garment topology (replaces the label-only heuristic that
# forced open half-loop sheets on every skirt_or_legs component and
# regressed their side view -- confirmed by controlled test: same contour
# rings, open->closed flipped the garment from -0.054 to +0.208 best-view
# gain). A garment is built as a flat OPEN sheet only when side-view
# evidence shows it is thin: mean side half-depth / mean front half-width
# < FLAT_DEPTH_RATIO. Wrap-around garments (skirts/pants: the common case,
# measured 0.40-0.50 on this sheet) and any component lacking side evidence
# default to CLOSED, because open half-loops regress wrap-around geometry.
# 0.25 sits between a flat drape (<0.2) and the thinnest measured
# wrap-around component (0.355); it is a construction heuristic, not a
# physical constant, and only steers the driver's open_sheet choice.
FLAT_DEPTH_RATIO = 0.25

# ---------------------------------------------------------------------------
# PRE-REGISTERED acceptance thresholds (M7 vs M6, identical settings).
# Recorded BEFORE the final acceptance run; never lowered post-hoc.
# M6 baseline (reproduced this milestone): front 0.6573, side 0.5248,
# edge match 4/506 under the M6 endpoint metric.
# ---------------------------------------------------------------------------
PRE_REGISTERED = {
    "front_iou_min": 0.70,
    "side_iou_min": 0.58,
    "component_best_view_gain_min": 0.03,
    "edge_match_gain_pp_min": 5.0,
    "topology_rule": ("rigid_accessory and organic components must be "
                      "closed manifolds; garment components may be open "
                      "manifold-with-boundary (boundary_edges > 0, "
                      "non_manifold_edges == 0) or closed — the class is "
                      "declared per component and never changed silently"),
    "wall_time_max_s": 900,
}

CATEGORY_OF = {
    "hat": "rigid_accessory",
    "boots": "rigid_accessory",
    "head": "organic",
    "hair": "organic",
    "hair_top": "organic",
    "torso": "body_core",
    "legs": "body_core",
    "skirt_or_legs": "garment",
}
GARMENT_LABELS = {"skirt_or_legs"}

RESULTS: dict = {"stages": [], "pre_registered": PRE_REGISTERED}
FRAME: dict = {}

# correction grid (ring-parameter space; local to one component)
WS_STEPS = (0.94, 0.97, 1.03, 1.06)
HS_STEPS = (0.94, 0.97, 1.03, 1.06)
D_STEPS_PX = (-6, -3, 3, 6)


def log(msg):
    print(f"[m7] {msg}", flush=True)


def ex(ctx, name, params):
    r = ctx.registry.execute(ctx, name, params)
    if not r.ok:
        raise RuntimeError(f"{name} failed: {r.error}")
    return r.data


# ---------------------------------------------------------------------------
# tiny PNG writer (diagnostic overlays only)
# ---------------------------------------------------------------------------

def write_png(path, w, h, rgba):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(rgba[y * w * 4:(y + 1) * w * 4])
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + bytes(data))
                            & 0xFFFFFFFF))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)
    return path


# ---------------------------------------------------------------------------
# geometry: contour rings for one component
# ---------------------------------------------------------------------------

def component_rings(comp, front_region, side_region, pixels, pw, ph,
                    bg, tol, ws=1.0, hs=1.0, dx=0.0, dz=0.0,
                    open_ring=False, ring_count=8, ring_points=12):
    """Measured contour rings for one component, in world coordinates.

    ws/hs scale the ring stack about its horizontal centre / vertical
    centre; dx/dz shift it (world units). Returns (rings, meta).
    """
    x, y, bw, bh = comp["bbox_px"]
    comp_bbox = [x, y, bw, bh]
    mask = ce.component_mask(pixels, pw, ph, comp_bbox, bg, tol)
    # intersect with the front region
    fx, fy, fw, fh = front_region["bbox"]
    for row in range(ph):
        if row < fy or row >= fy + fh:
            mask[row * pw:(row + 1) * pw] = bytes(pw)
            continue
        base = row * pw
        if fx > 0:
            mask[base:base + fx] = bytes(fx)
        end = min(fx + fw, pw)
        if end < pw:
            mask[base + end:base + pw] = bytes(pw - end)
    prof = ce.width_profile(mask, pw, comp_bbox)
    if not prof["rows"]:
        return None, {"error": "component mask empty"}
    fill = ce.fill_ratio(mask, pw, comp_bbox)
    exponent = ce.superellipse_exponent(fill)

    side_rows = []
    if side_region is not None:
        sx, sy, sw, sh = side_region["bbox"]
        side_mask = ce.component_mask(pixels, pw, ph,
                                      [sx, sy, sw, sh], bg, tol)
        t0r = (y - fy) / max(fh - 1, 1)
        t1r = (y + bh - 1 - fy) / max(fh - 1, 1)
        sp = ce.depth_profile(side_mask, pw, [sx, sy, sw, sh], t0r, t1r)
        span = t1r - t0r
        if span > 1e-6 and sp["rows"]:
            side_rows = [((t - t0r) / span, hw, c)
                         for (t, hw, c) in sp["rows"]]

    wpp = FRAME["wpp"]
    calib = {
        "wpp": wpp,
        "center_u_px": x + bw / 2.0,
        "z_top": FRAME["cz0"] - (y - FRAME["cy_f"]) * wpp,
        "component_height_px": float(bh),
        "side_center_v_px": (side_region["bbox"][0]
                             + side_region["bbox"][2] / 2.0
                             if side_region is not None else 0.0),
    }
    built = ce.rings_from_profiles(
        prof["rows"], side_rows or None, ring_count=ring_count,
        ring_point_count=ring_points, spacing="feature",
        exponent=exponent, open_ring=open_ring, calib=calib)
    rings = built["rings"]
    # apply corrections (local to this component)
    cx_w = (x + bw / 2.0 - FRAME["cx_f"]) * wpp
    zs = [p[2] for r in rings for p in r]
    zc = (min(zs) + max(zs)) / 2.0
    for r in rings:
        for p in r:
            p[0] = cx_w + (p[0] - cx_w) * ws + dx
            p[2] = zc + (p[2] - zc) * hs + dz
    meta = {"exponent": round(exponent, 3), "fill_ratio": round(fill, 4),
            "depth_source": built["depth_source"],
            "ring_rows": built["ring_rows"],
            "mask": mask, "profile": prof}
    return rings, meta


def loft_rings(ctx, rings, name, closed=True):
    return ex(ctx, "mesh.loft", {
        "profiles": rings, "name": name, "closed": closed,
        "cap_start": closed, "cap_end": closed, "smooth": True})


def garment_depth_width_ratio(comp, front_region, side_region,
                              pixels, pw, ph, bg, tol):
    """Mean side half-depth / mean front half-width for one component.

    Used only to steer the driver's open_sheet choice: a low ratio means a
    flat drape (open sheet); a substantial ratio -- or absent side evidence
    -- means a wrap-around volume (closed loft). Mirrors component_rings'
    masking so the decision uses the same measurements the rings are built
    from. Returns None when front or side evidence is absent.
    """
    x, y, bw, bh = comp["bbox_px"]
    mask = ce.component_mask(pixels, pw, ph, [x, y, bw, bh], bg, tol)
    fx, fy, fw, fh = front_region["bbox"]
    for row in range(ph):
        if row < fy or row >= fy + fh:
            mask[row * pw:(row + 1) * pw] = bytes(pw)
            continue
        base = row * pw
        if fx > 0:
            mask[base:base + fx] = bytes(fx)
        end = min(fx + fw, pw)
        if end < pw:
            mask[base + end:base + pw] = bytes(pw - end)
    prof = ce.width_profile(mask, pw, [x, y, bw, bh])
    frows = prof["rows"]
    if not frows:
        return None
    fhw = sum(r[1] for r in frows) / len(frows)
    if side_region is None:
        return None
    sx, sy, sw, sh = side_region["bbox"]
    smask = ce.component_mask(pixels, pw, ph, [sx, sy, sw, sh], bg, tol)
    t0r = (y - fy) / max(fh - 1, 1)
    t1r = (y + bh - 1 - fy) / max(fh - 1, 1)
    sp = ce.depth_profile(smask, pw, [sx, sy, sw, sh], t0r, t1r)
    srows = sp["rows"]
    if not srows:
        return None
    shd = sum(r[1] for r in srows) / len(srows)
    if fhw <= 1e-6:
        return None
    return shd / fhw


# ---------------------------------------------------------------------------
# evaluation helpers
# ---------------------------------------------------------------------------

def obj_world_geometry(obj):
    """Flat world-space positions (same contract as the bridge's
    _obj_world_geometry) + polygon vertex indices."""
    mw = obj.matrix_world
    positions = [0.0] * (len(obj.data.vertices) * 3)
    for i, v in enumerate(obj.data.vertices):
        co = mw @ v.co
        positions[3 * i:3 * i + 3] = (co.x, co.y, co.z)
    faces = [list(p.vertices) for p in obj.data.polygons]
    return positions, faces


def project_component_mask(ctx, name, frame, calib, margin=0.08):
    """Project one component's silhouette into the reference's TRUE
    (width, height) pixel frame (same fixed math as silhouette.compare;
    no square-buffer truncation, no resampling).

    project_mesh_silhouette rows are bottom-up (Blender pixel order);
    component reference masks built from image pixels are top-down, so
    the projection is flipped to the image frame before IoU.
    """
    w, h = int(frame[0]), int(frame[1])
    obj = bpy.data.objects.get(name)
    positions, faces = obj_world_geometry(obj)
    m = sil_engine.project_mesh_silhouette(
        positions, faces, projection="orthographic",
        resolution=(w, h), calib=calib, margin=margin)
    flipped = bytearray(w * h)
    for y in range(h):
        src = (h - 1 - y) * w
        flipped[y * w:(y + 1) * w] = m[src:src + w]
    return flipped


def comp_mask_in_frame(mask_full, pw, bbox, frame_bbox):
    """Extract a component mask (full-sheet px) into a crop frame."""
    fx, fy, fw, fh = frame_bbox
    cx, cy, cw, ch = bbox
    out = bytearray(fw * fh)
    x0, y0 = max(cx, fx), max(cy, fy)
    x1, y1 = min(cx + cw, fx + fw), min(cy + ch, fy + fh)
    for y in range(y0, y1):
        for x in range(x0, x1):
            out[(y - fy) * fw + (x - fx)] = mask_full[y * pw + x]
    return out


def whole_view_iou(ctx, names, roles, bg):
    out = {}
    for role, ref_id in roles:
        res = ex(ctx, "silhouette.compare",
                 {"reference_id": ref_id, "objects": names,
                  "role": role, "normalized": False, "margin": 0.08,
                  "background_rgb": list(bg)})
        out[role] = res.get("iou", res)
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        print("usage: m7_reconstruct.py -- <analysis.json> <out_dir> "
              "[sheet.png]")
        sys.exit(2)
    analysis_path, out_dir = argv[0], argv[1]
    sheet = argv[2] if len(argv) > 2 else None
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.monotonic()

    with open(analysis_path, "r", encoding="utf-8") as fh:
        analysis = json.load(fh)
    if sheet is None:
        sheet = analysis.get("image_path")
    bg = (tuple(analysis["background"]["rgb"]),
          float(analysis["background"]["tolerance"]))
    m6.FRONT_BG = bg
    # infer_components caps internally at m6.MAX_COMPONENTS; propagate the
    # full-character ceiling so the shared inference does not truncate the
    # lower body (the M6 build uses the identical component set, so the
    # M6-vs-M7 comparison stays fair).
    m6.MAX_COMPONENTS = MAX_COMPONENTS
    from blender_artisan.bridge.sheet_ops import _load_topdown
    pixels, pw, ph = _load_topdown(sheet)

    project = ProjectState.load(out_dir)
    ctx = BlenderContext(
        scene=SceneService(),
        render=RenderService(out_dir),
        checkpoints=CheckpointService(project, out_dir),
        project=project,
        registry=register_ops.get_registry(),
        project_dir=out_dir,
        config={})
    register_ops.register_all()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    body = [r for r in analysis["regions"]
            if r["classification"]["primary"] != "expression_portrait"]
    front = max(body, key=lambda r: r["area"])
    side = next((r for r in body
                 if r["classification"]["primary"] == "side"), None)
    bx, by, bw, bh = front["bbox"]
    FRAME["wpp"] = CHAR_HEIGHT_WORLD / bh
    FRAME["cx_f"] = bx + bw / 2.0
    FRAME["cy_f"] = by + bh / 2.0
    FRAME["cz0"] = CHAR_HEIGHT_WORLD / 2.0
    wpp = FRAME["wpp"]
    log(f"front bbox={front['bbox']} wpp={wpp:.5f} side={'yes' if side else 'no'}")

    # references + calibration IDENTICAL to M6 (fair comparison)
    ox = (bx - FRAME["cx_f"]) * wpp
    oz = FRAME["cz0"] - (by - FRAME["cy_f"]) * wpp
    crop = ex(ctx, "sheet.crop", {"image_path": sheet,
                                  "bbox": front["bbox"],
                                  "out_name": "m7_front.png"})
    ex(ctx, "reference.set", {
        "id": "m7view_front", "target_name": "character", "role": "front",
        "projection": "orthographic", "source_path": crop["path"],
        "calibration": {"projection": "orthographic",
                        "u_axis": [1.0, 0.0, 0.0],
                        "d_axis": [0.0, 0.0, -1.0],
                        "origin_world": [ox, 0.0, oz],
                        "origin_px": [0, 0], "world_per_pixel": wpp},
        "provenance": "inferred",
        "notes": "M7 estimated calibration, identical to M6 settings"})
    roles = [("front", "m7view_front")]
    front_calib = {"projection": "orthographic", "u_axis": [1.0, 0.0, 0.0],
                   "d_axis": [0.0, 0.0, -1.0],
                   "origin_world": [ox, 0.0, oz],
                   "origin_px": [0, 0], "world_per_pixel": wpp}
    side_calib = None
    if side is not None:
        sx, sy, sw, sh = side["bbox"]
        scrop = ex(ctx, "sheet.crop", {"image_path": sheet,
                                       "bbox": side["bbox"],
                                       "out_name": "m7_side.png"})
        sox, soy = 0.0, -(sw / 2.0) * wpp
        soz = FRAME["cz0"] + (sh / 2.0) * wpp
        ex(ctx, "reference.set", {
            "id": "m7view_left", "target_name": "character",
            "role": "left", "projection": "orthographic",
            "source_path": scrop["path"],
            "calibration": {"projection": "orthographic",
                            "u_axis": [0.0, 1.0, 0.0],
                            "d_axis": [0.0, 0.0, -1.0],
                            "origin_world": [sox, soy, soz],
                            "origin_px": [0, 0],
                            "world_per_pixel": wpp},
            "provenance": "inferred",
            "notes": "M7 side calibration; u=+Y assumed (mirror disclosed)"})
        roles.append(("left", "m7view_left"))
        side_calib = {"projection": "orthographic",
                      "u_axis": [0.0, 1.0, 0.0],
                      "d_axis": [0.0, 0.0, -1.0],
                      "origin_world": [sox, soy, soz],
                      "origin_px": [0, 0], "world_per_pixel": wpp}

    comps = m6.infer_components(front, pixels, pw, ph)[:MAX_COMPONENTS]
    log(f"inferred {len(comps)} components: "
        + ", ".join(f"{c['label']}({c['area_px']})" for c in comps))
    RESULTS["components"] = [
        {k: c[k] for k in ("label", "rgb", "bbox_px", "area_px",
                           "vertical_position", "hue", "label_basis",
                           "uncertain")} | {"category":
                                            CATEGORY_OF.get(c["label"],
                                                             "body_core")}
        for c in comps]

    # ------------------------------------------------------------------
    # build M6 generic + M7 contour per component, evaluate both
    # ------------------------------------------------------------------
    comp_reports = []
    m6_names, m7_names = [], []
    for i, c in enumerate(comps):
        label = c["label"]
        cat = CATEGORY_OF.get(label, "body_core")
        # Evidence-based garment topology (see FLAT_DEPTH_RATIO): a garment
        # is a flat OPEN sheet only when side-view evidence shows it is
        # thin; wrap-around garments (skirts/pants) and any component
        # lacking side evidence default to CLOSED. The previous label-only
        # heuristic forced open half-loops on wrap-around skirts and
        # regressed their side view (controlled-test confirmed).
        if label in GARMENT_LABELS:
            _gr = garment_depth_width_ratio(c, front, side, pixels,
                                            pw, ph, bg[0], bg[1])
            open_ring = (_gr is not None and _gr < FLAT_DEPTH_RATIO)
        else:
            open_ring = False
        # M6 generic loft (reproduces the M6 blockout exactly)
        x0, y0, bw_, bh_ = c["bbox_px"]
        wx0 = (x0 - FRAME["cx_f"]) * wpp
        wx1 = (x0 + bw_ - FRAME["cx_f"]) * wpp
        wz1 = FRAME["cz0"] - (y0 - FRAME["cy_f"]) * wpp
        wz0 = FRAME["cz0"] - (y0 + bh_ - FRAME["cy_f"]) * wpp
        m6_name = f"m6comp_{i:02d}_{label}"
        ex(ctx, "mesh.loft", {"profiles": m6._rings_for(label, wx0, wx1,
                                                        wz0, wz1),
                              "name": m6_name, "cap_start": True,
                              "cap_end": True, "smooth": True})
        m6_names.append(m6_name)
        # M7 contour rings
        rings, meta = component_rings(c, front, side, pixels, pw, ph,
                                      bg[0], bg[1], open_ring=open_ring)
        if rings is None:
            log(f"component {i} ({label}): {meta.get('error')}; skipped")
            comp_reports.append({"index": i, "label": label,
                                 "category": cat, "built": False,
                                 "error": meta.get("error")})
            continue
        m7_name = f"m7comp_{i:02d}_{label}"
        loft_rings(ctx, rings, m7_name, closed=not open_ring)
        m7_names.append(m7_name)
        comp_reports.append({
            "index": i, "label": label, "category": cat, "built": True,
            "m6_object": m6_name, "m7_object": m7_name,
            "open_sheet": open_ring, "exponent": meta["exponent"],
            "fill_ratio": meta["fill_ratio"],
            "depth_source": meta["depth_source"],
            "ring_rows": meta["ring_rows"],
            "bbox_px": c["bbox_px"]})
        log(f"component {i:02d} {label}/{cat}: exponent="
            f"{meta['exponent']} depth={meta['depth_source']} "
            f"open={open_ring}")

    # ------------------------------------------------------------------
    # per-component evaluation: whole-view + component-mask IoU, both builds
    # ------------------------------------------------------------------
    for rep in comp_reports:
        if not rep.get("built"):
            continue
        x, y, bw_, bh_ = rep["bbox_px"]
        cmask_full = ce.component_mask(pixels, pw, ph, [x, y, bw_, bh_],
                                       bg[0], bg[1])
        cmask_front = comp_mask_in_frame(cmask_full, pw, [x, y, bw_, bh_],
                                         front["bbox"])
        for build in ("m6", "m7"):
            name = rep[f"{build}_object"]
            scores = {}
            # whole-view IoU via the registered reference (verified op)
            for role, ref_id in roles:
                r = ex(ctx, "silhouette.compare",
                       {"reference_id": ref_id, "object": name,
                        "role": role, "normalized": False,
                        "margin": 0.08, "background_rgb": list(bg[0])})
                scores[f"{role}_whole"] = r.get("iou")
            # component-mask IoU (driver-side projection, true frame)
            pm_full = project_component_mask(ctx, name, (bw, bh),
                                             front_calib)
            scores["front_comp"] = ev.mask_iou(cmask_front, pm_full,
                                               bw, bh)
            if side is not None:
                sx, sy, sw, sh = side["bbox"]
                smask = ce.component_mask(pixels, pw, ph,
                                          [sx, sy, sw, sh], bg[0], bg[1])
                # component rows within the side region
                t0r = (y - by) / max(bh - 1, 1)
                t1r = (y + bh_ - 1 - by) / max(bh - 1, 1)
                smask_crop = bytearray(sw * sh)
                for yy in range(sy, sy + sh):
                    t = (yy - sy) / max(sh - 1, 1)
                    if not (t0r - 1e-6 <= t <= t1r + 1e-6):
                        continue
                    for xx in range(sx, sx + sw):
                        smask_crop[(yy - sy) * sw + (xx - sx)] = \
                            smask[yy * pw + xx]
                spm_full = project_component_mask(ctx, name, (sw, sh),
                                                  side_calib)
                scores["side_comp"] = ev.mask_iou(smask_crop, spm_full,
                                                  sw, sh)
            rep[f"{build}_scores"] = scores
        t6 = ex(ctx, "mesh.topology", {"object": rep["m6_object"]})
        t7 = ex(ctx, "mesh.topology", {"object": rep["m7_object"]})
        rep["m6_topology"] = {k: t6.get(k) for k in
                              ("vertices", "faces", "components",
                               "boundary_edges", "non_manifold_edges",
                               "degenerate_faces", "closed_manifold")}
        rep["m7_topology"] = {k: t7.get(k) for k in
                              ("vertices", "faces", "components",
                               "boundary_edges", "non_manifold_edges",
                               "degenerate_faces", "closed_manifold")}
    RESULTS["components_detail"] = comp_reports

    # ------------------------------------------------------------------
    # assembly evaluation: M6 vs M7 under identical settings
    # ------------------------------------------------------------------
    m6_assembly = whole_view_iou(ctx, m6_names, roles, bg[0])
    m7_assembly = whole_view_iou(ctx, m7_names, roles, bg[0])
    RESULTS["assembly"] = {"m6": m6_assembly, "m7": m7_assembly}
    log(f"assembly M6 front={m6_assembly.get('front'):.4f} "
        f"side={m6_assembly.get('left'):.4f}")
    log(f"assembly M7 front={m7_assembly.get('front'):.4f} "
        f"side={m7_assembly.get('left'):.4f}")

    # ------------------------------------------------------------------
    # bounded per-component refinement (documented multi-objective rule)
    # ------------------------------------------------------------------
    corrections = 0
    stalls = 0
    accepted_log = []
    for it in range(1, MAX_ITERATIONS + 1):
        improved_any = False
        for rep in comp_reports:
            if not rep.get("built") or corrections >= MAX_CORRECTIONS:
                continue
            name = rep["m7_object"]
            base = component_rings(
                next(c for c in comps if c["bbox_px"] == rep["bbox_px"]),
                front, side, pixels, pw, ph, bg[0], bg[1],
                open_ring=rep["open_sheet"])
            if base[0] is None:
                continue
            base_rings = base[0]
            cur = rep.get("params", {"ws": 1.0, "hs": 1.0, "dx": 0.0,
                                     "dz": 0.0})
            cur_scores = rep["m7_scores"]
            rep["_cmask_front"] = comp_mask_in_frame(
                ce.component_mask(pixels, pw, ph, rep["bbox_px"],
                                  bg[0], bg[1]),
                pw, rep["bbox_px"], front["bbox"])
            # side component reference mask (rows within the component's
            # normalized span of the side region)
            rep["_cmask_side"] = None
            if side is not None:
                sx, sy, sw, sh = side["bbox"]
                smask = ce.component_mask(pixels, pw, ph,
                                          [sx, sy, sw, sh], bg[0], bg[1])
                t0r = (rep["bbox_px"][1] - by) / max(bh - 1, 1)
                t1r = (rep["bbox_px"][1] + rep["bbox_px"][3] - 1
                        - by) / max(bh - 1, 1)
                smask_crop = bytearray(sw * sh)
                for yy in range(sy, sy + sh):
                    t = (yy - sy) / max(sh - 1, 1)
                    if not (t0r - 1e-6 <= t <= t1r + 1e-6):
                        continue
                    for xx in range(sx, sx + sw):
                        smask_crop[(yy - sy) * sw + (xx - sx)] = \
                            smask[yy * pw + xx]
                rep["_cmask_side"] = (smask_crop, sw, sh)

            def score_of(rings, params):
                tmp = f"tmp_{name}"
                old = bpy.data.objects.get(tmp)
                if old:
                    bpy.data.objects.remove(old, do_unlink=True)
                loft_rings(ctx, rings, tmp, closed=not rep["open_sheet"])
                s = {}
                for role, ref_id in roles:
                    r = ex(ctx, "silhouette.compare",
                           {"reference_id": ref_id, "object": tmp,
                            "role": role, "normalized": False,
                            "margin": 0.08,
                            "background_rgb": list(bg[0])})
                    s[f"{role}_whole"] = r.get("iou")
                pm_full = project_component_mask(ctx, tmp, (bw, bh),
                                                 front_calib)
                s["front_comp"] = ev.mask_iou(
                    rep["_cmask_front"], pm_full, bw, bh)
                if rep.get("_cmask_side") is not None:
                    smask_crop, sw, sh = rep["_cmask_side"]
                    spm_full = project_component_mask(
                        ctx, tmp, (sw, sh), side_calib)
                    s["side_comp"] = ev.mask_iou(smask_crop, spm_full,
                                                 sw, sh)
                obj = bpy.data.objects.get(tmp)
                bpy.data.objects.remove(obj, do_unlink=True)
                return s

            def accepts(cand, base_s):
                # documented rule: the component-mask IoU is the primary
                # per-component objective — the weakest component view
                # must improve by >= 0.002, neither component view may
                # regress > 0.005, and the component's whole-view scores
                # (assembly guard) may not regress > 0.01
                ckeys = [k for k in base_s if k.endswith("_comp")]
                if not ckeys:
                    return False
                worst_c = min(cand[k] for k in ckeys)
                worst_b = min(base_s[k] for k in ckeys)
                if worst_c < worst_b + 0.002:
                    return False
                for k in ckeys:
                    if cand[k] < base_s[k] - 0.005:
                        return False
                wkeys = [k for k in base_s if k.endswith("_whole")]
                for k in wkeys:
                    if cand.get(k, 0.0) < base_s[k] - 0.01:
                        return False
                return True

            best_local = dict(cur)
            best_scores = dict(cur_scores)
            for pkey, steps in (("ws", WS_STEPS), ("hs", HS_STEPS),
                                ("dx", D_STEPS_PX), ("dz", D_STEPS_PX)):
                for step in steps:
                    trial = dict(best_local)
                    if pkey in ("ws", "hs"):
                        trial[pkey] = round(best_local[pkey] * step, 4)
                    else:
                        trial[pkey] = round(best_local[pkey]
                                            + step * wpp, 4)
                    rings = component_rings(
                        next(c for c in comps
                             if c["bbox_px"] == rep["bbox_px"]),
                        front, side, pixels, pw, ph, bg[0], bg[1],
                        ws=trial["ws"], hs=trial["hs"], dx=trial["dx"],
                        dz=trial["dz"], open_ring=rep["open_sheet"])[0]
                    if rings is None:
                        continue
                    corrections += 1
                    s = score_of(rings, trial)
                    if accepts(s, best_scores):
                        best_local, best_scores = trial, s
                        improved_any = True
                        log(f"iter {it} {rep['label']}: {pkey}->{trial[pkey]} "
                            f"front_whole={s.get('front_whole'):.4f} "
                            f"front_comp={s.get('front_comp'):.4f}")
                    if corrections >= MAX_CORRECTIONS:
                        break
                if corrections >= MAX_CORRECTIONS:
                    break
            if best_local != cur:
                # rebuild the component for real + checkpoint
                rings = component_rings(
                    next(c for c in comps if c["bbox_px"] == rep["bbox_px"]),
                    front, side, pixels, pw, ph, bg[0], bg[1],
                    ws=best_local["ws"], hs=best_local["hs"],
                    dx=best_local["dx"], dz=best_local["dz"],
                    open_ring=rep["open_sheet"])[0]
                old = bpy.data.objects.get(name)
                if old:
                    bpy.data.objects.remove(old, do_unlink=True)
                loft_rings(ctx, rings, name, closed=not rep["open_sheet"])
                rep["params"] = best_local
                rep["m7_scores"] = best_scores
                ex(ctx, "checkpoint.save",
                   {"label": f"m7_iter_{it}_{rep['label']}"})
                accepted_log.append({"iteration": it,
                                     "component": rep["label"],
                                     "params": best_local})
        stalls = 0 if improved_any else stalls + 1
        if stalls >= NO_IMPROVEMENT_STOP or corrections >= MAX_CORRECTIONS:
            break
    RESULTS["refinement"] = {
        "iterations": it if comp_reports else 0,
        "corrections": corrections,
        "accepted": accepted_log,
        "stopping": ("budget" if corrections >= MAX_CORRECTIONS
                     else "no improvement" if stalls else "iterations")}
    log(f"refinement: {corrections} corrections, "
        f"{len(accepted_log)} accepted")

    # re-evaluate assembly after refinement
    m7_assembly_final = whole_view_iou(ctx, m7_names, roles, bg[0])
    RESULTS["assembly"]["m7_final"] = m7_assembly_final
    log(f"assembly M7 final front={m7_assembly_final.get('front'):.4f} "
        f"side={m7_assembly_final.get('left'):.4f}")

    # ------------------------------------------------------------------
    # edge alignment: both builds under both metrics
    # ------------------------------------------------------------------
    def collect_segments(names):
        segs = []
        for name in names:
            obj = bpy.data.objects.get(name)
            if not obj:
                continue
            mw = obj.matrix_world
            pts = []
            for v in obj.data.vertices:
                p = mw @ v.co
                pts.append((FRAME["cx_f"] + p.x / wpp,
                            FRAME["cy_f"] + (FRAME["cz0"] - p.z) / wpp))
            for e in obj.data.edges:
                segs.append((pts[e.vertices[0]], pts[e.vertices[1]]))
        return segs

    candidates = [((s["p0"][0], s["p0"][1]), (s["p1"][0], s["p1"][1]))
                  for s in front.get("wireframe_segments", [])]
    # component depth ordering for occlusion (front view: camera at -Y)
    depths = {}
    for rep in comp_reports:
        if rep.get("built"):
            obj = bpy.data.objects.get(rep["m7_object"])
            if obj:
                ys = [v.co.y for v in obj.data.vertices]
                depths[rep["m7_object"]] = sum(ys) / len(ys)
    edge_results = {}
    for build, names in (("m6", m6_names), ("m7", m7_names)):
        segs = collect_segments(names)
        m6_metric = ev.m6_edge_agreement(segs, candidates)
        m7_metric = ev.edge_alignment(segs, candidates)
        edge_results[build] = {"m6_metric": m6_metric,
                               "m7_metric": m7_metric}
        log(f"edge {build}: m6_metric={m6_metric['matched_edges']}/"
            f"{m6_metric['mesh_edges']} m7_metric="
            f"{m7_metric['matched_edges']}/{m7_metric['mesh_edges']} "
            f"(candidates {len(candidates)})")
    RESULTS["edge_alignment"] = edge_results

    # ------------------------------------------------------------------
    # topology summary + category gates
    # ------------------------------------------------------------------
    topo_ok = True
    for rep in comp_reports:
        if not rep.get("built"):
            continue
        t = rep["m7_topology"]
        cat = rep["category"]
        if cat in ("rigid_accessory", "organic", "body_core"):
            if not t["closed_manifold"]:
                topo_ok = False
                log(f"TOPOLOGY FAIL {rep['label']}: not closed manifold")
        else:  # garment
            if t["non_manifold_edges"] != 0 or t["degenerate_faces"] != 0:
                topo_ok = False
                log(f"TOPOLOGY FAIL {rep['label']}: {t}")
    RESULTS["topology_ok"] = topo_ok

    # component-level gain check (pre-registered)
    gains = {}
    for rep in comp_reports:
        if not rep.get("built"):
            continue
        m6_best = max(v for k, v in rep["m6_scores"].items()
                      if isinstance(v, (int, float)))
        m7_best = max(v for k, v in rep["m7_scores"].items()
                      if isinstance(v, (int, float)))
        gains[rep["label"]] = {"m6_best": round(m6_best, 4),
                               "m7_best": round(m7_best, 4),
                               "gain": round(m7_best - m6_best, 4)}
    RESULTS["component_gains"] = gains

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------
    diag = {"renders": [], "overlays": []}
    for rep in comp_reports[:3]:
        if not rep.get("built"):
            continue
        for view in ("front", "side"):
            r = ex(ctx, "render.views",
                   {"object": rep["m7_object"], "views": [view],
                    "resolution": 512, "orthographic": True,
                    "wireframe": True})
            diag["renders"].append({"component": rep["label"],
                                    "view": view, "paths": r.get("paths")})
    # edge-alignment overlay on the front crop
    overlay_path = os.path.join(out_dir, "edge_alignment_front.png")
    fw_, fh_ = bw, bh
    buf = bytearray(fw_ * fh_ * 4)
    for yy in range(fh_):
        for xx in range(fw_):
            src = ((by + yy) * pw + (bx + xx)) * 4
            i = (yy * fw_ + xx) * 4
            buf[i] = int(pixels[src] * 255)
            buf[i + 1] = int(pixels[src + 1] * 255)
            buf[i + 2] = int(pixels[src + 2] * 255)
            buf[i + 3] = 255

    def draw_seg(p0, p1, rgb, thick=1):
        x0, y0 = p0
        x1, y1 = p1
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for s in range(steps + 1):
            t = s / max(steps, 1)
            xx = int(round(x0 + (x1 - x0) * t)) - bx
            yy = int(round(y0 + (y1 - y0) * t)) - by
            for dy in range(-thick, thick + 1):
                for dx in range(-thick, thick + 1):
                    px, py = xx + dx, yy + dy
                    if 0 <= px < fw_ and 0 <= py < fh_:
                        i = (py * fw_ + px) * 4
                        buf[i], buf[i + 1], buf[i + 2] = rgb

    for (a, b) in collect_segments(m7_names):
        draw_seg(a, b, (220, 40, 40), thick=0)   # mesh edges: red
    for s in front.get("wireframe_segments", [])[:200]:
        draw_seg(tuple(s["p0"]), tuple(s["p1"]), (40, 200, 60), thick=0)
    write_png(overlay_path, fw_, fh_, buf)
    diag["overlays"].append(overlay_path)
    RESULTS["diagnostics"] = diag

    # ------------------------------------------------------------------
    # acceptance against pre-registered thresholds
    # ------------------------------------------------------------------
    # acceptance, two tiers (user decision 2026-12-17): the mission's
    # RELATIVE criterion governs; the pre-registered ABSOLUTE thresholds
    # are reported as-is and are NOT re-baselined or claimed as passed.
    # mission_relative (GOVERNING): contour-driven (M7) geometry must be
    # measurably more faithful than M6's generic lofts under identical
    # crops/calibration/settings -- the mission's own success definition.
    # preregistered_absolute (REPORTED, not binding): absolute IoU/edge/
    # topology thresholds calibrated against the M6 baseline measured with
    # the PRE-FIX silhouette metric (Gate 1 finding: it truncated
    # non-square reference crops). After the fix the absolute scale
    # shifted down for BOTH builds; these are reported honestly.
    m6_assembly_scores = RESULTS["assembly"]["m6"]
    m6_front = m6_assembly_scores.get("front", 0.0)
    m6_side = m6_assembly_scores.get("left", 0.0)
    m7_front = m7_assembly_final.get("front", 0.0)
    m7_side = (m7_assembly_final.get("left", 0.0)
               if "left" in m7_assembly_final else 0.0)
    mission_relative = {
        "m6_front": round(m6_front, 4), "m6_side": round(m6_side, 4),
        "m7_front": round(m7_front, 4), "m7_side": round(m7_side, 4),
        "front_gain": round(m7_front - m6_front, 4),
        "side_gain": round(m7_side - m6_side, 4),
        "front_improved": bool(m7_front > m6_front),
        "side_improved": bool(m7_side > m6_side),
    }
    mission_relative["pass"] = bool(mission_relative["front_improved"]
                                    and mission_relative["side_improved"])
    RESULTS["acceptance_mission_relative"] = mission_relative

    abs_checks = {
        "front_iou": (m7_front, PRE_REGISTERED["front_iou_min"], ">="),
        "side_iou": (m7_side, PRE_REGISTERED["side_iou_min"], ">="),
        "edge_gain_pp": (
            100.0 * (edge_results["m7"]["m7_metric"]["matched_edges"]
                     / max(edge_results["m7"]["m7_metric"]
                           ["should_match_edges"], 1)
                     - edge_results["m6"]["m7_metric"]["matched_edges"]
                     / max(edge_results["m6"]["m7_metric"]
                           ["should_match_edges"], 1)),
            PRE_REGISTERED["edge_match_gain_pp_min"], ">="),
        "topology": (topo_ok, True, "=="),
    }
    acceptance = {}
    for key, (value, threshold, op) in abs_checks.items():
        ok = (value >= threshold) if op == ">=" else (value == threshold)
        acceptance[key] = {"value": round(value, 4) if isinstance(
            value, float) else value,
            "threshold": threshold, "op": op, "pass": bool(ok)}
    RESULTS["acceptance_preregistered_absolute"] = acceptance
    RESULTS["acceptance_preregistered_absolute_all_pass"] = all(
        v["pass"] for v in acceptance.values())
    # binding acceptance = the mission-relative criterion
    RESULTS["acceptance_all_pass"] = mission_relative["pass"]
    log(f"acceptance mission_relative (GOVERNING): "
        f"{json.dumps(mission_relative)}")
    log("acceptance preregistered_absolute (REPORTED, not binding; "
        "calibrated against the pre-fix metric, NOT re-baselined): "
        f"{json.dumps(acceptance)}")

    RESULTS["uncertainty"] = {
        "calibration": ("estimated from view bbox + assumed 1.6-world-unit "
                        "character height; side u-axis mirror assumed; "
                        "identical to M6 settings for comparability"),
        "component_labels": ("M6 position/colour heuristics; each carries "
                             "uncertain=True; categories derived from "
                             "labels"),
        "side_depth": ("upper bound when the component is not the widest "
                       "thing in its side-view rows"),
        "wireframe": ("illustrated synthetic overlay; agreement is a soft "
                      "hypothesis check, never proof of 3D correctness"),
        "no_ground_truth": ("benchmark has no GT mesh; all IoU measures "
                            "agreement with the reference image only"),
        "edge_metric": ("M7 segment metric validated by controlled "
                        "fixtures (tests/m7_metric_fixtures.py); M6 "
                        "endpoint metric reproduced for comparison"),
    }
    report_path = os.path.join(out_dir, "reconstruction_report.json")

    def jsonable(o):
        if isinstance(o, dict):
            return {k: jsonable(v) for k, v in o.items()
                    if not k.startswith("_")}
        if isinstance(o, (list, tuple)):
            return [jsonable(v) for v in o]
        if isinstance(o, (bytearray, bytes)):
            return f"<{len(o)} bytes>"
        return o

    ck = ex(ctx, "checkpoint.save", {"label": "m7_final"})
    elapsed = time.monotonic() - t_start
    RESULTS["elapsed_seconds"] = round(elapsed, 1)
    RESULTS["blend_path"] = ck.get("blend_path")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(jsonable(RESULTS), fh, indent=1, ensure_ascii=False)
    log(f"report: {report_path}")
    log(f"blend: {ck.get('blend_path')}")
    log(f"elapsed: {elapsed:.1f}s (budget {PRE_REGISTERED['wall_time_max_s']}s)")
    log(f"M7_MISSION_RELATIVE "
        f"{'PASS' if RESULTS['acceptance_mission_relative']['pass'] else 'FAIL'}"
        f" | preregistered_absolute_all_pass="
        f"{RESULTS['acceptance_preregistered_absolute_all_pass']}")


if __name__ == "__main__":
    main()
