"""M6 reference-driven character reconstruction driver (headless).

Reads a sheet analysis (tests/m6_sheet_probe.py output) plus the sheet
pixels, infers a component hierarchy PER REFERENCE (position/colour
heuristics over measured color masses — never a hardcoded character
template), builds real editable geometry with the EXISTING geometry
engine (mesh.loft; no second engine), and evaluates it against the
reference with the M5 measurement machinery: per-view references with
ESTIMATED calibration, silhouette IoU (hard measurement), and
projected-mesh-edge vs wireframe-candidate agreement as a SOFT
constraint. Bounded refinement loop with checkpoints; uncertainty always
reported.

Coordinate frame (declared assumptions, recorded in the report):
  * primary (widest) body region is the front view; u=+X to the right in
    the image, d=-Z down; the character is treated as bilaterally
    symmetric so the mirror choice does not change the fit;
  * world scale: assumed character height 1.6 world units;
  * world origin: X=0 at the region's horizontal centre, Z=0 at the
    region's bottom;
  * all pixel coordinates below are FULL-SHEET pixels; crops are only
    used as reference images for the M5 comparison ops.

No ground truth exists for the primary benchmark: this driver never
claims geometric correctness, only measured agreement with the reference
image plus honest uncertainty.

Run headlessly via ./tests/run_m6_reconstruct.sh
"""

import json
import math
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402

CHAR_HEIGHT_WORLD = 1.6          # declared assumption
FRONT_BG = ((0.75, 0.75, 0.75), 0.0608)  # replaced from analysis in main
MAX_ITERATIONS = 6
MAX_CORRECTIONS = 12
NO_IMPROVEMENT_STOP = 2
MAX_COMPONENTS = 10
COLOR_MERGE_DELTA = 0.16

RESULTS: dict = {"stages": []}
FRAME: dict = {}  # full-sheet <-> world mapping, filled in main()


def log(msg):
    print(f"[m6] {msg}", flush=True)


def ex(ctx, name, params):
    r = ctx.registry.execute(ctx, name, params)
    if not r.ok:
        raise RuntimeError(f"{name} failed: {r.error}")
    return r.data


# ---------------------------------------------------------------------------
# Stage C: component hierarchy inference (per reference, not hardcoded)
# ---------------------------------------------------------------------------

def _hue(rgb):
    r, g, b = rgb
    mx, mn = max(rgb), min(rgb)
    if mx - mn < 0.08:
        return "neutral"
    if r >= mx:
        return "warm" if r - b > 0.25 else "orange"
    if g >= mx:
        return "green"
    if b >= mx and r >= g:
        return "violet"
    if b >= mx:
        return "blue"
    return "warm"


def infer_components(front_region, pixels, w, h):
    """Segment the primary view into vertical color bands (per-row median
    foreground color — stable against thin wireframe lines), then label
    bands by vertical position + hue heuristics. Every label carries its
    basis and uncertain=True; nothing is asserted as ground truth."""
    from blender_artisan.engine import sheet as sh
    bg, tol = FRONT_BG
    mask = sh.foreground_mask(pixels, w, h, bg, tol)
    bands = sh.vertical_color_bands(pixels, w, h, front_region["bbox"],
                                    mask, bg, tol)
    masses = [{"rgb": b["mean_rgb"], "bbox": b["bbox"], "area": b["area"]}
              for b in bands if b["area"] > 200][:MAX_COMPONENTS]
    rh = max(front_region["bbox"][3], 1)
    ry = front_region["bbox"][1]
    comps = []
    for m in masses:
        vp = (m["bbox"][1] - ry) / rh
        hue = _hue(m["rgb"])
        bright = max(m["rgb"])
        if vp < 0.16:
            label = "hat" if hue in ("warm", "orange") else "hair_top"
        elif vp < 0.34:
            if bright > 0.7 and hue in ("warm", "orange", "neutral"):
                label = "head"
            elif hue == "blue":
                label = "hair"
            else:
                label = "head"
        elif vp < 0.56:
            label = "torso"
        elif vp < 0.74:
            label = "skirt_or_legs"
        else:
            label = "boots" if hue in ("warm", "orange") else "legs"
        comps.append({
            "label": label,
            "rgb": m["rgb"],
            "bbox_px": m["bbox"],
            "area_px": m["area"],
            "vertical_position": round(vp, 3),
            "hue": hue,
            "label_basis": ("vertical color band + position/hue heuristic, "
                            "inferred per reference"),
            "uncertain": True,
        })
    return comps


# ---------------------------------------------------------------------------
# geometry (existing engine only: mesh.loft)
# ---------------------------------------------------------------------------

def _rings_for(label, x0, x1, z0, z1):
    cx = (x0 + x1) / 2.0
    w = max((x1 - x0) / 2.0, 1e-4)
    h = z1 - z0
    if label in ("head", "hair", "hair_top"):
        n, prof = 8, [0.55, 0.9, 1.0, 0.9, 0.55]
    elif label == "hat":
        n, prof = 8, [1.0, 0.8, 0.45, 0.15]
    elif label == "torso":
        n, prof = 6, [0.8, 1.0, 0.95, 0.8]
    elif label == "skirt_or_legs":
        n, prof = 6, [0.7, 0.85, 1.0, 0.9]
    else:
        n, prof = 4, [0.9, 1.0, 1.0, 0.9]
    rings = []
    for i, f in enumerate(prof):
        t = i / max(len(prof) - 1, 1)
        z = z0 + t * h
        rw = w * f
        rd = rw * 0.7
        if n == 4:
            ring = [[cx + rw, rd, z], [cx - rw, rd, z],
                    [cx - rw, -rd, z], [cx + rw, -rd, z]]
        else:
            ring = [[cx + rw * math.cos(2 * math.pi * k / n),
                     rd * math.sin(2 * math.pi * k / n), z]
                    for k in range(n)]
        rings.append(ring)
    return rings


def build_components(ctx, comps, params):
    wpp = FRAME["wpp"]
    names = []
    for i, c in enumerate(comps):
        name = f"comp_{i:02d}_{c['label']}"
        x0, y0, bw, bh = c["bbox_px"]
        wx0 = (x0 - FRAME["cx_f"]) * wpp
        wx1 = (x0 + bw - FRAME["cx_f"]) * wpp
        wz1 = FRAME["cz0"] - (y0 - FRAME["cy_f"]) * wpp
        wz0 = FRAME["cz0"] - (y0 + bh - FRAME["cy_f"]) * wpp
        ws = params.get("width_scale", 1.0)
        hs = params.get("height_scale", 1.0)
        cxm = (wx0 + wx1) / 2.0
        wx0 = cxm + (wx0 - cxm) * ws
        wx1 = cxm + (wx1 - cxm) * ws
        wzm = (wz0 + wz1) / 2.0
        wz0 = wzm + (wz0 - wzm) * hs
        wz1 = wzm + (wz1 - wzm) * hs
        rings = _rings_for(c["label"], wx0, wx1, wz0, wz1)
        existing = bpy.data.objects.get(name)
        if existing:
            bpy.data.objects.remove(existing, do_unlink=True)
        ex(ctx, "mesh.loft", {"profiles": rings, "name": name,
                              "cap_start": True, "cap_end": True,
                              "smooth": True})
        names.append(name)
    return names


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def evaluate(ctx, names, roles):
    out = {}
    for role, ref_id in roles:
        res = ex(ctx, "silhouette.compare",
                 {"reference_id": ref_id, "objects": names,
                  "role": role, "normalized": False, "margin": 0.08,
                  "background_rgb": list(FRONT_BG[0])})
        out[role] = res.get("iou", res)
    return out


def edge_agreement(ctx, names, segments, tol_px=3.0):
    """Project real mesh edges into the front view (full-sheet px) and
    compare with detected wireframe candidates. SOFT: counts only."""
    wpp = FRAME["wpp"]
    matched = 0
    mesh_edges = 0
    segs_used = set()
    for name in names:
        obj = bpy.data.objects.get(name)
        if not obj:
            continue
        mw = obj.matrix_world
        pts = []
        for v in obj.data.vertices:
            p = mw @ v.co
            px = FRAME["cx_f"] + p.x / wpp
            py = FRAME["cy_f"] + (FRAME["cz0"] - p.z) / wpp
            pts.append((px, py))
        for e in obj.data.edges:
            a, b = pts[e.vertices[0]], pts[e.vertices[1]]
            mesh_edges += 1
            for si, s in enumerate(segments):
                if si in segs_used:
                    continue
                x1, y1 = s["p0"]
                x2, y2 = s["p1"]
                vx, vy = x2 - x1, y2 - y1
                ln2 = vx * vx + vy * vy or 1e-9
                t = max(0.0, min(1.0, ((a[0] - x1) * vx + (a[1] - y1) * vy)
                                 / ln2))
                d = math.hypot(a[0] - (x1 + t * vx), a[1] - (y1 + t * vy))
                if d < tol_px:
                    matched += 1
                    segs_used.add(si)
                    break
    return {"mesh_edges": mesh_edges, "matched_edges": matched,
            "extra_edges": mesh_edges - matched,
            "wireframe_candidates": len(segments),
            "unmatched_candidates": len(segments) - len(segs_used),
            "note": ("soft constraint: projected mesh edges vs illustrated "
                     "wireframe candidates; agreement does not prove 3D "
                     "correctness")}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        print("usage: m6_reconstruct.py -- <analysis.json> <out_dir> "
              "[sheet.png]")
        sys.exit(2)
    analysis_path, out_dir = argv[0], argv[1]
    sheet = argv[2] if len(argv) > 2 else None
    only = None
    if len(argv) > 3 and argv[3].strip():
        only = [s.strip() for s in argv[3].split(",") if s.strip()]
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.monotonic()

    with open(analysis_path, "r", encoding="utf-8") as fh:
        analysis = json.load(fh)
    if sheet is None:
        sheet = analysis.get("image_path")
    global FRONT_BG
    FRONT_BG = (tuple(analysis["background"]["rgb"]),
                float(analysis["background"]["tolerance"]))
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
    if not body:
        log("no body regions found")
        sys.exit(1)
    front = max(body, key=lambda r: r["area"])
    side = next((r for r in body
                 if r["classification"]["primary"] == "side"), None)
    bx, by, bw, bh = front["bbox"]
    FRAME["wpp"] = CHAR_HEIGHT_WORLD / bh
    FRAME["cx_f"] = bx + bw / 2.0
    FRAME["cy_f"] = by + bh / 2.0
    FRAME["cz0"] = CHAR_HEIGHT_WORLD / 2.0
    wpp = FRAME["wpp"]
    log(f"primary view bbox={front['bbox']} "
        f"primary={front['classification']['primary']} "
        f"uncertain={front['classification']['uncertain']} wpp={wpp:.5f}")

    # crop primary view; register with ESTIMATED calibration. The crop's
    # px (0,0) is full-sheet (bx, by); world at that point:
    ox = (bx - FRAME["cx_f"]) * wpp
    oz = FRAME["cz0"] - (by - FRAME["cy_f"]) * wpp
    crop = ex(ctx, "sheet.crop", {"image_path": sheet, "bbox": front["bbox"],
                                  "out_name": "m6_front.png"})
    ex(ctx, "reference.set", {
        "id": "m6view_front", "target_name": "character", "role": "front",
        "projection": "orthographic", "source_path": crop["path"],
        "calibration": {"projection": "orthographic",
                        "u_axis": [1.0, 0.0, 0.0],
                        "d_axis": [0.0, 0.0, -1.0],
                        "origin_world": [ox, 0.0, oz],
                        "origin_px": [0, 0], "world_per_pixel": wpp},
        "provenance": "inferred",
        "notes": "M6 estimated calibration from the view bbox; assumed "
                 "1.6-world-unit character height; mirror/orientation "
                 "assumed for a symmetric character"})
    RESULTS["calibration_front"] = {"origin_world": [ox, 0.0, oz],
                                    "world_per_pixel": wpp,
                                    "assumed_character_height":
                                    CHAR_HEIGHT_WORLD}
    roles = [("front", "m6view_front")]
    if side is not None:
        sx, sy, sw_, sh_ = side["bbox"]
        scrop = ex(ctx, "sheet.crop", {"image_path": sheet,
                                       "bbox": side["bbox"],
                                       "out_name": "m6_side.png"})
        # side view: u=+Y assumed (mirror ambiguity disclosed); the crop's
        # px (0,0) maps to world Y = -(sw/2)*wpp so the view centre is Y=0
        sox = 0.0
        soy = -(sw_ / 2.0) * wpp
        soz = FRAME["cz0"] + (sh_ / 2.0) * wpp
        ex(ctx, "reference.set", {
            "id": "m6view_left", "target_name": "character",
            "role": "left", "projection": "orthographic",
            "source_path": scrop["path"],
            "calibration": {"projection": "orthographic",
                            "u_axis": [0.0, 1.0, 0.0],
                            "d_axis": [0.0, 0.0, -1.0],
                            "origin_world": [sox, soy, soz],
                            "origin_px": [0, 0], "world_per_pixel": wpp},
            "provenance": "inferred",
            "notes": "M6 estimated side-view calibration; u=+Y assumed "
                     "(left/right mirror ambiguity disclosed)"})
        roles.append(("left", "m6view_left"))
        RESULTS["calibration_side"] = {"origin_world": [sox, soy, soz],
                                       "world_per_pixel": wpp,
                                       "u_axis_assumed": "+Y"}

    comps = infer_components(front, pixels, pw, ph)
    if only:
        comps = [c for c in comps if c["label"] in only]
        log(f"component filter {only} -> {len(comps)} components")
    log(f"inferred {len(comps)} components: "
        + ", ".join(f"{c['label']}({c['area_px']})" for c in comps))
    RESULTS["components"] = comps

    params = {"width_scale": 1.0, "height_scale": 1.0}
    names = build_components(ctx, comps, params)
    best = evaluate(ctx, names, roles)
    best_iou = best["front"]
    log(f"initial front IoU {best_iou:.4f}"
        + (f" side IoU {best.get('left'):.4f}" if "left" in best else ""))

    # bounded refinement: coordinate descent on global width/height scale
    iterations = 0
    corrections = 0
    stalls = 0
    for it in range(1, MAX_ITERATIONS + 1):
        iterations = it
        improved = False
        for key in ("width_scale", "height_scale"):
            for sign in (1.0, -1.0):
                trial = dict(params)
                trial[key] = round(params[key] + sign * 0.06, 4)
                names_t = build_components(ctx, comps, trial)
                iou = evaluate(ctx, names_t, roles)["front"]
                corrections += 1
                if iou > best_iou + 1e-4:
                    best_iou = iou
                    params = trial
                    names = names_t
                    improved = True
                    ex(ctx, "checkpoint.save",
                       {"label": f"m6_iter_{it}_{key}_{int(sign):+d}"})
                    log(f"iter {it}: {key} {sign:+.0f} -> front IoU "
                        f"{iou:.4f}")
                    break
                names = build_components(ctx, comps, params)
            if corrections >= MAX_CORRECTIONS:
                break
        if not improved:
            stalls += 1
            if stalls >= NO_IMPROVEMENT_STOP:
                break
        else:
            stalls = 0
        if corrections >= MAX_CORRECTIONS:
            break

    RESULTS["refinement"] = {
        "iterations": iterations, "corrections": corrections,
        "final_params": params, "best_front_iou": best_iou,
        "per_view_iou": best,
        "stopping": ("all budgets exhausted" if corrections >=
                     MAX_CORRECTIONS else
                     ("no improvement" if stalls else "budget"))}
    log(f"refined to front IoU {best_iou:.4f} ({corrections} corrections)")

    # topology validation per component
    topo = {}
    for name in names:
        t = ex(ctx, "mesh.topology", {"object": name})
        topo[name] = {
            "vertices": t.get("vertices"), "faces": t.get("faces"),
            "components": t.get("components"),
            "non_manifold_edges": t.get("non_manifold_edges"),
            "boundary_edges": t.get("boundary_edges"),
            "degenerate_faces": t.get("degenerate_faces"),
            "closed_manifold": t.get("closed_manifold")}
    RESULTS["topology"] = topo
    log("topology: " + json.dumps(topo))

    agree = edge_agreement(ctx, names, front["wireframe_segments"])
    RESULTS["edge_agreement"] = agree
    log(f"edge agreement: {json.dumps(agree)}")

    # diagnostic renders (single largest component; union comparison is
    # covered by silhouette.compare's difference image)
    renders = []
    if names:
        for view in ("front", "side", "three_quarter"):
            r = ex(ctx, "render.views",
                   {"object": names[0], "views": [view],
                    "resolution": 512, "orthographic": True,
                    "wireframe": view == "front"})
            renders.append({"view": view, "result": r})
    RESULTS["renders"] = renders

    RESULTS["uncertainty"] = {
        "calibration": ("estimated from view bbox + assumed 1.6-world-unit "
                        "character height; not measured; side view u-axis "
                        "mirror assumed"),
        "view_roles": [
            {"region": r["classification"]["label"],
             "primary": r["classification"]["primary"],
             "uncertain": r["classification"]["uncertain"]}
            for r in analysis["regions"]],
        "component_labels": ("heuristic position/colour per reference; "
                             "each carries uncertain=True"),
        "wireframe": ("illustrated overlay treated as hypothesis; edge "
                      "agreement is a soft constraint"),
        "no_ground_truth": ("primary benchmark has no GT mesh; IoU measures "
                            "agreement with the reference image only"),
    }
    report_path = os.path.join(out_dir, "reconstruction_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, indent=1, ensure_ascii=False)
    ck = ex(ctx, "checkpoint.save", {"label": "m6_final"})
    log(f"report: {report_path}")
    log(f"blend: {ck.get('blend_path')}")
    log(f"elapsed: {time.monotonic() - t_start:.1f}s")


if __name__ == "__main__":
    main()