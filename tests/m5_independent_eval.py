"""M5 Stage D — independent ground-truth comparison.

Compares the reconstruction's FINAL scene (final.blend) against the hidden
ground truth (ground_truth.blend) using ONLY:
  * the fixture's pre-registered acceptance thresholds (fixture.json),
  * independent measurements (bmesh topology, bbox, surface distance),
  * per-view silhouette IoU computed by this evaluator, not the agent.

The reconstruction's own report is never read — independence is the point.
Thresholds are fixed at fixture-generation time and are never lowered here.

Run headlessly:
    blender --background --factory-startup \
        --python tests/m5_independent_eval.py -- \
        <fixture-dir> <recon-out-dir> [eval-out-dir]
"""

import json
import math
import os
import sys
import time
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import bmesh  # noqa: E402

import bpy  # noqa: E402

from blender_artisan.engine import silhouette as sil  # noqa: E402

COMPONENTS = ("Housing", "Protrusion", "BasePlate")
t0 = time.monotonic()
REPORT = {"checks": {}, "views": {}, "landmarks": [],
          "dimensions": [], "bboxes": [], "centers": [], "topology": {}}


def log(msg):
    print(f"[{time.monotonic() - t0:6.2f}s] {msg}", flush=True)


def world_positions(obj):
    mw = obj.matrix_world
    return [c for v in obj.data.vertices for c in (mw @ v.co)]


def world_faces_polys(obj):
    return [list(p.vertices) for p in obj.data.polygons]


def world_bbox(pos):
    xs, ys, zs = pos[0::3], pos[1::3], pos[2::3]
    return {"min": [min(xs), min(ys), min(zs)],
            "max": [max(xs), max(ys), max(zs)],
            "center": [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                       (min(zs) + max(zs)) / 2],
            "size": [max(xs) - min(xs), max(ys) - min(ys),
                     max(zs) - min(zs)]}


def topology_metrics(obj):
    """Independent bmesh topology (not mesh.topology op)."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        non_manifold_edges = sum(1 for e in bm.edges
                                 if len(e.link_faces) != 2)
        boundary_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        degenerate = sum(1 for f in bm.faces if f.calc_area() < 1e-12)
        # connected components over faces
        seen = set()
        components = 0
        for f in bm.faces:
            if f.index in seen:
                continue
            components += 1
            stack = [f]
            seen.add(f.index)
            while stack:
                cur = stack.pop()
                for e in cur.edges:
                    for nf in e.link_faces:
                        if nf.index not in seen:
                            seen.add(nf.index)
                            stack.append(nf)
        return {"closed_manifold": non_manifold_edges == 0,
                "non_manifold_edges": non_manifold_edges,
                "boundary_edges": boundary_edges,
                "degenerate_faces": degenerate,
                "components": components,
                "vertices": len(bm.verts), "faces": len(bm.faces)}
    finally:
        bm.free()


def union_mask(objs, calib, res):
    mask = bytearray(res * res)
    for obj in objs:
        pos = world_positions(obj)
        faces = world_faces_polys(obj)
        m = sil.project_mesh_silhouette(pos, faces,
                                        projection="orthographic",
                                        resolution=res, calib=calib)
        for i, v in enumerate(m):
            if v:
                mask[i] = 1
    return mask


def save_mask_png(path, mask, w, h):
    buf = [0.0] * (w * h * 4)
    for i, v in enumerate(mask):
        if i < w * h:
            y = i // w
            x = i % w
            val = 1.0 if v else 0.0
            buf[(y * w + x) * 4:(y * w + x) * 4 + 4] = [val, val, val, 1.0]
    img = bpy.data.images.new(os.path.basename(path), w, h, alpha=True)
    img.pixels = buf
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def load_mask_png(path, w, h):
    img = bpy.data.images.load(path)
    px = list(img.pixels)
    bpy.data.images.remove(img)
    mask = bytearray(w * h)
    for i in range(w * h):
        if px[i * 4] > 0.5:
            mask[i] = 1
    return mask


def save_overlay(path, gt_mask, final_mask, w, h):
    """agree=white, GT-only=red, final-only=blue (bottom-up rows)."""
    buf = [0.0] * (w * h * 4)
    for i in range(w * h):
        g, f = gt_mask[i], final_mask[i]
        if g and f:
            rgb = (0.9, 0.9, 0.9)
        elif g:
            rgb = (0.9, 0.15, 0.15)
        elif f:
            rgb = (0.15, 0.3, 0.95)
        else:
            rgb = (0.05, 0.05, 0.05)
        buf[i * 4:i * 4 + 4] = [*rgb, 1.0]
    img = bpy.data.images.new(os.path.basename(path), w, h, alpha=True)
    img.pixels = buf
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def surface_distance(obj, world):
    hit = obj.closest_point_on_mesh(world)
    if hit and hit[0]:
        loc = hit[1]
        return math.sqrt(sum((loc[k] - world[k]) ** 2 for k in range(3)))
    # fallback: vertex scan
    pos = world_positions(obj)
    return min(math.sqrt(sum((pos[3 * i + k] - world[k]) ** 2
                             for k in range(3)))
               for i in range(len(pos) // 3))


def landmark_component(lm):
    comp = (lm.get("component") or "").strip()
    if not comp:
        return None
    return comp.split("/")[0].strip()


def measure_scene(views, calibs, res, fixture, tag):
    """Metrics for whichever scene is currently loaded."""
    out = {"bbox": {}, "topology": {}, "landmark_displacement": {}}
    for name in COMPONENTS:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise RuntimeError(f"{tag}: missing component {name}")
        out["bbox"][name] = world_bbox(world_positions(obj))
        out["topology"][name] = topology_metrics(obj)
    for lm in fixture["landmarks"]:
        comp = landmark_component(lm)
        obj = bpy.data.objects.get(comp) if comp else None
        if obj is None:
            raise RuntimeError(f"{tag}: missing landmark component {comp}")
        out["landmark_displacement"][lm["name"]] = surface_distance(
            obj, lm["world"])
    return out


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("usage: m5_independent_eval.py <fixture> <recon> "
                         "[eval-out]")
    fixture_dir, recon_dir = argv[0], argv[1]
    eval_dir = argv[2] if len(argv) > 2 else os.path.join(
        recon_dir, "independent_eval")
    os.makedirs(eval_dir, exist_ok=True)

    fixture = json.load(open(os.path.join(fixture_dir, "fixture.json"),
                             encoding="utf-8"))
    thr = fixture["acceptance_thresholds"]
    res = fixture["reference_resolution"]
    views = sorted(fixture["references"].keys())
    calibs = {r: fixture["references"][r]["calibration"] for r in views}

    # ---- pass 1: ground truth ------------------------------------------
    bpy.ops.wm.open_mainfile(
        filepath=os.path.join(fixture_dir, "ground_truth.blend"))
    gt = measure_scene(views, calibs, res, fixture, "GT")
    gt_masks = {}
    for role in views:
        gt_masks[role] = union_mask(
            [bpy.data.objects[n] for n in COMPONENTS], calibs[role], res)
        save_mask_png(os.path.join(eval_dir, f"gt_mask_{role}.png"),
                      gt_masks[role], res, res)
    REPORT["ground_truth"] = gt
    log("ground truth measured")

    # ---- pass 2: final reconstruction -----------------------------------
    final_blend = os.path.join(recon_dir, "final.blend")
    if not os.path.exists(final_blend):
        raise SystemExit(f"no final.blend in {recon_dir}")
    bpy.ops.wm.open_mainfile(filepath=final_blend)
    fin = measure_scene(views, calibs, res, fixture, "final")
    REPORT["final"] = fin
    log("final scene measured")

    # ---- D1: per-view silhouette IoU (evaluator-computed) ----------------
    iou_thr = thr["silhouette_iou"]
    all_views_pass = True
    for role in views:
        fmask = union_mask([bpy.data.objects[n] for n in COMPONENTS],
                           calibs[role], res)
        gt_path = os.path.join(eval_dir, f"gt_mask_{role}.png")
        gmask = load_mask_png(gt_path, res, res)
        cmp = sil.compare_silhouettes(gmask, fmask, res, res,
                                      normalized=False)
        save_overlay(os.path.join(eval_dir, f"overlay_{role}.png"),
                     gmask, fmask, res, res)
        t = iou_thr[role]
        ok = cmp["iou"] >= t
        all_views_pass = all_views_pass and ok
        REPORT["views"][role] = {"iou": cmp["iou"], "threshold": t,
                                 "pass": ok,
                                 "missing": cmp["missing_fraction"],
                                 "excess": cmp["excess_fraction"]}
        log(f"view {role}: IoU={cmp['iou']:.4f} (thr {t}) {'PASS' if ok else 'FAIL'}")
    worst = min(v["iou"] for v in REPORT["views"].values())
    worst_ok = worst >= iou_thr["worst_view"]
    REPORT["worst_view"] = {"iou": worst, "threshold": iou_thr["worst_view"],
                            "pass": worst_ok}
    REPORT["checks"]["silhouette_per_view"] = all_views_pass and worst_ok

    # ---- D1: landmark displacement ---------------------------------------
    lm_thr = thr["landmark_max_displacement"]
    lm_ok = True
    for lm in fixture["landmarks"]:
        name = lm["name"]
        d = fin["landmark_displacement"][name]
        dgt = gt["landmark_displacement"][name]
        ok = d <= lm_thr
        lm_ok = lm_ok and ok
        REPORT["landmarks"].append(
            {"name": name, "component": landmark_component(lm),
             "displacement": round(d, 6), "gt_displacement": round(dgt, 6),
             "threshold": lm_thr, "fixture_tolerance": lm["tolerance"],
             "pass": ok})
        log(f"landmark {name}: displacement={d:.4f} (thr {lm_thr}) "
            f"{'PASS' if ok else 'FAIL'}")
    REPORT["checks"]["landmarks"] = lm_ok

    # ---- D1: bbox / center / dimension errors -----------------------------
    bb_thr = thr["bbox_error_per_axis"]
    ct_thr = thr["component_center_error"]
    dim_thr = thr["dimension_error"]
    bb_ok = ct_ok = True
    for name in COMPONENTS:
        gb, fb = gt["bbox"][name], fin["bbox"][name]
        axis_err = [max(abs(gb["min"][i] - fb["min"][i]),
                        abs(gb["max"][i] - fb["max"][i]))
                    for i in range(3)]
        center_err = [abs(gb["center"][i] - fb["center"][i])
                      for i in range(3)]
        bok = all(e <= bb_thr for e in axis_err)
        cok = all(e <= ct_thr for e in center_err)
        bb_ok = bb_ok and bok
        ct_ok = ct_ok and cok
        REPORT["bboxes"].append({"component": name,
                                 "gt": gb, "final": fb,
                                 "axis_error": [round(e, 6)
                                                for e in axis_err],
                                 "pass": bok})
        REPORT["centers"].append({"component": name,
                                  "gt_center": gb["center"],
                                  "final_center": fb["center"],
                                  "error": [round(e, 6) for e in center_err],
                                  "pass": cok})
    REPORT["checks"]["bbox_error_per_axis"] = bb_ok
    REPORT["checks"]["component_center_error"] = ct_ok

    dim_checks = {
        "housing_height": ("Housing", 2, dim_thr["housing_height"]),
        "protrusion_length": ("Protrusion", 0,
                              dim_thr["protrusion_length"]),
    }
    dim_ok = True
    for label, (comp, axis, t) in dim_checks.items():
        err = abs(gt["bbox"][comp]["size"][axis]
                  - fin["bbox"][comp]["size"][axis])
        ok = err <= t
        dim_ok = dim_ok and ok
        REPORT["dimensions"].append(
            {"dimension": label, "component": comp, "axis": axis,
             "gt": round(gt["bbox"][comp]["size"][axis], 6),
             "final": round(fin["bbox"][comp]["size"][axis], 6),
             "error": round(err, 6), "threshold": t, "pass": ok})
    # base extents: x and y both
    for axis, suffix in ((0, "x"), (1, "y")):
        err = abs(gt["bbox"]["BasePlate"]["size"][axis]
                  - fin["bbox"]["BasePlate"]["size"][axis])
        ok = err <= dim_thr["base_extents"]
        dim_ok = dim_ok and ok
        REPORT["dimensions"].append(
            {"dimension": f"base_extents_{suffix}",
             "component": "BasePlate", "axis": axis,
             "gt": round(gt["bbox"]["BasePlate"]["size"][axis], 6),
             "final": round(fin["bbox"]["BasePlate"]["size"][axis], 6),
             "error": round(err, 6), "threshold": dim_thr["base_extents"],
             "pass": ok})
    REPORT["checks"]["dimensions"] = dim_ok

    # ---- D1: topology (independent bmesh) ---------------------------------
    topo_thr = thr["topology"]
    topo_ok = True
    for name in COMPONENTS:
        t = fin["topology"][name]
        g = gt["topology"][name]
        ok = (t["closed_manifold"] == topo_thr["closed_manifold_all_components"]
              and t["components"] == topo_thr["expected_components_per_object"]
              and t["degenerate_faces"] <= topo_thr["degenerate_faces"]
              and t["components"] == g["components"]
              and t["closed_manifold"] == g["closed_manifold"])
        topo_ok = topo_ok and ok
        REPORT["topology"][name] = {"gt": g, "final": t, "pass": ok}
    REPORT["checks"]["topology"] = topo_ok

    # ---- verdict ------------------------------------------------------------
    ok = all(REPORT["checks"].values())
    REPORT["ok"] = bool(ok)
    REPORT["honesty_note"] = (
        "Independent evaluation against hidden ground truth: silhouette "
        "agreement, landmark displacement, bbox/center/dimension errors, "
        "and topology are measured by this evaluator, not by the "
        "reconstruction agent. Geometric acceptance does not establish "
        "visual or artistic quality; those remain human/vision judgment.")
    REPORT["thresholds_source"] = "fixture.json (pre-registered)"

    out = os.path.join(eval_dir, "eval_report.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(REPORT, fh, indent=1)

    # human-readable summary (D4)
    lines = ["M5 INDEPENDENT EVALUATION", "=" * 40]
    for role in views:
        v = REPORT["views"][role]
        lines.append(f"  {role:>6}: IoU {v['iou']:.4f} / thr {v['threshold']}"
                     f"  {'PASS' if v['pass'] else 'FAIL'}")
    lines.append(f"  worst : IoU {worst:.4f} / thr "
                 f"{iou_thr['worst_view']}  "
                 f"{'PASS' if worst_ok else 'FAIL'}")
    for lm in REPORT["landmarks"]:
        lines.append(f"  landmark {lm['name']}: {lm['displacement']:.4f} "
                     f"/ {lm['threshold']}  "
                     f"{'PASS' if lm['pass'] else 'FAIL'}")
    for d in REPORT["dimensions"]:
        lines.append(f"  dim {d['dimension']}: err {d['error']:.4f} "
                     f"/ {d['threshold']}  {'PASS' if d['pass'] else 'FAIL'}")
    lines.append(f"  topology: {'PASS' if topo_ok else 'FAIL'}")
    lines.append(f"RESULT: {'PASSED' if ok else 'FAILED'}")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(eval_dir, "eval_summary.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(summary + "\n")
    print(f"\nreport: {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        print("EVALUATION CRASHED")
        sys.exit(2)