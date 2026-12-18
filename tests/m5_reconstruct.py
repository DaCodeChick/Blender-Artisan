"""M5 deterministic reconstruction benchmark (Gate 1 baseline + Gate 2).

Consumes ONLY the structured measurement fixture (tests/m5_fixture.py output:
references + exact calibrations + measurements + landmarks + constraints +
pre-registered thresholds). The ground-truth blend is never read here.

Workflow (M5 Stage C, bounded):
  1. register the calibrated references, seed classified measurements
     (core.evidence), install landmark constraints;
  2. construct the three components from the structured constraints with
     existing operations only (mesh.loft);
  3. record the INITIAL measurable baseline (per-view union silhouette IoU,
     landmark verification, topology, dimensions) — Gate 1;
  4. run a bounded refinement loop: measure -> largest discrepancy ->
     smallest correction -> checkpoint -> re-evaluate -> keep or restore;
     stop on all-pass / budget / no-improvement / blocking limitation;
  5. report initial vs final measured performance and the operation budget
     actually used — Gate 2 acceptance against the fixture's fixed
     thresholds.

The initial build carries SEEDED deviations (documented below) that stand in
for agent-planning error; they are geometry mistakes, not engine
limitations, and the refinement loop must recover from them using measured
discrepancies only.

Run headlessly:
    blender --background --factory-startup \
        --python tests/m5_reconstruct.py -- <fixture-dir> [out-dir]
or ./tests/run_m5_reconstruct.sh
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

import bpy  # noqa: E402

from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core import evidence as ev  # noqa: E402
from blender_artisan.core.project import ProjectState  # noqa: E402

# seeded deviations (stand-ins for agent-planning error; recovered by the
# refinement loop from measured discrepancies, never hardcoded fixes)
SEED = {
    "housing_top_deficit": 0.12,   # housing built 0.12 too short
    "protrusion_axis_drop": 0.10,  # protrusion axis built 0.10 too low
    "base_offset_error": 0.15,     # base footprint built 0.15 off-center
}

MAX_ITERATIONS = 6
MAX_CORRECTIONS = 12
NO_IMPROVEMENT_STOP = 2

REPORT = {"steps": [], "corrections": [], "iterations": []}
t0 = time.monotonic()
OP_COUNT = {"n": 0}


def log(msg):
    print(f"[{time.monotonic() - t0:6.2f}s] {msg}", flush=True)


def ex(ctx, name, params):
    OP_COUNT["n"] += 1
    r = ctx.registry.execute(ctx, name, params)
    if not r.ok:
        REPORT["steps"].append({"step": name, "ok": False,
                                "error": str(r.error)})
        raise RuntimeError(f"{name} failed: {r.error}")
    return r.data


def rect_ring(hx, hy, z, cx=0.0):
    return [[cx - hx, -hy, z], [cx + hx, -hy, z],
            [cx + hx, hy, z], [cx - hx, hy, z]]


def circle_ring_yz(x, radius, cz, n=24):
    return [[x, radius * math.cos(2 * math.pi * i / n),
             cz + radius * math.sin(2 * math.pi * i / n)]
            for i in range(n)]


def world_bbox(name):
    obj = bpy.data.objects[name]
    corners = [obj.matrix_world @ v.co for v in obj.data.vertices]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return {"min": [min(xs), min(ys), min(zs)],
            "max": [max(xs), max(ys), max(zs)],
            "center": [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                       (min(zs) + max(zs)) / 2],
            "size": [max(xs) - min(xs), max(ys) - min(ys),
                     max(zs) - min(zs)]}


def evaluate(ctx, views, target_label):
    """Per-view union silhouette IoU + landmark verification + topology."""
    out = {"label": target_label, "views": {}, "landmarks": None,
           "topology": {}, "dimensions": {}}
    for role in views:
        cmp = ex(ctx, "silhouette.compare", {
            "reference_id": f"ref_{role}",
            "objects": ["Housing", "Protrusion", "BasePlate"],
            "role": role, "normalized": False})
        out["views"][role] = {"iou": cmp["iou"],
                              "missing": cmp["missing_fraction"],
                              "excess": cmp["excess_fraction"],
                              "worst_regions": cmp["worst_regions"][:2]}
    chk = {"results": [], "verification": [], "passed": True}
    verif_all = []
    for comp in ("Housing", "Protrusion", "BasePlate"):
        c = ex(ctx, "landmark.check", {"object": comp})
        chk["results"].extend(c["results"])
        verif_all.extend(c["verification"])
        if not c["passed"]:
            chk["passed"] = False
    out["landmarks"] = {"passed": chk["passed"],
                        "results": chk["results"],
                        "verification": verif_all}
    for name in ("Housing", "Protrusion", "BasePlate"):
        topo = ex(ctx, "mesh.topology", {"object": name})
        out["topology"][name] = {
            "closed_manifold": topo["closed_manifold"],
            "components": topo["components"],
            "degenerate": topo.get("degenerate_faces", 0),
            "boundary_edges": topo.get("boundary_edges", 0),
        }
        out["dimensions"][name] = world_bbox(name)
    return out


def worst_iou(ev_):
    return min(v["iou"] for v in ev_["views"].values())


def landmark_failures(ev_):
    """Violated landmark verifications across the component checks."""
    return [r for r in (ev_["landmarks"].get("verification") or [])
            if r.get("status") == "violated"]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    fixture_dir = argv[0] if argv else os.environ.get(
        "ARTISAN_M5_FIXTURE", "/tmp/artisan_m5_fixture")
    out_dir = argv[1] if len(argv) > 1 else os.path.join(
        "/tmp", f"artisan_m5_recon.{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)

    fixture = json.load(open(os.path.join(fixture_dir, "fixture.json"),
                             encoding="utf-8"))
    thresholds = fixture["acceptance_thresholds"]
    views = sorted(fixture["references"].keys())

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    project = ProjectState.load(out_dir)
    ctx = BlenderContext(
        scene=SceneService(), render=RenderService(out_dir),
        checkpoints=CheckpointService(project, out_dir),
        project=project, registry=register_ops.get_registry(),
        project_dir=out_dir, config={})

    # -- 1. references, measurements (classified), landmarks, constraints --
    for role, ref in fixture["references"].items():
        ex(ctx, "reference.set", {
            "id": f"ref_{role}", "target_name": "GearboxAssembly",
            "role": role, "projection": "orthographic",
            "source_path": ref["path"], "calibration": ref["calibration"]})
    for m in fixture["measurements"]:
        ev.add_measurement(project, {
            "name": m["name"], "value": m["value"],
            "frame": m.get("frame", "world"),
            "provenance": m["provenance"], "source": m["source"]})
    for lm in fixture["landmarks"]:
        # fixture user_specified/derived values supplied by the task map to
        # the landmark taxonomy's "user" provenance (explicitly supplied,
        # not inferred from imagery)
        ex(ctx, "landmark.set", {
            "name": lm["name"], "provenance": "user",
            "world": lm["world"], "tolerance": lm["tolerance"],
            "component": lm.get("component", "")})
    project.landmark_constraints = list(fixture["constraints"])
    project.save()
    REPORT["evidence_classes"] = ev.classify_summary(project)

    # -- 2. construct from structured constraints (seeded deviations) -----
    h = next(m for m in fixture["measurements"]
             if m["name"] == "housing.top_half_extents")["value"]
    hb = next(m for m in fixture["measurements"]
              if m["name"] == "housing.bottom_half_extents")["value"]
    height = next(m for m in fixture["measurements"]
                  if m["name"] == "housing.height")["value"]
    ex(ctx, "mesh.loft", {
        "name": "Housing",
        "profiles": [rect_ring(hb[0], hb[1], 0.0),
                     rect_ring(h[0], h[1],
                               height - SEED["housing_top_deficit"])],
        "cap_start": True, "cap_end": True})

    pr = next(m for m in fixture["measurements"]
              if m["name"] == "protrusion.radius")["value"]
    plen = next(m for m in fixture["measurements"]
                if m["name"] == "protrusion.length")["value"]
    axis_z = next(m for m in fixture["measurements"]
                  if m["name"] == "protrusion.axis_height")["value"]
    tip_x = next(m for m in fixture["measurements"]
                 if m["name"] == "protrusion.tip_x")["value"]
    start_x = tip_x - plen
    ex(ctx, "mesh.loft", {
        "name": "Protrusion",
        "profiles": [circle_ring_yz(start_x, pr,
                                    axis_z - SEED["protrusion_axis_drop"]),
                     circle_ring_yz(tip_x, pr,
                                    axis_z - SEED["protrusion_axis_drop"])],
        "cap_start": True, "cap_end": True})

    bext = next(m for m in fixture["measurements"]
                if m["name"] == "base.extents")["value"]
    bcx = next(m for m in fixture["measurements"]
               if m["name"] == "base.center_x")["value"]
    ex(ctx, "mesh.loft", {
        "name": "BasePlate",
        "profiles": [rect_ring(bext[0] / 2, bext[1] / 2, -bext[2],
                               bcx + SEED["base_offset_error"]),
                     rect_ring(bext[0] / 2, bext[1] / 2, 0.0,
                               bcx + SEED["base_offset_error"])],
        "cap_start": True, "cap_end": True})
    REPORT["seeded_deviations"] = SEED

    # -- 3. initial measurable baseline (Gate 1) ---------------------------
    initial = evaluate(ctx, views, "initial")
    REPORT["initial"] = initial
    log(f"initial: worst IoU={worst_iou(initial):.4f} "
        f"landmarks_passed={initial['landmarks']['passed']}")

    # -- 4. bounded refinement loop (Stage C) ------------------------------
    def measured_errors():
        """Largest measurable discrepancies, normalized by tolerance."""
        errs = []
        hb = world_bbox("Housing")
        errs.append({"id": "housing_height",
                     "error": height - hb["max"][2],
                     "scale": thresholds["dimension_error"]["housing_height"],
                     "fix": "reloft_housing"})
        pb = world_bbox("Protrusion")
        tip_center_z = pb["center"][2]
        errs.append({"id": "protrusion_axis",
                     "error": axis_z - tip_center_z, "scale": 0.03,
                     "fix": "translate_protrusion_z"})
        errs.append({"id": "protrusion_length",
                     "error": tip_x - pb["max"][0],
                     "scale": thresholds["dimension_error"]
                     ["protrusion_length"],
                     "fix": "extrude_protrusion_tip"})
        bb = world_bbox("BasePlate")
        errs.append({"id": "base_offset",
                     "error": bcx - bb["center"][0],
                     "scale": thresholds["dimension_error"]["base_extents"],
                     "fix": "translate_base_x"})
        errs.sort(key=lambda e: -abs(e["error"]) / max(e["scale"], 1e-9))
        return errs

    def apply_correction(ctx, fix, err):
        if fix == "reloft_housing":
            # M5 planning decision (measured, not assumed): extruding the
            # top cap of a TAPERED loft moves the cap but leaves the tapered
            # side walls, producing a vertical band that deviates from the
            # target taper by ~0.017 world units per side — a residual the
            # probe measured below the pre-registered front-view IoU
            # threshold. For a loft-based component whose target profile is
            # given by the structured measurements, re-lofting is the exact
            # minimal correction toward the measured target.
            old = bpy.data.objects.get("Housing")
            if old is not None:
                bpy.data.objects.remove(old, do_unlink=True)
            ex(ctx, "mesh.loft", {
                "name": "Housing",
                "profiles": [rect_ring(hb[0], hb[1], 0.0),
                             rect_ring(h[0], h[1], height)],
                "cap_start": True, "cap_end": True})
        elif fix == "extrude_housing_top":
            top = world_bbox("Housing")["max"][2]
            ex(ctx, "mesh.extrude_faces", {
                "object": "Housing",
                "selector": {"kind": "box",
                             "min": [-3, -3, top - 0.05],
                             "max": [3, 3, top + 0.05],
                             "normal_direction": [0.0, 0.0, 1.0],
                             "min_dot": 0.9},
                "distance": err, "direction": "custom",
                "vector": [0.0, 0.0, 1.0]})
        elif fix == "translate_protrusion_z":
            ex(ctx, "mesh.transform_region", {
                "object": "Protrusion",
                "selector": {"kind": "box", "min": [-9, -9, -9],
                             "max": [9, 9, 9]},
                "mode": "translate", "vector": [0.0, 0.0, err]})
        elif fix == "extrude_protrusion_tip":
            tip = world_bbox("Protrusion")["max"][0]
            ex(ctx, "mesh.extrude_faces", {
                "object": "Protrusion",
                "selector": {"kind": "box",
                             "min": [tip - 0.05, -9, -9],
                             "max": [tip + 0.05, 9, 9],
                             "normal_direction": [1.0, 0.0, 0.0],
                             "min_dot": 0.9},
                "distance": err, "direction": "custom",
                "vector": [1.0, 0.0, 0.0]})
        elif fix == "translate_base_x":
            ex(ctx, "mesh.transform_region", {
                "object": "BasePlate",
                "selector": {"kind": "box", "min": [-9, -9, -9],
                             "max": [9, 9, 9]},
                "mode": "translate", "vector": [err, 0.0, 0.0]})
        else:  # pragma: no cover — guard against unknown fixes
            raise RuntimeError(f"unknown correction {fix!r}")

    def all_criteria_pass(evaluation):
        ious = thresholds["silhouette_iou"]
        for role, thr in ious.items():
            if role == "worst_view" or role == "note":
                continue
            if evaluation["views"][role]["iou"] < thr:
                return False
        if worst_iou(evaluation) < ious["worst_view"]:
            return False
        if not evaluation["landmarks"]["passed"]:
            return False
        for name, topo in evaluation["topology"].items():
            exp = next(c["expected_topology"] for c in fixture["components"]
                       if c["name"] == name)
            if topo["closed_manifold"] != exp["closed_manifold"]:
                return False
            if topo["components"] != exp["components"]:
                return False
        return True

    iters = 0
    corrections = 0
    stale = 0
    last_worst = worst_iou(initial)
    stopping = "budget exhausted"
    while iters < MAX_ITERATIONS and corrections < MAX_CORRECTIONS:
        iters += 1
        evaluation = evaluate(ctx, views, f"iter_{iters}")
        if all_criteria_pass(evaluation):
            stopping = "all criteria satisfied"
            REPORT["iterations"].append({"iter": iters,
                                         "worst_iou": worst_iou(evaluation),
                                         "stopping": stopping})
            break
        errs = measured_errors()
        significant = [e for e in errs if abs(e["error"]) > 1e-6]
        if not significant:
            stopping = ("no measurable discrepancy remains; the residual "
                        "gap is below measurement resolution")
            REPORT["iterations"].append({"iter": iters,
                                         "worst_iou": worst_iou(evaluation),
                                         "stopping": stopping})
            break
        worst_err = significant[0]
        cp = ctx.checkpoints.save(f"pre_correction_{iters}")
        before = evaluation
        apply_correction(ctx, worst_err["fix"], worst_err["error"])
        corrections += 1
        after = evaluate(ctx, views, f"iter_{iters}_post")
        # keep criterion: worst-view IoU must not regress and landmark
        # failures must not increase (a correction may fix one landmark
        # while another, unrelated one is still failing)
        fails_before = len(landmark_failures(before))
        fails_after = len(landmark_failures(after))
        improved = (worst_iou(after) >= worst_iou(before) - 1e-6
                    and fails_after <= fails_before)
        if all_criteria_pass(after):
            improved = True
        if improved:
            stale = 0
            last_worst = worst_iou(after)
            REPORT["corrections"].append(
                {"iter": iters, "fix": worst_err["fix"],
                 "error": round(worst_err["error"], 5),
                 "kept": True, "worst_iou": round(worst_iou(after), 5)})
            log(f"iter {iters}: kept {worst_err['fix']} "
                f"(err={worst_err['error']:.4f}) worst_iou="
                f"{worst_iou(after):.4f}")
        else:
            ctx.checkpoints.restore(cp["id"])
            stale += 1
            REPORT["corrections"].append(
                {"iter": iters, "fix": worst_err["fix"],
                 "error": round(worst_err["error"], 5),
                 "kept": False, "worst_iou": round(worst_iou(after), 5)})
            log(f"iter {iters}: REVERTED {worst_err['fix']}")
            if stale >= NO_IMPROVEMENT_STOP:
                stopping = "corrections ceased producing improvement"
                break
        if all_criteria_pass(after):
            stopping = "all criteria satisfied"
            break
    else:
        stopping = "iteration/operation budget exhausted"
    REPORT["stopping"] = stopping

    # -- 5. final evaluation + acceptance (Gate 2) --------------------------
    final = evaluate(ctx, views, "final")
    REPORT["final"] = final
    REPORT["operations_used"] = OP_COUNT["n"]
    REPORT["iterations_run"] = iters
    REPORT["corrections_run"] = corrections

    ious = thresholds["silhouette_iou"]
    acceptance = {
        "silhouette_per_view": {
            role: {"iou": final["views"][role]["iou"], "threshold": thr,
                   "pass": final["views"][role]["iou"] >= thr}
            for role, thr in ious.items()
            if role not in ("worst_view", "note")},
        "worst_view": {"iou": worst_iou(final),
                       "threshold": ious["worst_view"],
                       "pass": worst_iou(final) >= ious["worst_view"]},
        "landmarks": {"passed": final["landmarks"]["passed"],
                      "threshold":
                          thresholds["landmark_max_displacement"]},
        "topology": {name: final["topology"][name]
                     for name in final["topology"]},
    }
    topology_ok = all(
        t["closed_manifold"] and t["components"] == 1
        and t["degenerate"] == 0
        for t in final["topology"].values())
    acceptance["topology_pass"] = topology_ok
    REPORT["acceptance"] = acceptance

    ok = (all(v["pass"] for v in acceptance["silhouette_per_view"].values())
          and acceptance["worst_view"]["pass"]
          and acceptance["landmarks"]["passed"]
          and topology_ok
          and stopping in ("all criteria satisfied",))
    REPORT["ok"] = bool(ok)
    REPORT["geometric_vs_visual_note"] = (
        "Silhouette IoU measures projection agreement of the actual mesh; "
        "it is necessary but not sufficient evidence of 3D correctness. "
        "Landmark verification, component dimensions, and topology "
        "invariants are checked independently. Visual/artistic quality is "
        "not assessed.")

    out = os.path.join(out_dir, "reconstruction_report.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(REPORT, fh, indent=1)
    # persist the final scene for the independent evaluator (Stage D)
    final_blend = os.path.join(out_dir, "final.blend")
    bpy.ops.wm.save_as_mainfile(filepath=final_blend, copy=True)
    REPORT["final_blend"] = final_blend
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(REPORT, fh, indent=1)
    print(f"\nreport: {out}")
    print(f"initial worst IoU: {worst_iou(initial):.4f} -> final: "
          f"{worst_iou(final):.4f}")
    print(f"iterations: {iters}, corrections: {corrections}, "
          f"ops: {OP_COUNT['n']}, stopping: {stopping}")
    print("M5 RECONSTRUCTION", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        print("RECONSTRUCTION CRASHED")
        sys.exit(2)