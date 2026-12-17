"""Milestone-3 demonstration: reference-driven modeling with measured
improvement on a deliberately imperfect starting mesh.

Target: an asymmetric stepped "L-prism" block (distinct from the head-base
demo). The ground truth is built through the registry (mesh.loft), then
registered as *known orthographic references* rendered with an exactly
known calibration. A candidate mesh is built with one deliberate defect
(post top too low). The demo then:

  1. registers + calibrates front/left references (and one deliberately
     mis-scaled reference whose conflict must be detected);
  2. defines user + measured landmarks and mandatory constraints;
  3. measures initial silhouette IoU and landmark violations;
  4. applies a bounded correction (extrude the post top by the measured
     deficit), re-measures, and requires *measured improvement*;
  5. applies a constraint-violating correction, detects it, and rolls the
     scene back to the accepted checkpoint;
  6. verifies topology constraints still hold;
  7. saves wireframe-over-solid, landmark-marked, and silhouette-difference
     images;
  8. writes a machine-readable report separating geometric correctness,
     projection correctness, visual similarity, and (unclaimed) likeness.

Exit code is nonzero if any invariant fails. Measured improvement — not
mere operation execution — is the acceptance bar.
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
from blender_artisan.core.project import ProjectState  # noqa: E402

_argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = _argv[0] if _argv else os.path.join(
    "/tmp", f"artisan_ref_demo.{time.strftime('%Y%m%d_%H%M%S')}")

RES = 256
REPORT = {"out_dir": OUT_DIR, "invariants": [], "steps": [],
          "blender": bpy.app.version_string}

t0 = time.monotonic()


def log(msg):
    print(f"[{time.monotonic() - t0:6.2f}s] {msg}", flush=True)


def step(name, ok, **data):
    entry = {"step": name, "ok": bool(ok), **data}
    REPORT["steps"].append(entry)
    print(f"    {'OK ' if ok else 'ERR'} {name} {data if data else ''}")
    return ok


def invariant(desc, held, **data):
    REPORT["invariants"].append({"invariant": desc, "held": bool(held),
                                 **data})
    print(f"    invariant {'HELD' if held else 'BROKEN'}: {desc}")


def ex(ctx, name, params):
    r = ctx.registry.execute(ctx, name, params)
    if not r.ok:
        step(name, False, error=r.error)
        raise RuntimeError(f"{name} failed: {r.error}")
    step(name, True)
    return r.data


# ---------------------------------------------------------------------------
# geometry fixture: asymmetric L-prism profiles (x, z), extruded along y
# ---------------------------------------------------------------------------

def l_profile(post_top_z, base_h=0.5, base_w=2.0, post_w=0.8):
    return [[0.0, 0.0, 0.0], [base_w, 0.0, 0.0], [base_w, 0.0, base_h],
            [post_w, 0.0, base_h], [post_w, 0.0, post_top_z],
            [0.0, 0.0, post_top_z]]


def build(ctx, name, post_top_z):
    p0 = [[x, 0.0, z] for (x, _y, z) in l_profile(post_top_z)]
    p1 = [[x, 1.0, z] for (x, _y, z) in l_profile(post_top_z)]
    return ex(ctx, "mesh.loft", {"profiles": [p0, p1], "name": name,
                                 "cap_start": True, "cap_end": True})


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # start from an empty scene: the factory-startup file ships a default
    # cube/camera/light, and stray objects contaminate silhouettes and
    # visual checks (observed: startup cube rendered alongside targets)
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    project = ProjectState.load(OUT_DIR)
    registry = register_ops.get_registry()
    ctx = BlenderContext(
        scene=SceneService(), render=RenderService(OUT_DIR),
        checkpoints=CheckpointService(project, OUT_DIR),
        project=project, registry=registry, project_dir=OUT_DIR,
        config={})

    # 1. ground truth + imperfect candidate, both through the registry
    build(ctx, "RefTarget", 2.0)
    build(ctx, "Candidate", 1.6)  # deliberate defect: post top 0.4 too low
    target = bpy.data.objects["RefTarget"]
    cand = bpy.data.objects["Candidate"]

    # 2. known orthographic references rendered from the ground truth
    r = ctx.render.render_views("RefTarget", ["ortho_front", "ortho_left"],
                                resolution=RES, orthographic=True,
                                isolate=True)
    if not step("render references", r["visual_ok"]):
        REPORT["ok"] = False
        write_and_exit(2)
    by_view = {e["view"]: e for e in r["renders"]}

    # exact calibration: RenderService ortho_scale = 2*radius*1.15, square
    # image, camera aimed at the bbox center -> image center = center
    corners = [target.matrix_world @ v.co for v in target.data.vertices]
    center = _bbox_center(corners)
    radius = max((c - center).length for c in corners)
    ortho_scale = 2.0 * radius * 1.15
    s = ortho_scale / RES
    AXES = {"front": ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
            "left": ((0.0, -1.0, 0.0), (0.0, 0.0, -1.0))}
    for role, view in (("front", "ortho_front"), ("left", "ortho_left")):
        u, d = AXES[role]
        origin = [center[i] - u[i] * (RES * s / 2.0) - d[i] * (RES * s / 2.0)
                  for i in range(3)]
        calib = {"projection": "orthographic", "u_axis": list(u),
                 "d_axis": list(d), "origin_world": origin,
                 "origin_px": [0.0, 0.0], "world_per_pixel": s}
        ex(ctx, "reference.set", {
            "id": f"ref_{role}", "target_name": "Candidate", "role": role,
            "projection": "orthographic",
            "source_path": by_view[view]["path"], "calibration": calib})
    REPORT["calibration"] = {"world_per_pixel": s, "ortho_scale": ortho_scale,
                             "center": list(center)}

    # 3. deliberately mis-scaled reference: conflict must be detected
    ex(ctx, "reference.set", {
        "id": "ref_bad", "target_name": "Candidate", "role": "front",
        "projection": "orthographic",
        "source_path": by_view["ortho_front"]["path"],
        "calibration": {"projection": "orthographic",
                        "u_axis": [1.0, 0.0, 0.0],
                        "d_axis": [0.0, 0.0, -1.0],
                        "origin_world": [center[0], center[1], center[2]],
                        "origin_px": [0.0, 0.0],
                        "world_per_pixel": s * 2.0}})
    bad = ex(ctx, "reference.calibrate", {
        "id": "ref_bad",
        "dimensions": {"x": 2.0 * radius, "y": 1.0, "z": 2.0 * radius}})
    invariant("mis-scaled reference conflict detected",
              bad["consistency"]["consistent"] is False,
              conflicts=bad["consistency"]["conflicts"])

    # 4. landmarks + mandatory constraints
    ex(ctx, "landmark.set", {
        "name": "post_top_corner", "provenance": "user",
        "world": [0.8, 0.0, 2.0], "tolerance": 0.05,
        "component": "post"})
    ex(ctx, "landmark.set", {
        "name": "base_corner", "provenance": "user",
        "world": [0.0, 0.0, 0.0], "tolerance": 0.05})
    ex(ctx, "landmark.set", {
        "name": "top_z", "provenance": "measured",
        "measure": {"rule": "extremum", "axis": "z", "which": "max",
                    "object": "Candidate"}})
    project.landmark_constraints = [
        {"kind": "alignment", "a": "top_z", "axis": "z", "target": 2.0,
         "tolerance": 0.05, "severity": "mandatory",
         "description": "post top must reach z=2.0"},
        {"kind": "distance", "a": "post_top_corner", "b": "base_corner",
         "target": math.hypot(0.8, 2.0), "tolerance": 0.05,
         "severity": "mandatory"},
    ]
    project.save()

    # 5. initial measurements
    cmp0 = ex(ctx, "silhouette.compare", {
        "reference_id": "ref_front", "object": "Candidate",
        "role": "front", "normalized": False})
    chk0 = ex(ctx, "landmark.check", {"object": "Candidate"})
    invariant("initial landmark check fails (measured discrepancy)",
              chk0["passed"] is False,
              results=chk0["results"], verification=chk0["verification"])
    REPORT["iou_initial"] = cmp0["iou"]
    iou0 = cmp0["iou"]

    # 6. bounded correction loop (explicit stopping conditions)
    max_iters = 2
    iters = 0
    improved = False
    while iters < max_iters:
        iters += 1
        chk = ex(ctx, "landmark.check", {"object": "Candidate"})
        top = next((e for e in chk["results"]
                    if e.get("kind") == "alignment"), None)
        deficit = 2.0 - (top["measured"] if top else 0.0)
        if chk["passed"] and deficit <= 1e-6:
            REPORT["stopping"] = "constraints satisfied"
            break
        if deficit <= 1e-6:
            REPORT["stopping"] = "no dimensional deficit left"
            break
        top_m = top["measured"]
        ex(ctx, "mesh.extrude_faces", {
            "object": "Candidate",
            # box around the post top + upward-normal filter: selects only
            # the top face (wall faces below have horizontal normals)
            "selector": {"kind": "box",
                         "min": [-0.1, -0.1, top_m - 0.3],
                         "max": [0.9, 1.1, top_m + 0.3],
                         "normal_direction": [0.0, 0.0, 1.0],
                         "min_dot": 0.9},
            "distance": deficit, "direction": "custom",
            "vector": [0.0, 0.0, 1.0]})
        cmp1 = ex(ctx, "silhouette.compare", {
            "reference_id": "ref_front", "object": "Candidate",
            "role": "front", "normalized": False})
        if cmp1["iou"] > iou0:
            iou0 = cmp1["iou"]
            improved = True
        REPORT.setdefault("iterations", []).append(
            {"iter": iters, "deficit": deficit, "iou": cmp1["iou"]})
    else:
        REPORT["stopping"] = "iteration cap reached"
    REPORT["improved"] = improved

    chk1 = ex(ctx, "landmark.check", {"object": "Candidate"})
    cmpF = ex(ctx, "silhouette.compare", {
        "reference_id": "ref_front", "object": "Candidate",
        "role": "front", "normalized": False})
    invariant("landmark constraints pass after correction",
              chk1["passed"] is True)
    invariant("silhouette IoU improved after correction",
              cmpF["iou"] > REPORT["iou_initial"] + 1e-6
              and cmpF["iou"] > 0.9,
              iou_before=REPORT["iou_initial"], iou_after=cmpF["iou"])

    # 7. topology constraints still satisfied
    topo = ex(ctx, "mesh.topology", {"object": "Candidate"})
    invariant("candidate closed manifold, single component",
              topo["closed_manifold"] is True and topo["components"] == 1,
              topology={k: topo[k] for k in ("closed_manifold",
                                             "components")})

    # 8. violating correction -> detect -> rollback to accepted checkpoint
    cp = ctx.checkpoints.save("accepted_after_correction")
    ex(ctx, "mesh.transform_region", {
        "object": "Candidate",
        "selector": {"kind": "box", "min": [-5, -5, -5], "max": [5, 5, 5]},
        "mode": "scale", "scale": 1.5, "pivot": [0, 0, 0]})
    chk_bad = ex(ctx, "landmark.check", {"object": "Candidate"})
    invariant("constraint-violating correction detected",
              chk_bad["passed"] is False)
    ctx.checkpoints.restore(cp["id"])
    chk_rest = ex(ctx, "landmark.check", {"object": "Candidate"})
    invariant("rollback restores passing state", chk_rest["passed"] is True)

    # 9. diagnostic images: wireframe-over-solid + landmark markers + diff
    rw = ctx.render.render_views(
        "Candidate", ["ortho_front", "three_quarter"], resolution=RES,
        orthographic=True, wireframe=True, show_landmarks=True,
        isolate=True)
    invariant("wireframe-over-solid render passes visual checks",
              rw["visual_ok"] is True)
    REPORT["images"] = {
        "wireframe_front": rw["renders"][0]["path"],
        "wireframe_three_quarter": rw["renders"][1]["path"],
        "silhouette_diff": cmpF["diff_path"],
    }

    # 10. honesty sections
    REPORT["geometric_correctness"] = {
        "topology": {k: topo[k] for k in ("closed_manifold", "components",
                                          "boundary_edges",
                                          "non_manifold_edges")},
        "landmarks": {"constraints": chk1["results"],
                      "verification": chk1["verification"]},
    }
    REPORT["projection_correctness"] = {
        "calibration_world_per_pixel": s,
        "consistency_conflicts_detected": True,
        "note": "references are synthetic orthographic renders with exact "
                "known calibration; real artwork may not be orthographic",
    }
    REPORT["visual_similarity"] = {
        "iou_initial": REPORT.get("iou_initial"),
        "iou_final": cmpF["iou"],
        "missing_fraction": cmpF["missing_fraction"],
        "excess_fraction": cmpF["excess_fraction"],
        "boundary": cmpF["boundary"],
        "note": cmpF["honesty_note"],
    }
    REPORT["likeness"] = ("NOT claimed: no metric in this report establishes "
                          "artistic likeness or quality")
    REPORT["visual_claim"] = (
        "Mechanical checks only: silhouette IoU, boundary distance, landmark "
        "verification, topology. Visual similarity is measured, not "
        "interpreted; likeness is not assessed at all.")

    ok = not any(f for f in [s for s in REPORT["steps"] if not s["ok"]]) \
        and all(i["held"] for i in REPORT["invariants"]) and improved
    REPORT["ok"] = bool(ok)
    write_and_exit(0 if ok else 1)


def deficit_top_min(deficit):
    return 1.6 - 0.05


def deficit_top_max(deficit):
    return 1.6 + 0.05


def _bbox_center(corners):
    from mathutils import Vector
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return Vector(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                   (min(zs) + max(zs)) / 2))


def write_and_exit(code):
    path = os.path.join(OUT_DIR, "reference_demo_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(REPORT, fh, indent=1)
    n_inv = len(REPORT["invariants"])
    n_held = sum(1 for i in REPORT["invariants"] if i["held"])
    print(f"\nreport: {path}")
    print(f"invariants: {n_held}/{n_inv} held")
    if REPORT.get("visual_similarity"):
        vs = REPORT["visual_similarity"]
        print(f"iou: {vs['iou_initial']} -> {vs['iou_final']}")
    print("REFERENCE DEMO PASSED" if code == 0 else "REFERENCE DEMO FAILED")
    sys.exit(code)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        print("DEMO CRASHED")
        sys.exit(2)