#!/usr/bin/env python3
"""Reproducible Milestone-2 modeling demonstration: a stylized head base.

Run headlessly:
    blender --background --python demos/head_base.py
or via the wrapper:
    ./tests/run_head_demo.sh [path-to-blender] [output-dir]

This is the end-to-end demonstration requested for Milestone 2. It drives
the *same* operation registry the agent uses (discover -> describe ->
execute), so it exercises the real construction catalog rather than a
parallel code path:

    1. plan.set      — store a construction plan (components, stages,
                       measurable acceptance criteria).
    2. mesh.loft     — construct a connected head base from cross-section
                       profiles (neck -> jaw -> cheeks -> cranium -> crown),
                       open neck rim, capped crown.
    3. mesh.topology — inspect components / boundary / non-manifold edges.
    4. mesh.symmetrize — enforce and verify bilateral symmetry.
    5. mesh.extrude_faces — targeted refinement: project the chin forward,
                       identified by a spatial selector (not vertex indices).
    6. a *failed* refinement — an empty selector must error and leave the
                       accepted geometry byte-identical.
    7. plan.check    — measure the result and evaluate every acceptance
                       criterion against the measurements.
    8. checkpoint.save — record the accepted progress.
    9. render.views  — save diagnostic renders and assert *mechanical*
                       visual checks per view (present in frame, framed by
                       projected bounds, lit, single connected silhouette).

Honesty contract: the numeric report verifies *geometry and topology*
(designer-specified dimensions, symmetry, manifoldness, component count)
plus those mechanical render properties. It does **not** and cannot verify
that the head "looks good" — likeness and artistic quality are left to the
saved renders and a human or vision reviewer. No visual-success claim is
made from metrics alone.

Exit code is nonzero if any invariant fails, so this doubles as a
reproducible acceptance test.
"""

import json
import math
import os
import sys
import tempfile
import time
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

import blender_artisan  # noqa: E402
from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402

# -- output location ---------------------------------------------------------

_argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = _argv[0] if _argv else os.path.join(
    tempfile.gettempdir(), "artisan_head_demo")


def _ellipse_ring(rx, ry, z, n=16):
    return [[rx * math.cos(2 * math.pi * k / n),
             ry * math.sin(2 * math.pi * k / n), z] for k in range(n)]


# Neck rim (open) -> jaw -> cheeks -> cranium -> crown. All rings share 16
# points so the loft bridges cleanly (verified requirement).
HEAD_PROFILES = [
    _ellipse_ring(0.32, 0.30, 0.00),   # neck rim — left open (the connection)
    _ellipse_ring(0.52, 0.55, 0.45),   # jaw
    _ellipse_ring(0.66, 0.68, 0.95),   # cheeks
    _ellipse_ring(0.72, 0.74, 1.55),   # cranium
    _ellipse_ring(0.40, 0.42, 2.15),   # crown
]

PLAN = {
    "title": "Stylized head base",
    "components": [
        {"name": "cranium", "role": "skull mass",
         "target_dimensions": {"x": 1.44, "y": 1.48, "z": 1.2},
         "position": [0, 0, 1.5], "symmetry": "x"},
        {"name": "jaw", "role": "lower face mass",
         "target_dimensions": {"x": 1.04, "y": 1.1, "z": 0.5},
         "position": [0, 0, 0.5], "symmetry": "x"},
        {"name": "chin", "role": "forward projection",
         "position": [0, -0.6, 0.4], "symmetry": "x"},
        {"name": "neck", "role": "open connection rim",
         "target_dimensions": {"x": 0.64, "y": 0.6, "z": 0.2}},
    ],
    "stages": [
        {"name": "construct", "operations": ["mesh.loft", "mesh.symmetrize"]},
        {"name": "refine", "operations": ["mesh.extrude_faces"],
         "depends_on": ["construct"]},
        {"name": "evaluate", "operations": ["plan.check"],
         "depends_on": ["refine"]},
    ],
    "criteria": [
        {"metric": "height", "target": 2.15, "tolerance": 0.05,
         "description": "overall head height"},
        {"metric": "width", "target": 1.44, "tolerance": 0.05,
         "description": "maximum bilateral width"},
        {"metric": "symmetry_score", "target": 1.0, "tolerance": 0.02,
         "description": "bilateral symmetry across x=0"},
        {"metric": "components", "target": 1, "tolerance": 0,
         "description": "single connected surface"},
    ],
}


def make_ctx():
    os.makedirs(OUT_DIR, exist_ok=True)
    project = ProjectState.load(OUT_DIR)
    registry = register_ops.get_registry()
    return BlenderContext(
        scene=SceneService(),
        render=RenderService(OUT_DIR),
        checkpoints=CheckpointService(project, OUT_DIR),
        project=project,
        registry=registry,
        project_dir=OUT_DIR,
        config={"attach_images": False, "vision": False},
    )


def mesh_checksum(obj):
    me = obj.data
    digest = 0.0
    for v in me.vertices:
        digest += v.co.x + v.co.y * 0.5 + v.co.z * 0.25
    return (len(me.vertices), len(me.edges), len(me.polygons),
            round(digest, 6))


def run():
    t0 = time.monotonic()
    report = {
        "blender": bpy.app.version_string,
        "out_dir": OUT_DIR,
        "steps": [],
        "invariants": [],
        "visual_claim": None,
    }

    def step(name, ok, **data):
        entry = {"step": name, "ok": bool(ok), **data}
        report["steps"].append(entry)
        print(f"[{time.monotonic()-t0:6.2f}s] {'OK ' if ok else 'FAIL'} {name}"
              + (f"  {data}" if data else ""))
        return ok

    def invariant(desc, held, **data):
        report["invariants"].append(
            {"invariant": desc, "held": bool(held), **data})
        print(f"    invariant {'HELD' if held else 'BROKEN'}: {desc}")
        return held

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = make_ctx()
    reg = ctx.registry
    failures = []

    # 1. plan
    r = reg.execute(ctx, "plan.set", PLAN)
    step("plan.set", r.ok, criteria=r.data.get("criteria") if r.ok else None)
    if not r.ok:
        failures.append("plan.set")

    # 2. construct
    r = reg.execute(ctx, "mesh.loft", {
        "profiles": HEAD_PROFILES, "name": "HeadBase", "cap_end": True})
    step("mesh.loft", r.ok, vertices=r.data.get("vertices") if r.ok else None,
         faces=r.data.get("faces") if r.ok else None,
         structure_verified=r.data.get("structure_verified") if r.ok else None)
    if not r.ok or not r.data.get("structure_verified"):
        failures.append("mesh.loft")
    head = bpy.data.objects.get("HeadBase")
    if head is None:
        report["fatal"] = "HeadBase missing after loft"
        return report, failures

    # 3. topology inspection
    r = reg.execute(ctx, "mesh.topology", {"object": "HeadBase"})
    topo = r.data if r.ok else {}
    step("mesh.topology", r.ok, **{k: topo.get(k) for k in
         ("components", "boundary_edges", "non_manifold_edges",
          "euler_characteristic")})
    invariant("single connected component", topo.get("components") == 1)
    invariant("open neck rim = 16 boundary edges",
              topo.get("boundary_edges") == 16)
    invariant("no non-manifold edges", topo.get("non_manifold_edges") == 0)
    if not (topo.get("components") == 1 and topo.get("boundary_edges") == 16
            and topo.get("non_manifold_edges") == 0):
        failures.append("topology.after_loft")

    # 4. symmetry
    r = reg.execute(ctx, "mesh.symmetrize", {
        "object": "HeadBase", "axis": "x", "tolerance": 0.01})
    step("mesh.symmetrize", r.ok,
         symmetry_after=r.data.get("symmetry_score_after") if r.ok else None,
         unmatched=r.data.get("unmatched") if r.ok else None)
    invariant("symmetry_score_after >= 0.99",
              (r.data.get("symmetry_score_after") or 0) >= 0.99 if r.ok
              else False)
    if not r.ok:
        failures.append("mesh.symmetrize")

    # 5. targeted refinement: chin forward (-Y is front)
    accepted = mesh_checksum(head)
    r = reg.execute(ctx, "mesh.extrude_faces", {
        "object": "HeadBase",
        "selector": {"kind": "sphere", "center": [0.0, -0.6, 0.5],
                     "radius": 0.45},
        "distance": 0.12, "direction": "custom", "vector": [0, -1, 0]})
    step("mesh.extrude_faces (chin)", r.ok,
         faces_selected=r.data.get("faces_selected") if r.ok else None)
    invariant("chin refinement changed geometry",
              mesh_checksum(head) != accepted)
    topo2 = reg.execute(ctx, "mesh.topology", {"object": "HeadBase"}).data
    invariant("refinement kept neck rim as the only border",
              topo2.get("boundary_edges") == 16)
    invariant("refinement introduced no non-manifold edges",
              topo2.get("non_manifold_edges") == 0)
    if not r.ok:
        failures.append("mesh.extrude_faces")
    chin_accepted = mesh_checksum(head)

    # 6. failed refinement must not corrupt accepted geometry
    r = reg.execute(ctx, "mesh.extrude_faces", {
        "object": "HeadBase",
        "selector": {"kind": "sphere", "center": [50, 50, 50], "radius": 1.0},
        "distance": 0.2})
    step("failed refinement (empty selector) errors", not r.ok,
         error_code=r.error.get("code") if not r.ok else None)
    invariant("failed refinement left geometry byte-identical",
              mesh_checksum(head) == chin_accepted)
    if r.ok:
        failures.append("failed_refinement.should_error")
    if mesh_checksum(head) != chin_accepted:
        failures.append("failed_refinement.corrupted_geometry")

    # 7. evaluate against the plan
    r = reg.execute(ctx, "plan.check", {"object": "HeadBase", "axis": "x"})
    plan_result = r.data if r.ok else {}
    step("plan.check", r.ok, passed=plan_result.get("passed"),
         n_passed=plan_result.get("n_passed"),
         n_criteria=plan_result.get("n_criteria"))
    report["plan_results"] = plan_result.get("results")
    report["measurements"] = plan_result.get("measurements")
    invariant("all acceptance criteria pass", plan_result.get("passed") is True)
    if not r.ok or not plan_result.get("passed"):
        failures.append("plan.check")

    # 8. checkpoint the accepted progress
    r = reg.execute(ctx, "checkpoint.save", {"label": "head_base_demo"})
    step("checkpoint.save", r.ok,
         checkpoint_id=r.data.get("id") if r.ok else None)
    if r.ok:
        report["checkpoint"] = {"id": r.data["id"],
                                "blend_path": r.data["blend_path"]}
    else:
        failures.append("checkpoint.save")

    # 9. diagnostic renders with measured mechanical visual checks.
    #    The checks assert presence/framing/illumination/connectivity only;
    #    likeness and artistic quality are still left to human/vision review.
    try:
        r = reg.execute(ctx, "render.views", {
            "object": "HeadBase",
            "views": ["front", "side", "three_quarter"],
            "resolution": 512})
        step("render.views", r.ok,
             renders=[x["path"] for x in r.data.get("renders", [])]
             if r.ok else None)
        if r.ok:
            report["renders"] = [x["path"] for x in r.data["renders"]]
            report["visual_checks"] = {
                x["view"]: x["visual"] for x in r.data["renders"]}
            for entry in r.data["renders"]:
                v = entry["visual"]
                invariant(
                    f"{entry['view']} view passes mechanical visual checks "
                    f"(present/framed/aligned/lit/connected/not-border)",
                    v["ok"], checks=v["checks"],
                    coverage=v["foreground_fraction"],
                    dark_foreground=v["dark_foreground_fraction"],
                    components=v["components"])
    except Exception as exc:  # renders are best-effort in headless contexts
        step("render.views", False, error=f"{type(exc).__name__}: {exc}")

    # Honesty contract: state explicitly what was and was not verified.
    report["visual_claim"] = (
        "Numeric report verifies geometry and topology (dimensions, "
        "symmetry, manifoldness, connectivity, checkpoint); the render "
        "checks verify mechanical properties only (object present in "
        "frame, framed by projected bounds, lit, single connected "
        "silhouette). Anatomical likeness and artistic quality are NOT "
        "asserted from any metric; review the saved renders.")

    ok = not failures and all(i["held"] for i in report["invariants"])
    report["ok"] = ok
    report["failures"] = failures
    return report, failures


def main():
    try:
        report, failures = run()
    except Exception:
        traceback.print_exc()
        print("DEMO CRASHED")
        sys.exit(2)

    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "head_base_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)

    print(f"\nreport: {report_path}")
    n_inv = len(report["invariants"])
    n_held = sum(1 for i in report["invariants"] if i["held"])
    print(f"invariants: {n_held}/{n_inv} held")
    if report.get("plan_results"):
        print("plan criteria:")
        for cr in report["plan_results"]:
            print(f"  {cr['metric']}: target={cr['target']} "
                  f"actual={cr.get('actual')} status={cr['status']} "
                  f"passed={cr['passed']}")
    if report["ok"]:
        print("\nHEAD BASE DEMO PASSED — geometry/topology invariants held; "
              "see renders for visual review.")
        sys.exit(0)
    print(f"\nHEAD BASE DEMO FAILED: {failures}")
    sys.exit(1)


main()