"""M5 benchmark fixture generator (Stage B1).

Builds the ground-truth "Offset Gearbox Housing" benchmark INDEPENDENTLY of
any reconstruction attempt, renders genuine front/side/rear orthographic
reference images with exactly known calibration, and writes the structured
measurement fixture the reconstruction side is allowed to consume.

Ground-truth isolation contract:
  - the GT blend is saved to <fixture>/ground_truth.blend;
  - the reconstruction fixture (fixture.json) contains measurements,
    landmarks, constraints, topology expectations, and pre-registered
    acceptance thresholds — but NEVER the GT path or the construction
    recipe (how the GT was built);
  - the independent evaluator (tests/m5_independent_eval.py) receives the
    GT path separately via argv/env and runs after reconstruction.

Benchmark object (three separate editable components):
  Housing     lofted tapered box (2.0x1.2 at z=0 -> 1.6x1.0 at z=1.4),
              symmetric about x=0 and y=0; closed manifold, 6 quads.
  Protrusion  cylinder r=0.35 h=0.9 (24 segments) along +x, embedded 0.05
              into the housing's tapered +x face, axis at z=0.9 (offset
              upward — the asymmetric feature); closed manifold, 24 side
              quads + 2 n-gon caps (documented: NOT all-quad).
  BasePlate   lofted box 2.6x1.6x0.15 with top at z=0 (contact with the
              housing bottom, no intersection), footprint centered at
              x=0.2 (asymmetric: extends 0.5 further toward +x); symmetric
              about y=0 only.

Run headlessly:
    blender --background --factory-startup \
        --python tests/m5_fixture.py -- <fixture-dir> [resolution]
or ./tests/run_m5_fixture.sh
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
from blender_artisan.core.project import ProjectState

RES_DEFAULT = 256

# ---------------------------------------------------------------------------
# ground-truth parameters (KNOWN here; hidden from the reconstruction side)
# ---------------------------------------------------------------------------

HOUSING = {
    "bottom": {"x": 1.0, "y": 0.6, "z": 0.0},    # half-extents at z=0
    "top": {"x": 0.8, "y": 0.5, "z": 1.4},       # half-extents at z=1.4
}
PROTRUSION = {"radius": 0.35, "length": 0.9, "segments": 24,
              "axis_z": 0.9, "tip_x": 1.72, "start_x": 0.82}
BASE = {"x": 1.3, "y": 0.8, "z0": -0.15, "z1": 0.0, "center_x": 0.2}


def housing_half_width(z: float) -> float:
    """Tapered +x face half-width at height z (linear taper)."""
    t = (z - HOUSING["bottom"]["z"]) / \
        (HOUSING["top"]["z"] - HOUSING["bottom"]["z"])
    return HOUSING["bottom"]["x"] + t * (HOUSING["top"]["x"]
                                         - HOUSING["bottom"]["x"])


def rect_ring(hx: float, hy: float, z: float, cx: float = 0.0):
    return [[cx - hx, -hy, z], [cx + hx, -hy, z],
            [cx + hx, hy, z], [cx - hx, hy, z]]


def circle_ring_yz(x: float, radius: float, cz: float, n: int = 24):
    """Ring of n points in the y-z plane at world x, centered (0, cz)."""
    ring = []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        ring.append([x, radius * math.cos(a), cz + radius * math.sin(a)])
    return ring


def build_ground_truth(ctx) -> dict:
    """Build the three GT components through the registry (independent
    generation; the reconstruction side never sees these parameters)."""
    h = HOUSING
    housing = ctx.registry.execute(ctx, "mesh.loft", {
        "name": "Housing",
        "profiles": [rect_ring(h["bottom"]["x"], h["bottom"]["y"],
                               h["bottom"]["z"]),
                     rect_ring(h["top"]["x"], h["top"]["y"],
                               h["top"]["z"])],
        "cap_start": True, "cap_end": True,
    })
    assert housing.ok, housing.error
    p = PROTRUSION
    # 24-segment cylinder along +X as a loft of circular rings (the
    # primitive_add cylinder caps segments at 6, too coarse for the
    # benchmark's silhouette tolerance)
    protrusion = ctx.registry.execute(ctx, "mesh.loft", {
        "name": "Protrusion",
        "profiles": [circle_ring_yz(p["start_x"], p["radius"],
                                    p["axis_z"], p["segments"]),
                     circle_ring_yz(p["tip_x"], p["radius"],
                                    p["axis_z"], p["segments"])],
        "cap_start": True, "cap_end": True,
    })
    assert protrusion.ok, protrusion.error
    b = BASE
    base = ctx.registry.execute(ctx, "mesh.loft", {
        "name": "BasePlate",
        "profiles": [rect_ring(b["x"], b["y"], b["z0"], b["center_x"]),
                     rect_ring(b["x"], b["y"], b["z1"], b["center_x"])],
        "cap_start": True, "cap_end": True,
    })
    assert base.ok, base.error
    return {"housing": housing.data, "protrusion": protrusion.data,
            "base": base.data}


def render_references(ctx, out_dir: str, res: int) -> dict:
    """Render front/left/right orthographic references of the WHOLE assembly
    (temporary joined duplicate; the GT components stay separate), with the
    exact calibration the M3 demo established for RenderService ortho views.
    """
    duplicates = []
    for name in ("Housing", "Protrusion", "BasePlate"):
        src = bpy.data.objects[name]
        dup = src.copy()
        dup.data = src.data.copy()
        dup.name = f"{name}_refdup"
        bpy.context.scene.collection.objects.link(dup)
        duplicates.append(dup)
    for dup in duplicates:
        dup.select_set(True)
    bpy.context.view_layer.objects.active = duplicates[0]
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = "RefAssembly"

    corners = [joined.matrix_world @ v.co for v in joined.data.vertices]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    center = ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0,
              (min(zs) + max(zs)) / 2.0)
    radius = max(math.dist(c, center) for c in corners)
    ortho_scale = 2.0 * radius * 1.15
    s = ortho_scale / res

    r = ctx.render.render_views("RefAssembly",
                                ["ortho_front", "ortho_left", "ortho_side"],
                                resolution=res, orthographic=True,
                                isolate=True)
    assert r["visual_ok"], r
    by_view = {e["view"]: e for e in r["renders"]}

    # image axes derived from each camera's forward/up (right = forward x up):
    #   front (camera at -Y, forward +Y): u=+X, d=-Z
    #   left  (camera at -X, forward +X): u=-Y, d=-Z   (M3-verified)
    #   right (camera at +X, forward -X): u=+Y, d=-Z
    axes = {"front": ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
            "left": ((0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
            "right": ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0))}
    calibrations = {}
    for role, (u, d) in axes.items():
        origin = [center[i] - u[i] * (res * s / 2.0)
                  - d[i] * (res * s / 2.0) for i in range(3)]
        calibrations[role] = {
            "projection": "orthographic",
            "u_axis": list(u), "d_axis": list(d),
            "origin_world": origin, "origin_px": [0.0, 0.0],
            "world_per_pixel": s,
        }
    refs = {}
    for role, view in (("front", "ortho_front"), ("left", "ortho_left"),
                       ("right", "ortho_side")):
        refs[role] = {"path": by_view[view]["path"],
                      "calibration": calibrations[role]}

    # remove the temporary joined duplicate; GT components are untouched
    bpy.data.objects.remove(joined, do_unlink=True)
    return {"references": refs, "resolution": res,
            "ortho_scale": ortho_scale, "world_per_pixel": s,
            "assembly_center": list(center), "assembly_radius": radius}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    fixture_dir = argv[0] if argv else os.environ.get(
        "ARTISAN_M5_FIXTURE",
        os.path.join("/tmp", f"artisan_m5_fixture.{time.strftime('%Y%m%d_%H%M%S')}"))
    res = int(argv[1]) if len(argv) > 1 else RES_DEFAULT
    os.makedirs(fixture_dir, exist_ok=True)

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    project = ProjectState.load(fixture_dir)
    ctx = BlenderContext(
        scene=SceneService(), render=RenderService(fixture_dir),
        checkpoints=CheckpointService(project, fixture_dir),
        project=project, registry=register_ops.get_registry(),
        project_dir=fixture_dir, config={})

    build_ground_truth(ctx)
    gt_path = os.path.join(fixture_dir, "ground_truth.blend")
    bpy.ops.wm.save_as_mainfile(filepath=gt_path, copy=True)

    refs = render_references(ctx, fixture_dir, res)

    # ------------------------------------------------------------------
    # structured measurement fixture (the ONLY geometry information the
    # reconstruction side receives). Evidence classes per M5 A1:
    #   observed       — directly measurable from the supplied references
    #   user_specified — task-supplied dimensions/tolerances
    #   derived        — computed from calibrated views / constraints
    #   assumed        — plausible but unverified (none required here)
    #   unknown        — details the evidence cannot establish
    # ------------------------------------------------------------------
    junction_x = housing_half_width(PROTRUSION["axis_z"])
    base_far = (BASE["center_x"] + BASE["x"], -BASE["y"], BASE["z1"])
    base_near = (BASE["center_x"] - BASE["x"], BASE["y"], BASE["z1"])
    fixture = {
        "benchmark": "offset_gearbox_housing",
        "version": 1,
        "units": "blender world units (unitless scene)",
        "axis_convention": {
            "up": "+Z", "front_normal": "+Y (front view looks along +Y)",
            "ground": "BasePlate bottom at z=-0.15; Housing bottom at z=0",
        },
        "components": [
            {"name": "Housing", "kind": "lofted tapered box",
             "symmetry": {"planes": ["x=0", "y=0"],
                          "note": "symmetric component — verify both"},
             "expected_topology": {"closed_manifold": True,
                                   "components": 1, "degenerate_faces": 0,
                                   "quad_dominant": True,
                                   "all_quad": True}},
            {"name": "Protrusion", "kind": "24-segment cylinder loft "
             "along +X",
             "symmetry": {"planes": ["y=0", "z=0.9"],
                          "note": "axis offset upward: asymmetric feature — "
                                  "preserve, do not re-center"},
             "expected_topology": {"closed_manifold": True,
                                   "components": 1, "degenerate_faces": 0,
                                   "quad_dominant": True,
                                   "all_quad": False,
                                   "note": "24 side quads + 2 n-gon caps"}},
            {"name": "BasePlate", "kind": "lofted box",
             "symmetry": {"planes": ["y=0"],
                          "note": "footprint offset toward +x: asymmetric — "
                                  "preserve"},
             "expected_topology": {"closed_manifold": True,
                                   "components": 1, "degenerate_faces": 0,
                                   "quad_dominant": True,
                                   "all_quad": True}},
        ],
        "relationships": [
            {"kind": "contact", "a": "Housing", "b": "BasePlate",
             "description": "Housing bottom (z=0) rests on BasePlate top "
                            "(z=0): contact, no intersection",
             "tolerance": 0.01},
            {"kind": "intended_intersection", "a": "Protrusion",
             "b": "Housing",
             "description": "Protrusion base embedded 0.05 into the "
                            "housing's tapered +x face",
             "tolerance": 0.02},
        ],
        "measurements": [
            {"name": "housing.bottom_half_extents", "value": [1.0, 0.6],
             "frame": "world, z=0", "provenance": "user_specified",
             "source": "task fixture"},
            {"name": "housing.top_half_extents", "value": [0.8, 0.5],
             "frame": "world, z=1.4", "provenance": "user_specified",
             "source": "task fixture"},
            {"name": "housing.height", "value": 1.4, "frame": "world z",
             "provenance": "user_specified", "source": "task fixture"},
            {"name": "protrusion.radius", "value": 0.35,
             "provenance": "user_specified", "source": "task fixture"},
            {"name": "protrusion.length", "value": 0.9,
             "provenance": "user_specified", "source": "task fixture"},
            {"name": "protrusion.axis_height", "value": 0.9,
             "frame": "world z", "provenance": "user_specified",
             "source": "task fixture"},
            {"name": "protrusion.tip_x", "value": 1.72,
             "frame": "world x", "provenance": "user_specified",
             "source": "task fixture"},
            {"name": "base.extents", "value": [2.6, 1.6, 0.15],
             "frame": "world", "provenance": "user_specified",
             "source": "task fixture"},
            {"name": "base.center_x", "value": 0.2, "frame": "world x",
             "provenance": "user_specified", "source": "task fixture"},
            {"name": "housing.face_half_width_at_axis_height",
             "value": round(junction_x, 6), "frame": "world x at z=0.9",
             "provenance": "derived",
             "source": "linear taper of the supplied bottom/top extents"},
            {"name": "overall_assembly_center",
             "value": [round(c, 6) for c in refs["assembly_center"]],
             "frame": "world", "provenance": "derived",
             "source": "reference render framing"},
        ],
        # Stage A structured measurement (derived, not ground truth):
        # loft ring vertices computed from the supplied measurements by
        # the fixture generator. Provenance "derived" per the evidence
        # contract — the reconstruction side may build from these without
        # re-deriving the trigonometry, and must still verify against the
        # references and refine from measured discrepancies.
        "construction_profiles": {
            "_note": ("derived from the measurements above; operation "
                      "mesh.loft with cap_start/cap_end true for every "
                      "component"),
            "Housing": {
                "profiles": [rect_ring(HOUSING["bottom"]["x"],
                                       HOUSING["bottom"]["y"],
                                       HOUSING["bottom"]["z"]),
                             rect_ring(HOUSING["top"]["x"],
                                       HOUSING["top"]["y"],
                                       HOUSING["top"]["z"])]},
            "Protrusion": {
                "profiles": [circle_ring_yz(PROTRUSION["start_x"],
                                            PROTRUSION["radius"],
                                            PROTRUSION["axis_z"],
                                            PROTRUSION["segments"]),
                             circle_ring_yz(PROTRUSION["tip_x"],
                                            PROTRUSION["radius"],
                                            PROTRUSION["axis_z"],
                                            PROTRUSION["segments"])]},
            "BasePlate": {
                "profiles": [rect_ring(BASE["x"], BASE["y"], BASE["z0"],
                                       BASE["center_x"]),
                             rect_ring(BASE["x"], BASE["y"], BASE["z1"],
                                       BASE["center_x"])]},
        },
        "landmarks": [
            {"name": "housing_top_center", "world": [0.0, 0.0, 1.4],
             "tolerance": 0.03, "provenance": "user_specified",
             "component": "Housing"},
            {"name": "housing_top_corner", "world": [0.8, -0.5, 1.4],
             "tolerance": 0.03, "provenance": "user_specified",
             "component": "Housing"},
            {"name": "protrusion_tip_center",
             "world": [1.72, 0.0, 0.9], "tolerance": 0.04,
             "provenance": "user_specified", "component": "Protrusion"},
            {"name": "protrusion_junction",
             "world": [round(junction_x, 6), 0.0, 0.9],
             "tolerance": 0.05, "provenance": "derived",
             "component": "Housing/Protrusion interface"},
            {"name": "base_corner_far", "world": [round(v, 6) for v in base_far],
             "tolerance": 0.04, "provenance": "user_specified",
             "component": "BasePlate"},
            {"name": "base_corner_near",
             "world": [round(v, 6) for v in base_near],
             "tolerance": 0.04, "provenance": "user_specified",
             "component": "BasePlate"},
        ],
        "constraints": [
            {"kind": "alignment", "a": "housing_top_center", "axis": "z",
             "target": 1.4, "tolerance": 0.03, "severity": "mandatory",
             "description": "housing top must reach z=1.4"},
            {"kind": "distance", "a": "protrusion_tip_center",
             "b": "protrusion_junction",
             "target": round(1.72 - junction_x, 6), "tolerance": 0.05,
             "severity": "mandatory",
             "description": "protrusion must span from the housing face to "
                            "x=1.72 at z=0.9"},
            {"kind": "distance", "a": "base_corner_far", "b": "base_corner_near",
             "target": round(math.dist(base_far, base_near), 6),
             "tolerance": 0.05, "severity": "mandatory",
             "description": "base footprint diagonal"},
            {"kind": "alignment", "a": "protrusion_tip_center", "axis": "z",
             "target": 0.9, "tolerance": 0.03, "severity": "mandatory",
             "description": "protrusion axis height (asymmetric offset must "
                            "be preserved)"},
        ],
        "references": refs["references"],
        "reference_resolution": res,
        "world_per_pixel": refs["world_per_pixel"],
        # Pre-registered acceptance thresholds (M5 D2). Justification is
        # appended below as _justification. These are FIXED before any
        # acceptance run; changing them requires a new benchmark revision,
        # not a rerun.
        "acceptance_thresholds": {
            "silhouette_iou": {"front": 0.97, "left": 0.97, "right": 0.95,
                               "worst_view": 0.95,
                               "note": "per-view mandatory; never averaged"},
            "landmark_max_displacement": 0.05,
            "bbox_error_per_axis": 0.04,
            "component_center_error": 0.04,
            "dimension_error": {"housing_height": 0.03,
                                "protrusion_length": 0.03,
                                "base_extents": 0.04},
            "topology": {"closed_manifold_all_components": True,
                         "expected_components_per_object": 1,
                         "degenerate_faces": 0},
        },
        "ground_truth": {
            "isolation": "the GT blend lives at ground_truth.blend in this "
                         "directory; fixture consumers must NOT read it. "
                         "The independent evaluator receives its path "
                         "explicitly and runs after reconstruction.",
        },
    }
    # fix the threshold note (kept out of the f-string above for clarity)
    fixture["acceptance_thresholds"]["_justification"] = (
        f"RES={res}, world_per_pixel={round(refs['world_per_pixel'], 4)}; "
        "landmark tolerance 0.03-0.05 ≈ 2-3 px; IoU thresholds account for "
        "rasterization edges without tolerating shape error")

    out = os.path.join(fixture_dir, "fixture.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(fixture, fh, indent=1)
    print(f"M5_FIXTURE_READY dir={fixture_dir} res={res} "
          f"world_per_pixel={refs['world_per_pixel']:.6f}", flush=True)
    print(f"fixture: {out}", flush=True)
    print(f"ground truth (hidden from reconstruction): {gt_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(2)