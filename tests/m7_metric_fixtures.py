"""M7 Gate 1: controlled-fixture validation of the evaluation metrics.

The silhouette and edge-alignment metrics must be validated BEFORE they
are used to justify changes (Gate 1). These fixtures are synthetic and
known by construction:

  1. identical projected edges (+0.5 px jitter)  -> ~100% match
  2. differently-shaped candidate mesh           -> strictly lower, > 0
  3. tolerance sweep                             -> monotone
  4. M6 endpoint-only metric vs M7 segment metric
     on a drawn line crossing a mesh edge        -> M6 misses it,
     M7 matches it (direction + overlap support)
  5. perpendicular crossing                      -> M7 rejects on angle
  6. occluded-edge exclusion                     -> excluded from the
     should-match denominator, never counted missing
  7. classify_edge sanity (occluded/boundary/internal)
  8. mask_iou sanity (identical/disjoint/half)

Run: ./tests/run_m7_metric_fixtures.sh  (pure python, no Blender needed)
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_eval as ev  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS  {name}")
    else:
        FAILURES.append(name)
        print(f"FAIL  {name}  {detail}")


def tapered_mesh(scale=1.0):
    """3 rings x 8 points, world coords; returns (verts, edges)."""
    verts = []
    for z, r in [(0.0, 0.5), (0.5, 0.4), (1.0, 0.3)]:
        for k in range(8):
            verts.append([r * scale * math.cos(2 * math.pi * k / 8),
                          r * scale * math.sin(2 * math.pi * k / 8), z])
    edges = []
    for ring in range(3):
        base = ring * 8
        for k in range(8):
            edges.append([base + k, base + (k + 1) % 8])
    for ring in range(2):
        for k in range(8):
            edges.append([ring * 8 + k, (ring + 1) * 8 + k])
    return verts, edges


def planar_comb():
    """Zigzag chain + risers in the XZ plane (y=0): every edge projects
    to a DISTINCT image segment, so identical-candidate matching must be
    100%. Returns (verts, edges)."""
    verts = []
    for i in range(6):
        verts.append([i * 0.2, 0.0, (i % 2) * 0.3])
    for i in range(6):
        verts.append([i * 0.2, 0.0, (i % 2) * 0.3 - 0.15])
    edges = []
    for i in range(5):
        edges.append([i, i + 1])          # zigzag chain (top)
        edges.append([6 + i, 7 + i])      # zigzag chain (bottom)
        edges.append([i, 6 + i])          # risers
    return verts, edges


CALIB = {"wpp": 0.002, "cx": 400.0, "cy": 800.0}


def main():
    verts, edges = tapered_mesh()
    segs = ev.project_edges(verts, edges, CALIB)

    # 1a. identical candidates (+jitter) on an injective projection
    cv, ce = planar_comb()
    csegs = ev.project_edges(cv, ce, CALIB)
    jc = [((a[0] + 0.4, a[1] - 0.3), (b[0] + 0.2, b[1] + 0.4))
          for (a, b) in csegs]
    r_comb = ev.edge_alignment(csegs, jc)
    check("identical_candidates_match_injective_projection",
          r_comb["matched_edges"] == len(csegs),
          f"matched {r_comb['matched_edges']}/{len(csegs)}")

    # 1b. 3D mesh in front projection: back-half ring edges overlap the
    #     front half; the metric must consume each candidate once and
    #     never inflate counts past distinct projected segments
    jittered = [((a[0] + 0.4, a[1] - 0.3), (b[0] + 0.2, b[1] + 0.4))
                for (a, b) in segs]
    r_same = ev.edge_alignment(segs, jittered)
    distinct = len({(round(a[0], 1), round(a[1], 1),
                     round(b[0], 1), round(b[1], 1))
                    for (a, b) in jittered})
    check("overlapping_projection_not_inflated",
          r_same["matched_edges"] <= distinct
          and r_same["matched_candidates"] <= distinct,
          f"matched {r_same['matched_edges']}, distinct projected "
          f"segments {distinct}")

    # 2. differently shaped candidate mesh -> strictly lower, still > 0
    v2, e2 = tapered_mesh(scale=1.25)
    segs2 = ev.project_edges(v2, e2, CALIB)
    r_diff = ev.edge_alignment(segs, segs2)
    check("different_shape_lower_but_nonzero",
          0 < r_diff["matched_edges"] < r_same["matched_edges"],
          f"diff matched {r_diff['matched_edges']} vs same "
          f"{r_same['matched_edges']}")

    # 3. tolerance sweep monotone
    rates = []
    for tol in (1.0, 3.0, 8.0):
        r = ev.edge_alignment(segs, segs2, tol_px=tol)
        rates.append(r["matched_edges"])
    check("tolerance_monotone",
          rates[0] <= rates[1] <= rates[2], f"rates={rates}")

    # 4. M6 endpoint metric vs M7 on a crossing drawn line
    mesh_seg = [((0.0, 0.0), (100.0, 0.0))]
    drawn = [((40.0, 0.0), (60.0, 0.0))]
    old = ev.m6_edge_agreement(mesh_seg, drawn)
    new = ev.edge_alignment(mesh_seg, drawn)
    check("m6_metric_blind_spot_demonstrated",
          old["matched_edges"] == 0, f"old matched {old['matched_edges']}")
    check("m7_metric_matches_crossing_line",
          new["matched_edges"] == 1, f"new matched {new['matched_edges']}")

    # 5. perpendicular crossing rejected on direction
    perp = [((50.0, -10.0), (50.0, 10.0))]
    r_perp = ev.edge_alignment(mesh_seg, perp)
    check("perpendicular_rejected", r_perp["matched_edges"] == 0,
          f"matched {r_perp['matched_edges']}")

    # 6. occluded edges excluded from the denominator
    two = [((0.0, 0.0), (10.0, 0.0)), ((100.0, 100.0), (110.0, 100.0))]
    occl = [False, True]
    r_occ = ev.edge_alignment(two, [], occluded=occl)
    check("occluded_excluded",
          r_occ["should_match_edges"] == 1
          and r_occ["occluded_edges"] == 1
          and r_occ["unmatched_edges"] == 1,
          f"{r_occ}")

    # 7. classify_edge sanity
    mw = mh = 10
    own = bytearray(mw * mh)
    for y in range(2, 8):
        for x in range(2, 8):
            own[y * mw + x] = 1
    nearer = bytearray(mw * mh)
    nearer[4 * mw + 4] = 1
    others = [{"mask": nearer, "depth": -1.0}]  # depth -1 < 0 => nearer
    check("classify_occluded",
          ev.classify_edge((4.4, 4.4), own, mw, mh, others, 0.0)
          == "occluded")
    check("classify_internal",
          ev.classify_edge((4.4, 4.4), own, mw, mh, [], 0.0) == "internal")
    check("classify_boundary",
          ev.classify_edge((2.2, 4.4), own, mw, mh, [], 0.0) == "boundary")
    farther = [{"mask": bytearray(mw * mh), "depth": 1.0}]
    check("classify_farther_not_occluded",
          ev.classify_edge((4.4, 4.4), own, mw, mh, farther, 0.0)
          == "internal")

    # 8. mask_iou sanity
    a = bytearray(4 * 4)
    b = bytearray(4 * 4)
    for i in range(8):
        a[i] = b[i] = 1
    check("iou_identical", ev.mask_iou(a, b, 4, 4) == 1.0)
    c = bytearray(4 * 4)
    for i in range(8, 16):
        c[i] = 1
    check("iou_disjoint", ev.mask_iou(a, c, 4, 4) == 0.0)
    d = bytearray(4 * 4)
    for i in (4, 5, 6, 7):
        d[i] = 1
    # a covers 0..7, d covers 4..7 -> inter 4, union 8 -> 0.5
    check("iou_half", ev.mask_iou(a, d, 4, 4) == 0.5,
          f"got {ev.mask_iou(a, d, 4, 4)}")

    print(f"\n{'ALL FIXTURES PASSED' if not FAILURES else 'FAILURES: ' + str(FAILURES)}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
