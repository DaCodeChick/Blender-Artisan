"""M7 independent evaluation helpers — pure Python, no bpy.

This module is the *evaluator*: it never reads the agent's report and
never trusts construction-side claims. It owns:

* world -> image projection under a declared calibration
* the segment-based wireframe alignment metric (with direction and
  overlap support, replacing M6's endpoint-only proximity check whose
  blind spots are demonstrated in tests/m7_metric_fixtures.py)
* edge visibility classification (visible / boundary / internal /
  occluded) so hidden Blender edges are not counted as missing matches
* silhouette IoU helpers shared by the driver and the metric fixtures

Validation of these metrics against controlled fixtures is Gate 1 of
M7 (tests/m7_metric_fixtures.py); metrics are only used to justify
changes after that validation passes.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]
Seg = Tuple[Point, Point]


# ---------------------------------------------------------------------------
# projection
# ---------------------------------------------------------------------------

def project_point(p: Sequence[float], calib: Dict[str, float]) -> Point:
    """World (x, y, z) -> front-view image pixels (top-left origin).

    calib: {"wpp": world units per pixel, "cx": pixel column of world
    X=0, "cy": pixel row of world Z=0}. X grows right, Z grows up.
    """
    return (calib["cx"] + p[0] / calib["wpp"],
            calib["cy"] - p[2] / calib["wpp"])


def project_side_point(p: Sequence[float], calib: Dict[str, float]) -> Point:
    """World (x, y, z) -> side-view image pixels. The side view looks
    along X: horizontal axis is world Y (depth), vertical is world Z.
    calib: {"wpp", "cy_center": pixel column of world Y=0, "cy": ...}."""
    return (calib["cy_center"] + p[1] / calib["wpp"],
            calib["cy"] - p[2] / calib["wpp"])


def project_edges(verts: Sequence[Sequence[float]],
                  edges: Sequence[Sequence[int]],
                  calib: Dict[str, float],
                  projector=project_point) -> List[Seg]:
    pts = [projector(v, calib) for v in verts]
    return [(pts[a], pts[b]) for a, b in edges]


# ---------------------------------------------------------------------------
# segment geometry
# ---------------------------------------------------------------------------

def _point_seg_distance(p: Point, a: Point, b: Point) -> float:
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    ln2 = vx * vx + vy * vy
    if ln2 < 1e-12:
        return math.hypot(p[0] - ax, p[1] - ay)
    t = max(0.0, min(1.0, ((p[0] - ax) * vx + (p[1] - ay) * vy) / ln2))
    return math.hypot(p[0] - (ax + t * vx), p[1] - (ay + t * vy))


def _seg_intersect(a0: Point, a1: Point, b0: Point, b1: Point) -> bool:
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    d1 = cross(b0, b1, a0)
    d2 = cross(b0, b1, a1)
    d3 = cross(a0, a1, b0)
    d4 = cross(a0, a1, b1)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    return False


def seg_seg_distance(a: Seg, b: Seg) -> float:
    """Minimum distance between two segments (0 when they intersect)."""
    if _seg_intersect(a[0], a[1], b[0], b[1]):
        return 0.0
    return min(
        _point_seg_distance(a[0], b[0], b[1]),
        _point_seg_distance(a[1], b[0], b[1]),
        _point_seg_distance(b[0], a[0], a[1]),
        _point_seg_distance(b[1], a[0], a[1]),
    )


def _seg_angle_deg(a: Seg, b: Seg) -> float:
    """Acute angle between segment directions, degrees [0, 90]."""
    def angle(s):
        return math.atan2(s[1][1] - s[0][1], s[1][0] - s[0][0])
    d = abs(math.degrees(angle(a) - angle(b))) % 180.0
    return min(d, 180.0 - d)


def _cover_fraction(seg: Seg, other: Seg, tol: float,
                    samples: int = 9) -> float:
    """Fraction of `seg`'s length whose sampled points lie within `tol`
    of `other`."""
    (x0, y0), (x1, y1) = seg
    hit = 0
    for i in range(samples):
        t = i / (samples - 1)
        p = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
        if _point_seg_distance(p, other[0], other[1]) <= tol:
            hit += 1
    return hit / float(samples)


# ---------------------------------------------------------------------------
# the M7 edge alignment metric
# ---------------------------------------------------------------------------

def edge_alignment(mesh_segments: Sequence[Seg],
                   candidate_segments: Sequence[Seg],
                   tol_px: float = 3.0,
                   overlap_min: float = 0.5,
                   max_angle_deg: float = 30.0,
                   occluded: Optional[Sequence[bool]] = None
                   ) -> Dict[str, object]:
    """Segment-based wireframe alignment (soft constraint).

    A mesh edge is *matched* when some candidate segment lies within
    ``tol_px`` of it, agrees in direction within ``max_angle_deg``, and
    supports it: at least ``overlap_min`` of EITHER segment's length is
    covered (a short drawn line crossing a long mesh edge still supports
    it; a perpendicular crossing does not, on direction). Each candidate
    is consumed at most once (greedy, best support first) so counts stay
    comparable with M6.

    ``occluded``: per-mesh-edge flags; occluded edges are excluded from
    the should-match denominator and never counted as missing.

    Returns matched/extra/coverage counts plus the explicit note that
    agreement with an illustrated wireframe is a hypothesis check, not
    proof of 3D correctness.
    """
    n = len(mesh_segments)
    if occluded is None:
        occluded = [False] * n
    pairs = []
    for mi, mseg in enumerate(mesh_segments):
        if occluded[mi]:
            continue
        best = None
        for ci, cseg in enumerate(candidate_segments):
            d = seg_seg_distance(mseg, cseg)
            if d > tol_px:
                continue
            ang = _seg_angle_deg(mseg, cseg)
            if ang > max_angle_deg:
                continue
            sup = max(_cover_fraction(mseg, cseg, tol_px),
                      _cover_fraction(cseg, mseg, tol_px))
            if sup < overlap_min:
                continue
            key = (-sup, d)
            if best is None or key < best[0]:
                best = (key, ci)
        if best is not None:
            pairs.append((mi, best[1]))
    # greedy consumption: best support first, one candidate per edge
    pairs.sort(key=lambda p: -max(
        _cover_fraction(mesh_segments[p[0]], candidate_segments[p[1]],
                        tol_px),
        _cover_fraction(candidate_segments[p[1]], mesh_segments[p[0]],
                        tol_px)))
    used_cands = set()
    matched = 0
    for mi, ci in pairs:
        if ci in used_cands:
            continue
        used_cands.add(ci)
        matched += 1
    should = sum(1 for o in occluded if not o)
    return {
        "mesh_edges": n,
        "occluded_edges": sum(1 for o in occluded if o),
        "should_match_edges": should,
        "matched_edges": matched,
        "unmatched_edges": should - matched,
        "extra_edges": n - matched,
        "wireframe_candidates": len(candidate_segments),
        "matched_candidates": len(used_cands),
        "unmatched_candidates": len(candidate_segments) - len(used_cands),
        "tol_px": tol_px,
        "note": ("soft constraint: projected mesh edges vs illustrated "
                 "wireframe candidates; occluded edges excluded; agreement "
                 "does not prove 3D correctness"),
    }


def m6_edge_agreement(mesh_segments: Sequence[Seg],
                      candidate_segments: Sequence[Seg],
                      tol_px: float = 3.0) -> Dict[str, object]:
    """Re-implementation of the M6 metric (endpoint-A-only proximity, no
    direction/overlap checks) — kept ONLY so M6 and M7 geometry can be
    compared under the identical old metric. Its blind spots are
    demonstrated by tests/m7_metric_fixtures.py."""
    matched = 0
    segs_used = set()
    for (ax, ay), _ in mesh_segments:
        for si, cseg in enumerate(candidate_segments):
            if si in segs_used:
                continue
            (x1, y1), (x2, y2) = cseg
            vx, vy = x2 - x1, y2 - y1
            ln2 = vx * vx + vy * vy or 1e-9
            t = max(0.0, min(1.0, ((ax - x1) * vx + (ay - y1) * vy) / ln2))
            d = math.hypot(ax - (x1 + t * vx), ay - (y1 + t * vy))
            if d < tol_px:
                matched += 1
                segs_used.add(si)
                break
    return {"mesh_edges": len(mesh_segments), "matched_edges": matched,
            "extra_edges": len(mesh_segments) - matched,
            "wireframe_candidates": len(candidate_segments),
            "unmatched_candidates":
                len(candidate_segments) - len(segs_used)}


# ---------------------------------------------------------------------------
# visibility classification (front view, multi-component scenes)
# ---------------------------------------------------------------------------

def classify_edge(px_mid: Point, own_region_mask: Optional[bytearray],
                  mw: int, mh: int,
                  others: Sequence[Dict[str, object]],
                  depth_axis_value: float) -> str:
    """Classify one projected mesh edge midpoint.

    ``others``: list of {"mask": bytearray (full-image), "depth": float}
    where ``depth`` is the component's world-Y center; in the front view
    the camera sits at -Y, so a smaller Y is nearer. An edge is
    ``occluded`` when its midpoint falls inside a nearer component's
    mask. Otherwise it is ``boundary`` when within 2 px of the owning
    component's mask boundary, else ``internal``.
    """
    x, y = int(round(px_mid[0])), int(round(px_mid[1]))
    for other in others:
        if other.get("depth", 1e9) >= depth_axis_value:
            continue  # not nearer than this component
        m = other.get("mask")
        if m is None:
            continue
        if 0 <= x < mw and 0 <= y < mh and m[y * mw + x]:
            return "occluded"
    if own_region_mask is not None:
        if 0 <= x < mw and 0 <= y < mh:
            i = y * mw + x
            if not own_region_mask[i]:
                return "internal"
            near_boundary = False
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < mw and 0 <= yy < mh:
                        if not own_region_mask[yy * mw + xx]:
                            near_boundary = True
                            break
                if near_boundary:
                    break
            return "boundary" if near_boundary else "internal"
    return "internal"


# ---------------------------------------------------------------------------
# silhouette IoU (shared by driver + fixtures)
# ---------------------------------------------------------------------------

def mask_iou(a: bytearray, b: bytearray, w: int, h: int) -> float:
    inter = 0
    union = 0
    for i in range(w * h):
        ai, bi = a[i], b[i]
        if ai or bi:
            union += 1
            if ai and bi:
                inter += 1
    return inter / union if union else 0.0
