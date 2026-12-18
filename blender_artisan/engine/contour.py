"""Contour-driven cross-sections and ring stacks — pure Python core.

M6 built every component from generic capped lofts: fixed point counts,
fixed profile curves per label, and depth hard-coded as ``0.7 * width``
with no side-view evidence. This module derives cross-sections from
*measured* silhouette extents instead:

* front view  -> per-row half-width ``rx`` and center ``u`` of the
  component's own mask (component-level contour extraction)
* side view   -> per-row half-depth ``ry`` and depth center, aligned to
  the component by normalized height (cross-view correspondence)
* mask fill ratio -> superellipse exponent (shape squareness), so ring
  profiles come from image evidence instead of being forced onto
  circular/octagonal defaults
* half-width derivative extrema -> non-uniform ring spacing anchored on
  contour features (brim edges, waist, hem)

Everything produced here is a geometric *hypothesis* derived from
reference pixels. No ground truth is asserted; underdetermined quantities
(the depth of a component that is not the widest thing in its side-view
rows) are reported with their basis and an explicit shrink factor, never
silently resolved.

No bpy, no third-party dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

Row = Tuple[float, float, float]  # (t, half_extent, center) — pixels


class ContourError(ValueError):
    """Contour-derived ring construction is invalid."""


# ---------------------------------------------------------------------------
# component-level masks and extents
# ---------------------------------------------------------------------------


def component_mask(pixels: Sequence[float], w: int, h: int,
                   bbox: Sequence[int], bg: Sequence[float],
                   tol: float) -> bytearray:
    """Foreground pixels inside ``bbox`` ([x, y, bw, bh], top-left origin,
    full-image pixels) — the component's own mask within a view region.

    Uses the same measured background/tolerance contract as
    :func:`blender_artisan.engine.sheet.foreground_mask`. Wireframe lines
    drawn on the component count as foreground (they differ from the
    background), which is intended: the overlay belongs to the component.
    """
    from . import sheet as _sheet
    x, y, bw, bh = (int(v) for v in bbox)
    x, y = max(0, x), max(0, y)
    bw = max(1, min(int(bw), w - x))
    bh = max(1, min(int(bh), h - y))
    mask = bytearray(w * h)
    for row in range(y, y + bh):
        base = row * w
        for col in range(x, x + bw):
            i = base + col
            r, g, b = _sheet._rgb(pixels, i)
            if (abs(r - bg[0]) > tol or abs(g - bg[1]) > tol
                    or abs(b - bg[2]) > tol):
                mask[i] = 1
    return mask


def row_extents(mask: bytearray, w: int, y0: int, y1: int
                ) -> List[Tuple[int, int, int, int]]:
    """Per-row ``(y, xmin, xmax, count)`` for rows ``y0..y1`` inclusive.
    Rows with no foreground are omitted — gaps are reported, not filled."""
    out: List[Tuple[int, int, int, int]] = []
    for y in range(y0, y1 + 1):
        base = y * w
        xmin = xmax = -1
        count = 0
        for x in range(w):
            if mask[base + x]:
                if xmin < 0:
                    xmin = x
                xmax = x
                count += 1
        if count:
            out.append((y, xmin, xmax, count))
    return out


def fill_ratio(mask: bytearray, w: int, bbox: Sequence[int]) -> float:
    """Mask area / bbox area. ~pi/4 for an ellipse, ~1.0 for a box, lower
    for sparse or diagonal shapes. Measured, never assumed."""
    x, y, bw, bh = (int(v) for v in bbox)
    bw, bh = max(1, int(bw)), max(1, int(bh))
    area = 0
    for row in range(y, min(y + bh, len(mask) // max(w, 1))):
        base = row * w
        for col in range(x, min(x + bw, w)):
            if mask[base + col]:
                area += 1
    return area / float(bw * bh)


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------


def width_profile(mask: bytearray, w: int, bbox: Sequence[int]
                  ) -> Dict[str, object]:
    """Front-view width profile of a component mask.

    Returns ``{"rows": [(t, half_width_px, center_u_px), ...], "y0", "y1",
    "gap_rows"}`` where ``t`` is the normalized height within the
    component bbox (0 = top, 1 = bottom). Foreground-empty rows are
    omitted and counted in ``gap_rows``.
    """
    x, y, bw, bh = (int(v) for v in bbox)
    y0, y1 = y, y + bh - 1
    extents = row_extents(mask, w, y0, y1)
    present = {e[0] for e in extents}
    gap = (y1 - y0 + 1) - len(extents)
    rows: List[Row] = []
    for (yy, xmin, xmax, _count) in extents:
        t = (yy - y0) / max(bh - 1, 1)
        rows.append((round(t, 4), (xmax - xmin) / 2.0, (xmax + xmin) / 2.0))
    return {"rows": rows, "y0": y0, "y1": y1, "gap_rows": gap}


def depth_profile(mask: bytearray, w: int, bbox: Sequence[int],
                  t0: float, t1: float) -> Dict[str, object]:
    """Side-view depth profile aligned to a component by normalized height.

    ``bbox`` is the side region ([x, y, bw, bh]); ``t0/t1`` is the
    component's normalized vertical span *in the front view*. The side
    view is assumed to show the same character at the same relative
    height, so side rows whose normalized position within the side bbox
    falls inside ``[t0, t1]`` correspond to the component.

    HONESTY: when the component is not the widest thing in its side-view
    rows (e.g. a cape hanging behind a torso), the measured extent is an
    UPPER BOUND on the component's own depth. The result carries
    ``bound: "upper"``; the caller may apply ``depth_shrink`` and must
    report the ambiguity rather than resolve it silently.
    """
    x, y, bw, bh = (int(v) for v in bbox)
    rows: List[Row] = []
    for yy in range(y, y + bh):
        t = (yy - y) / max(bh - 1, 1)
        if not (t0 - 1e-6 <= t <= t1 + 1e-6):
            continue
        base = yy * w
        xmin = xmax = -1
        for xx in range(x, min(x + bw, w)):
            if mask[base + xx]:
                if xmin < 0:
                    xmin = xx
                xmax = xx
        if xmin < 0:
            continue
        rows.append((round(t, 4), (xmax - xmin) / 2.0, (xmax + xmin) / 2.0))
    return {"rows": rows, "bound": "upper"}


# ---------------------------------------------------------------------------
# shape squareness -> superellipse exponent
# ---------------------------------------------------------------------------


def superellipse_area(p: float) -> float:
    """Area of ``|x|^p + |y|^p = 1`` inscribed in the unit square
    (rx = ry = 1): ``4 * Gamma(1+1/p)^2 / Gamma(1+2/p)``."""
    return 4.0 * math.exp(2.0 * math.lgamma(1.0 + 1.0 / p)
                          - math.lgamma(1.0 + 2.0 / p))


def superellipse_exponent(fill: float) -> float:
    """Exponent ``p`` whose inscribed superellipse has bbox-fill ratio
    ``fill`` (area / (2*rx * 2*ry)). Monotone in ``p``: pi/4 at p=2,
    approaching 1 as p grows. Solved by bisection against the target area
    ``4 * fill`` (unit-square bbox area = 4); clamped to [0.5, 12] and
    returned as 8.0 for near-full fills (box-like) to stay finite."""
    fill = max(0.05, min(float(fill), 1.0))
    if fill >= 0.995:
        return 8.0
    target = 4.0 * fill
    if superellipse_area(0.5) > target:
        return 0.5
    if superellipse_area(12.0) < target:
        return 12.0
    lo, hi = 0.5, 12.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if superellipse_area(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# ring spacing
# ---------------------------------------------------------------------------


def feature_rows(rows: Sequence[Row], min_separation: float = 0.04
                 ) -> List[int]:
    """Indices into ``rows`` of local extrema of the half-width (contour
    features: brim edges, waist, hem), plus the endpoints. Deterministic;
    ``min_separation`` (normalized height) suppresses noise duplicates."""
    n = len(rows)
    if n == 0:
        return []
    if n <= 2:
        return list(range(n))
    widths = [r[1] for r in rows]
    ts = [r[0] for r in rows]
    chosen = {0, n - 1}
    for i in range(1, n - 1):
        # strict on at least one side: flat plateaus are not features
        is_max = (widths[i] >= widths[i - 1] and widths[i] >= widths[i + 1]
                  and (widths[i] > widths[i - 1]
                       or widths[i] > widths[i + 1]))
        is_min = (widths[i] <= widths[i - 1] and widths[i] <= widths[i + 1]
                  and (widths[i] < widths[i - 1]
                       or widths[i] < widths[i + 1]))
        if not (is_max or is_min):
            continue
        if any(abs(ts[i] - ts[j]) < min_separation for j in chosen):
            continue
        chosen.add(i)
    return sorted(chosen)


def select_ring_rows(rows: Sequence[Row], ring_count: int,
                     spacing: str) -> List[int]:
    """Row indices to place rings at. ``uniform`` spreads evenly;
    ``feature`` anchors on contour extrema and fills the largest gaps
    until ``ring_count`` is reached (never exceeds available rows)."""
    n = len(rows)
    if n == 0:
        return []
    ring_count = max(2, min(int(ring_count), n))
    if spacing != "feature" or n <= ring_count:
        if n <= ring_count:
            return list(range(n))
        step = (n - 1) / (ring_count - 1)
        return sorted({min(n - 1, round(i * step)) for i in range(ring_count)})
    anchors = feature_rows(rows)
    while len(anchors) < ring_count:
        best_gap, best_pair = -1.0, None
        for a, b in zip(anchors, anchors[1:]):
            gap = rows[b][0] - rows[a][0]
            if gap > best_gap:
                best_gap, best_pair = gap, (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        mid = (a + b) // 2
        if mid in anchors:
            break
        anchors.append(mid)
        anchors.sort()
    if len(anchors) > ring_count:
        # keep endpoints + the most prominent interior extrema
        keep = max(2, ring_count)
        interior = anchors[1:-1]

        def prominence(i):
            lo = max(i - 1, 0)
            hi = min(i + 1, len(rows) - 1)
            neighbors = (rows[lo][1] + rows[hi][1]) / 2.0
            return abs(rows[i][1] - neighbors)

        interior.sort(key=prominence, reverse=True)
        anchors = sorted(anchors[:1] + interior[:keep - 2] + anchors[-1:])
    return anchors[:ring_count] if len(anchors) > ring_count else anchors


# ---------------------------------------------------------------------------
# rings
# ---------------------------------------------------------------------------


def _superellipse_point(theta: float, rx: float, ry: float,
                        p: float) -> Tuple[float, float]:
    c, s = math.cos(theta), math.sin(theta)
    e = 2.0 / p
    return (rx * math.copysign(abs(c) ** e, c),
            ry * math.copysign(abs(s) ** e, s))


def ring_points(center_u: float, half_w: float, half_d: float, p: float,
                n: int, open_ring: bool = False,
                depth_center: float = 0.0) -> List[Tuple[float, float]]:
    """``n`` points of one cross-section in view-local (u, depth) space.

    Closed ring: full superellipse loop. Open ring (garment sheets such
    as a cape): half-loop from ``-half_w`` to ``+half_w`` bulging through
    ``+half_d`` — an open polyline, bridged without wrap-around.
    """
    n = max(3, int(n))
    pts: List[Tuple[float, float]] = []
    if open_ring:
        for k in range(n):
            theta = math.pi * k / (n - 1)
            u, v = _superellipse_point(theta, half_w, half_d, p)
            pts.append((center_u + u, depth_center + v))
    else:
        for k in range(n):
            theta = 2.0 * math.pi * k / n
            u, v = _superellipse_point(theta, half_w, half_d, p)
            pts.append((center_u + u, depth_center + v))
    return pts


def rings_from_profiles(
        front_rows: Sequence[Row],
        side_rows: Optional[Sequence[Row]] = None,
        ring_count: int = 8,
        ring_point_count: int = 12,
        spacing: str = "feature",
        exponent: float = 2.0,
        open_ring: bool = False,
        calib: Optional[Dict[str, float]] = None,
        depth_ratio: float = 0.7,
        depth_shrink: float = 1.0) -> Dict[str, object]:
    """Build the world-space ring stack for one component.

    ``front_rows``/``side_rows`` are ``(t, half_extent, center)`` rows in
    pixels (from :func:`width_profile` / :func:`depth_profile`).

    ``calib`` maps pixels to world (declared, estimated calibration —
    uncertainty is the caller's to report):
      * ``wpp``                 world units per pixel
      * ``center_u_px``         front-view column mapping to world X = 0
      * ``z_top``               world Z of the component's top row
      * ``component_height_px`` pixel height of the component bbox
      * ``side_center_v_px``    side-view column mapping to world Y = 0

    World mapping: ``X = (u - center_u_px) * wpp``,
    ``Z = z_top - t * component_height_px * wpp``,
    ``Y = (side_center - side_center_v_px) * wpp``.

    ``exponent`` is the superellipse exponent (2.0 ellipse, ~8 box-like;
    measure it from the mask fill ratio via :func:`superellipse_exponent`).

    When ``side_rows`` is empty, depth falls back to
    ``depth_ratio * half_width`` and the result is flagged
    ``depth_source: "assumed_ratio"`` — an assumption, never evidence.
    Measured side depth is an upper bound (see :func:`depth_profile`).
    """
    if not front_rows:
        raise ContourError("front profile has no rows")
    if not (2 <= int(ring_point_count) <= 256):
        raise ContourError("ring_point_count must be within [2, 256]")
    calib = calib or {}
    wpp = float(calib.get("wpp", 1.0))
    center_u_px = float(calib.get("center_u_px", 0.0))
    z_top = float(calib.get("z_top", 0.0))
    comp_h_px = float(calib.get("component_height_px", 0.0))
    side_center_v_px = float(calib.get("side_center_v_px", 0.0))
    if wpp <= 0:
        raise ContourError("calib wpp must be > 0")

    idx = select_ring_rows(front_rows, ring_count, spacing)
    side_by_t: List[Row] = list(side_rows or [])

    rings: List[List[List[float]]] = []
    sources = set()
    for i in idx:
        t, half_w, cu = front_rows[i]
        hw_world = half_w * wpp
        cx_world = (cu - center_u_px) * wpp
        z_world = z_top - t * comp_h_px * wpp
        if side_by_t:
            best = min(side_by_t, key=lambda r: abs(r[0] - t))
            half_d = best[1] * wpp * float(depth_shrink)
            dc = (best[2] - side_center_v_px) * wpp
            sources.add("measured")
        else:
            half_d = hw_world * float(depth_ratio)
            dc = 0.0
            sources.add("assumed_ratio")
        pts = ring_points(cx_world, hw_world, half_d, float(exponent),
                          ring_point_count, open_ring=open_ring,
                          depth_center=dc)
        rings.append([[u, v, z_world] for (u, v) in pts])
    return {
        "rings": rings,
        "ring_rows": [round(front_rows[i][0], 4) for i in idx],
        "ring_row_indices": idx,
        "exponent": float(exponent),
        "depth_source": ("measured" if sources == {"measured"}
                         else "assumed_ratio" if sources == {"assumed_ratio"}
                         else "mixed"),
        "spacing": spacing,
        "open_ring": bool(open_ring),
    }
