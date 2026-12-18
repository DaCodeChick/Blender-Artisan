"""Deterministic multi-view character-sheet analysis (M6 Stage A/B).

A bounded, model-free computer-vision pipeline for AI-generated character
reference sheets that may carry synthetic wireframe overlays:

  * background detection (dominant border color, explicit tolerance)
  * foreground segmentation and view-region connected components
    (run-length union-find; bounded linear time)
  * view classification with EXPLICIT uncertainty: features (aspect,
    layout row, silhouette symmetry) produce ranked candidates with
    scores; a narrow top-2 gap is reported as uncertain, never guessed
  * crop rectangles (the original image is never modified)
  * contour extraction (boundary tracing + Douglas-Peucker simplification)
  * wireframe line-candidate extraction: thin, bright, low-saturation
    runs over flat color regions, grouped into fitted segments. Every
    line is a HYPOTHESIS (M6 B1): illustrated topology is not
    authoritative and is never translated directly into mesh edges
  * color-region segmentation (quantized connected components)
  * landmark candidates (segment intersections + contour corners)

Pure Python: no bpy, no third-party dependencies. Pixel buffers are
row-major with row 0 = TOP (the Blender handler flips the bottom-up
buffer once, at the boundary). All outputs carry pixel coordinates in
original-image space plus a provenance-friendly structure so the M5
evidence contract can classify them.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# pixel buffer conventions
# ---------------------------------------------------------------------------
# pixels: flat sequence of RGBA floats 0..1 (or ints 0..255 normalized by
# the caller), row-major, row 0 = top, row stride = width * 4.


def _rgb(px: Sequence[float], i: int) -> Tuple[float, float, float]:
    return px[4 * i], px[4 * i + 1], px[4 * i + 2]


def _hsv(r: float, g: float, b: float) -> Tuple[float, float, float]:
    mx, mn = max(r, g, b), min(r, g, b)
    v = mx
    d = mx - mn
    s = 0.0 if mx <= 0 else d / mx
    if d <= 1e-9:
        h = 0.0
    elif mx == r:
        h = ((g - b) / d) % 6.0
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return h * 60.0, s, v


def detect_background(pixels: Sequence[float], w: int, h: int,
                      border: int = 4) -> Dict:
    """Dominant border color = sheet background, with a tolerance that is
    measured (median border deviation), never assumed."""
    samples: List[Tuple[float, float, float]] = []
    for y in range(h):
        for x in range(w):
            if x < border or y < border or x >= w - border or y >= h - border:
                samples.append(_rgb(pixels, y * w + x))
    if not samples:
        raise SheetError("image too small for background detection")
    # quantize to 24 levels per channel and take the mode
    counts: Dict[Tuple[int, int, int], int] = {}
    for r, g, b in samples:
        key = (int(r * 24), int(g * 24), int(b * 24))
        counts[key] = counts.get(key, 0) + 1
    key = max(counts, key=counts.get)
    bg = (key[0] / 24.0, key[1] / 24.0, key[2] / 24.0)
    devs = [max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2]))
            for r, g, b in samples]
    devs.sort()
    tol = max(0.06, devs[len(devs) // 2] * 2.0)
    return {"rgb": list(bg), "tolerance": round(tol, 4),
            "coverage": round(counts[key] / len(samples), 4)}


def foreground_mask(pixels: Sequence[float], w: int, h: int,
                    bg: Sequence[float], tol: float) -> bytearray:
    mask = bytearray(w * h)
    for i in range(w * h):
        r, g, b = _rgb(pixels, i)
        if (abs(r - bg[0]) > tol or abs(g - bg[1]) > tol
                or abs(b - bg[2]) > tol):
            mask[i] = 1
    return mask


def connected_components(mask: bytearray, w: int, h: int,
                         min_area: int = 64) -> List[Dict]:
    """Run-length connected components (4-connectivity). Returns boxes with
    area, centroid, and bbox — bounded linear time."""
    parent: List[int] = list(range(w * h + 1))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    prev_runs: List[Tuple[int, int, int]] = []  # (x0, x1, label)
    labels: Dict[int, int] = {}
    next_label = 1
    for y in range(h):
        row = y * w
        runs: List[Tuple[int, int, int]] = []
        x = 0
        while x < w:
            if mask[row + x]:
                x0 = x
                while x < w and mask[row + x]:
                    x += 1
                runs.append((x0, x - 1, 0))
            else:
                x += 1
        for r0, r1, _ in runs:
            lab = 0
            for p0, p1, plab in prev_runs:
                if p0 <= r1 and r0 <= p1:  # overlap
                    lab = lab or plab
            if lab == 0:
                lab = next_label
                next_label += 1
            for p0, p1, plab in prev_runs:
                if p0 <= r1 and r0 <= p1 and plab != lab:
                    union(lab, plab)
            for idx, (a0, a1, _) in enumerate(runs):
                if a0 == r0 and a1 == r1:
                    runs[idx] = (r0, r1, lab)
                    break
            labels[(y, r0)] = lab
        prev_runs = runs
    # collect
    comps: Dict[int, Dict] = {}
    for y in range(h):
        row = y * w
        x = 0
        while x < w:
            if mask[row + x]:
                x0 = x
                while x < w and mask[row + x]:
                    x += 1
                lab = find(labels.get((y, x0), 0))
                c = comps.setdefault(lab, {"min_x": x0, "max_x": x - 1,
                                           "min_y": y, "max_y": y,
                                           "area": 0, "sx": 0, "sy": 0})
                c["min_x"] = min(c["min_x"], x0)
                c["max_x"] = max(c["max_x"], x - 1)
                c["min_y"] = min(c["min_y"], y)
                c["max_y"] = max(c["max_y"], y)
                n = x - x0
                c["area"] += n
                c["sx"] += (x0 + x - 1) / 2.0 * n
                c["sy"] += y * n
            else:
                x += 1
    out = []
    for lab, c in comps.items():
        if lab == 0 or c["area"] < min_area:
            continue
        out.append({
            "label": lab,
            "bbox": [c["min_x"], c["min_y"], c["max_x"] - c["min_x"] + 1,
                     c["max_y"] - c["min_y"] + 1],
            "area": c["area"],
            "centroid": [round(c["sx"] / c["area"], 2),
                         round(c["sy"] / c["area"], 2)],
        })
    out.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))
    return out


class SheetError(ValueError):
    """Invalid sheet analysis input or result."""


def split_valleys(mask: bytearray, w: int, h: int,
                  bbox: Sequence[int]) -> List[List[int]]:
    """Split a merged component at interior column-density valleys.

    AI-generated sheets often let neighbouring views touch (overlapping
    limbs, hats). A valley is a contiguous run of columns whose
    foreground density is < 35% of the box height, at least 2 columns
    wide, with >= 24 rows of mass on both sides. Only such valleys
    separate the box; truly fused silhouettes are NOT split (reported
    merged instead). Deterministic and sheet-agnostic.
    """
    x0, y0, bw, bh = (int(v) for v in bbox)

    def rec(bb: List[int]) -> List[List[int]]:
        bx, by, bwid, bhei = bb
        cols = [sum(mask[y * w + x] for y in range(by, by + bhei))
                for x in range(bx, bx + bwid)]
        valleys: List[List[int]] = []
        run = None
        for i, c in enumerate(cols):
            if c < 0.35 * bhei:
                run = run or [i, i]
                run[1] = i
            elif run:
                valleys.append(run)
                run = None
        if run:
            valleys.append(run)
        for a, b in valleys:
            if a == 0 or b == bwid - 1:
                continue
            left = sum(cols[:a])
            right = sum(cols[b + 1:])
            if ((b - a + 1) >= 2 and left >= 24 * bhei
                    and right >= 24 * bhei):
                mid = (a + b) // 2
                lw = mid + 1  # left side spans columns 0..mid
                left_box = [bx, by, lw, bhei]
                right_box = [bx + lw, by, bwid - lw, bhei]
                return rec(left_box) + rec(right_box)
        return [bb]

    return rec([x0, y0, bw, bh])


def classify_views(components: List[Dict], w: int, h: int) -> List[Dict]:
    """Rank view-role candidates per region with explicit uncertainty.

    Features: layout row (full-body band vs portrait band), aspect ratio,
    horizontal position, and silhouette left/right symmetry. Scores are
    heuristic feature agreements, NOT calibrated probabilities; when the
    top two candidates are close the region is flagged uncertain and the
    candidate list must be read as a hypothesis set (M6 A2).
    """
    if not components:
        return []
    areas = sorted((c["area"] for c in components), reverse=True)
    big = areas[0] if areas else 1
    body_cut = h * 0.62  # portrait band typically starts lower
    out = []
    for c in components:
        x, y, bw, bh = c["bbox"]
        aspect = bw / max(bh, 1)
        cx = x + bw / 2.0
        is_portrait = y > body_cut and c["area"] < big * 0.5
        cands: List[Dict] = []
        if is_portrait:
            cands = [{"role": "expression_portrait", "score": 0.9}]
        else:
            # side views are markedly narrower than tall-body views
            if aspect < 0.34:
                cands.append({"role": "side", "score": 0.8})
                cands.append({"role": "three_quarter", "score": 0.3})
            elif aspect > 0.52:
                cands.append({"role": "front", "score": 0.6})
                cands.append({"role": "three_quarter", "score": 0.5})
                cands.append({"role": "rear", "score": 0.45})
            else:
                cands.append({"role": "three_quarter", "score": 0.6})
                cands.append({"role": "front", "score": 0.5})
                cands.append({"role": "rear", "score": 0.4})
            # layout position is weak evidence only (sheets vary)
            cands.sort(key=lambda d: -d["score"])
        top_gap = (cands[0]["score"] - cands[1]["score"]
                   if len(cands) > 1 else 1.0)
        out.append({
            "label": c["label"],
            "candidates": cands[:3],
            "primary": cands[0]["role"],
            "primary_score": round(cands[0]["score"], 3),
            "uncertain": top_gap < 0.15,
            "basis": ("heuristic features: layout row, aspect ratio, "
                      "position; scores are uncalibrated agreements"),
        })
    return out


def extract_contours(mask: bytearray, w: int, h: int,
                     bbox: Sequence[int], simplify: float = 2.0) -> List[List[Tuple[int, int]]]:
    """Trace the boundary of the foreground inside bbox and simplify with
    Douglas-Peucker. Returns closed polylines in original-image pixels."""
    x0, y0, bw, bh = bbox
    # boundary pixels: foreground with a background/edge neighbor
    bnd: List[Tuple[int, int]] = []
    for y in range(max(y0, 1), min(y0 + bh, h - 1)):
        for x in range(max(x0, 1), min(x0 + bw, w - 1)):
            i = y * w + x
            if not mask[i]:
                continue
            if (not mask[i - 1] or not mask[i + 1]
                    or not mask[i - w] or not mask[i + w]):
                bnd.append((x, y))
    if len(bnd) < 8:
        return []
    # order boundary pixels into a closed loop with a spatial grid
    # (nearest-neighbor walk; grid keeps it near-linear for big regions)
    cell = 8
    grid: Dict[Tuple[int, int], List[int]] = {}
    for idx, (x, y) in enumerate(bnd):
        grid.setdefault((x // cell, y // cell), []).append(idx)
    remaining = set(range(len(bnd)))
    loops: List[List[Tuple[int, int]]] = []
    order = sorted(remaining, key=lambda i: (bnd[i][1], bnd[i][0]))
    for start in order:
        if start not in remaining:
            continue
        loop = [bnd[start]]
        remaining.discard(start)
        cur = bnd[start]
        cx, cy = cur[0] // cell, cur[1] // cell
        while remaining:
            best, bi = None, -1
            for gx in range(cx - 1, cx + 2):
                for gy in range(cy - 1, cy + 2):
                    for idx in grid.get((gx, gy), []):
                        if idx not in remaining:
                            continue
                        p = bnd[idx]
                        d = (p[0] - cur[0]) ** 2 + (p[1] - cur[1]) ** 2
                        if best is None or d < best:
                            best, bi = d, idx
            if best is None or math.sqrt(best) > 6:
                break
            cur = bnd[bi]
            loop.append(cur)
            remaining.discard(bi)
            cx, cy = cur[0] // cell, cur[1] // cell
        if len(loop) >= 8:
            loops.append(loop)
    return [_douglas_peucker(lp, simplify) for lp in loops]


def _douglas_peucker(points: List[Tuple[int, int]], eps: float
                     ) -> List[Tuple[int, int]]:
    if len(points) < 3:
        return points

    def dp(pts: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        if len(pts) < 3:
            return pts
        (x1, y1), (x2, y2) = pts[0], pts[-1]
        dx, dy = x2 - x1, y2 - y1
        norm = math.hypot(dx, dy) or 1e-9
        idx, dist = 0, -1.0
        for i, (px, py) in enumerate(pts[1:-1], 1):
            d = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / norm
            if d > dist:
                idx, dist = i, d
        if dist > eps:
            left = dp(pts[:idx + 1])
            right = dp(pts[idx:])
            return left[:-1] + right
        return [pts[0], pts[-1]]

    closed = points + [points[0]]
    return dp(closed)


def wireframe_candidates(pixels: Sequence[float], w: int, h: int,
                         bbox: Sequence[int],
                         max_run: int = 4,
                         bg: Optional[Sequence[float]] = None,
                         bg_tol: float = 0.08) -> List[Dict]:
    """Thin bright low-saturation line-candidate segments over flat color.

    Background-colored pixels are excluded (the sheet background is often
    itself bright and unsaturated). Returns fitted segments
    {p0, p1, length, angle_deg, score}. Every segment is a HYPOTHESIS
    about illustrated topology (M6 B1): it may be decorative, occluded,
    inconsistent across views, or not an edge at all.
    """
    x0, y0, bw, bh = bbox

    def is_line(i: int) -> bool:
        r, g, b = _rgb(pixels, i)
        if bg is not None and (abs(r - bg[0]) <= bg_tol
                               and abs(g - bg[1]) <= bg_tol
                               and abs(b - bg[2]) <= bg_tol):
            return False
        mx = max(r, g, b)
        mn = min(r, g, b)
        # v > 0.94 and s < 0.07 expressed with plain arithmetic (fast,
        # no HSV): max > 0.94 and (max - min) < 0.07 * max
        return mx > 0.94 and (mx - mn) < 0.07 * mx

    runs: List[List[Tuple[int, int, float, float, float]]] = []
    y1 = min(y0 + bh, h)
    x1 = min(x0 + bw, w)
    # row scans (horizontal runs)
    for y in range(y0, y1):
        row: List[Tuple[int, int, float, float, float]] = []
        for x in range(x0, x1):
            i = y * w + x
            if is_line(i):
                row.append((x, y, *_rgb(pixels, i)))
            else:
                if len(row) > 1:
                    runs.append(row)
                row = []
        if len(row) > 1:
            runs.append(row)
    # column scans (vertical runs)
    for x in range(x0, x1):
        col: List[Tuple[int, int, float, float, float]] = []
        for y in range(y0, y1):
            i = y * w + x
            if is_line(i):
                col.append((x, y, *_rgb(pixels, i)))
            else:
                if len(col) > 1:
                    runs.append(col)
                col = []
        if len(col) > 1:
            runs.append(col)
    segs: List[Dict] = []
    for run in runs:
        # a run is line-like if it is at least 3px long; thickness is NOT
        # the run length (a 1px-thick horizontal line IS a long run).
        # Background pixels are already excluded by is_line().
        if len(run) < 3:
            continue
        xs = [p[0] for p in run]
        ys = [p[1] for p in run]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)
        if max(span_x, span_y) < 6:
            continue
        if span_x >= span_y:
            p0, p1 = (min(xs), ys[xs.index(min(xs))]), \
                     (max(xs), ys[xs.index(max(xs))])
        else:
            p0, p1 = (xs[ys.index(min(ys))], min(ys)), \
                     (xs[ys.index(max(ys))], max(ys))
        length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if length < 6:
            continue
        angle = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
        straight = length / max(span_x + span_y, 1)
        segs.append({"p0": list(p0), "p1": list(p1),
                     "length": round(length, 2),
                     "angle_deg": round(angle, 1),
                     "score": round(min(1.0, straight), 3)})
    # component-based tracing: diagonal/curved line candidates that axis
    # scans miss. The line mask is built directly (staircase pixels of a
    # diagonal line are 1px runs and never enter `runs`). Each connected
    # line-pixel blob is fitted with total least squares; blobs whose
    # pixels do not lie near a single line (residual gate, e.g.
    # X-crossings) are rejected, not mis-fitted.
    line_pts: Dict[Tuple[int, int], None] = {}
    for y in range(y0, y1):
        for x in range(x0, x1):
            if is_line(y * w + x):
                line_pts[(x, y)] = None
    seen = set()
    for start in line_pts:
        if start in seen:
            continue
        stack = [start]
        comp = []
        seen.add(start)
        while stack:
            x, y = stack.pop()
            comp.append((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (x + dx, y + dy)
                    if n in line_pts and n not in seen:
                        seen.add(n)
                        stack.append(n)
        if len(comp) < 6:
            continue
        n = len(comp)
        cx = sum(p[0] for p in comp) / n
        cy = sum(p[1] for p in comp) / n
        sxx = sum((p[0] - cx) ** 2 for p in comp)
        syy = sum((p[1] - cy) ** 2 for p in comp)
        sxy = sum((p[0] - cx) * (p[1] - cy) for p in comp)
        # principal axis of the 2x2 covariance
        tr = sxx + syy
        det = sxx * syy - sxy * sxy
        disc = max(0.0, tr * tr / 4 - det)
        l1 = tr / 2 + math.sqrt(disc)
        l2 = tr / 2 - math.sqrt(disc)
        if l1 <= 0:
            continue
        # direction of the principal eigenvector
        if abs(sxy) > 1e-9:
            dx, dy = l1 - syy, sxy
        elif sxx >= syy:
            dx, dy = 1.0, 0.0
        else:
            dx, dy = 0.0, 1.0
        norm = math.hypot(dx, dy) or 1e-9
        dx, dy = dx / norm, dy / norm
        # perpendicular residual (total least squares)
        resid = math.sqrt(max(0.0, l2 / n))
        ts = [(p[0] - cx) * dx + (p[1] - cy) * dy for p in comp]
        t0, t1 = min(ts), max(ts)
        length = t1 - t0
        if length < 6 or resid > 1.5:
            continue
        p0 = (round(cx + t0 * dx), round(cy + t0 * dy))
        p1 = (round(cx + t1 * dx), round(cy + t1 * dy))
        angle = math.degrees(math.atan2(dy, dx))
        segs.append({"p0": list(p0), "p1": list(p1),
                     "length": round(length, 2),
                     "angle_deg": round(angle, 1),
                     "score": round(max(0.0, 1.0 - resid / 1.5), 3),
                     "fit": "component_tls"})
    # dedupe: drop run-based segments whose midpoint lies within 2px of a
    # component segment's line (they describe the same drawn line)
    comp_segs = [s for s in segs if s.get("fit") == "component_tls"]
    if comp_segs:
        kept = []
        for s in segs:
            if s.get("fit") == "component_tls":
                kept.append(s)
                continue
            mx = (s["p0"][0] + s["p1"][0]) / 2.0
            my = (s["p0"][1] + s["p1"][1]) / 2.0
            dup = False
            for c in comp_segs:
                ax, ay = c["p0"]
                bx, by = c["p1"]
                vx, vy = bx - ax, by - ay
                ln2 = vx * vx + vy * vy or 1e-9
                t = max(0.0, min(1.0, ((mx - ax) * vx + (my - ay) * vy)
                                 / ln2))
                d = math.hypot(mx - (ax + t * vx), my - (ay + t * vy))
                if d < 2.5:
                    dup = True
                    break
            if not dup:
                kept.append(s)
        segs = kept
    return segs


def color_regions(pixels: Sequence[float], w: int, h: int,
                  bbox: Sequence[int], mask: bytearray,
                  levels: int = 6, min_area: int = 200) -> List[Dict]:
    """Quantized color connected components — component-candidate evidence
    (garment blocks, hair masses, accessories)."""
    x0, y0, bw, bh = bbox
    q: Dict[Tuple[int, int, int], int] = {}
    lab_of: Dict[int, int] = {}
    next_lab = 1
    regions: Dict[int, Dict] = {}
    for y in range(y0, min(y0 + bh, h)):
        for x in range(x0, min(x0 + bw, w)):
            i = y * w + x
            if not mask[i]:
                continue
            r, g, b = _rgb(pixels, i)
            key = (min(levels - 1, int(r * levels)),
                   min(levels - 1, int(g * levels)),
                   min(levels - 1, int(b * levels)))
            if key not in q:
                q[key] = next_lab
                next_lab += 1
            lab = q[key]
            c = regions.setdefault(lab, {"key": key, "area": 0,
                                         "min_x": x, "max_x": x,
                                         "min_y": y, "max_y": y,
                                         "sr": 0.0, "sg": 0.0, "sb": 0.0})
            c["area"] += 1
            c["min_x"] = min(c["min_x"], x)
            c["max_x"] = max(c["max_x"], x)
            c["min_y"] = min(c["min_y"], y)
            c["max_y"] = max(c["max_y"], y)
            c["sr"] += r
            c["sg"] += g
            c["sb"] += b
            lab_of[i] = lab
    # merge adjacent SAME-QUANTUM blobs (4-connectivity pass)
    merged: Dict[int, int] = {}

    def find(a: int) -> int:
        while merged.get(a, a) != a:
            merged[a] = merged.get(merged[a], merged[a])
            a = merged[a]
        return a

    for y in range(y0, min(y0 + bh, h)):
        for x in range(x0 + 1, min(x0 + bw, w)):
            i = y * w + x
            if i in lab_of and (i - 1) in lab_of:
                a, b = find(lab_of[i]), find(lab_of[i - 1])
                if a != b and regions[a]["key"] == regions[b]["key"]:
                    merged[b] = a
    for y in range(max(y0, 1), min(y0 + bh, h - 1)):
        for x in range(x0, min(x0 + bw, w)):
            i = y * w + x
            if i in lab_of and (i - w) in lab_of:
                a, b = find(lab_of[i]), find(lab_of[i - w])
                if a != b and regions[a]["key"] == regions[b]["key"]:
                    merged[b] = a
    groups: Dict[int, Dict] = {}
    for lab, c in regions.items():
        root = find(lab)
        g = groups.setdefault(root, {"area": 0, "min_x": c["min_x"],
                                     "max_x": c["max_x"],
                                     "min_y": c["min_y"],
                                     "max_y": c["max_y"],
                                     "sr": 0.0, "sg": 0.0, "sb": 0.0,
                                     "n": 0})
        g["area"] += c["area"]
        g["min_x"] = min(g["min_x"], c["min_x"])
        g["max_x"] = max(g["max_x"], c["max_x"])
        g["min_y"] = min(g["min_y"], c["min_y"])
        g["max_y"] = max(g["max_y"], c["max_y"])
        g["sr"] += c["sr"]
        g["sg"] += c["sg"]
        g["sb"] += c["sb"]
        g["n"] += 1
    out = []
    for g in groups.values():
        if g["area"] < min_area:
            continue
        out.append({
            "bbox": [g["min_x"], g["min_y"], g["max_x"] - g["min_x"] + 1,
                     g["max_y"] - g["min_y"] + 1],
            "area": g["area"],
            "mean_rgb": [round(g["sr"] / g["area"], 3),
                         round(g["sg"] / g["area"], 3),
                         round(g["sb"] / g["area"], 3)],
        })
    out.sort(key=lambda r: -r["area"])
    return out


def landmark_candidates(segments: List[Dict],
                        contours: List[List[Tuple[int, int]]],
                        max_points: int = 40) -> List[Dict]:
    """Line-segment intersections + simplified-contour corners."""
    pts: List[Dict] = []
    segs = segments[:120]
    for a in range(len(segs)):
        for b in range(a + 1, len(segs)):
            p = _intersect(segs[a], segs[b])
            if p:
                pts.append({"x": round(p[0], 1), "y": round(p[1], 1),
                            "kind": "line_intersection"})
    for loop in contours:
        for i in range(1, len(loop) - 1):
            (x0, y0), (x1, y1), (x2, y2) = loop[i - 1], loop[i], loop[i + 1]
            v1 = (x1 - x0, y1 - y0)
            v2 = (x2 - x1, y2 - y1)
            n1 = math.hypot(*v1) or 1e-9
            n2 = math.hypot(*v2) or 1e-9
            cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
            if cos < 0.7:  # direction change > ~45 deg
                pts.append({"x": float(x1), "y": float(y1),
                            "kind": "contour_corner"})
    # dedupe nearby points
    out: List[Dict] = []
    for p in pts:
        if not any(abs(p["x"] - q["x"]) < 3 and abs(p["y"] - q["y"]) < 3
                   for q in out):
            out.append(p)
        if len(out) >= max_points:
            break
    return out


def _intersect(a: Dict, b: Dict) -> Optional[Tuple[float, float]]:
    x1, y1 = a["p0"]
    x2, y2 = a["p1"]
    x3, y3 = b["p0"]
    x4, y4 = b["p1"]
    d = (x2 - x1) * (y4 - y3) - (y2 - y1) * (x4 - x3)
    if abs(d) < 1e-9:
        return None
    t = ((x3 - x1) * (y4 - y3) - (y3 - y1) * (x4 - x3)) / d
    u = ((x3 - x1) * (y2 - y1) - (y3 - y1) * (x2 - x1)) / d
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


def downscale(pixels: Sequence[float], w: int, h: int,
              max_dim: int = 640) -> Tuple[List[float], int, int, float]:
    """Nearest-neighbor downscale so the bounded CV pipeline stays a few
    seconds on main-thread-safe inputs. Returns (pixels, w, h, scale).
    Pixel values stay in the 0..1 float convention throughout."""
    scale = min(1.0, max_dim / max(w, h))
    if scale >= 1.0:
        return list(pixels), w, h, 1.0
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    out = [0.0] * (nw * nh * 4)
    for y in range(nh):
        sy = int(y / scale)
        for x in range(nw):
            sx = int(x / scale)
            src = (sy * w + sx) * 4
            dst = (y * nw + x) * 4
            out[dst:dst + 4] = pixels[src:src + 4]
    return out, nw, nh, scale


def vertical_color_bands(pixels: Sequence[float], w: int, h: int,
                         bbox: Sequence[int], mask: bytearray,
                         bg: Sequence[float], tol: float,
                         min_band_rows: int = 8,
                         levels: int = 5) -> List[Dict]:
    """Segment a region into vertical color bands by per-row dominant
    (median) foreground color.

    Thin wireframe lines are a small fraction of any row, so the row
    median is stable where per-pixel color components are not. Bands are
    runs of consecutive rows sharing a quantized dominant color; short
    runs merge into the taller neighbor. Returns per-band bbox/area/
    mean_rgb in ORIGINAL-image pixel space (scale-aware via caller).
    """
    x0, y0, bw, bh = (int(v) for v in bbox)
    y1 = min(y0 + bh, h)
    x1 = min(x0 + bw, w)
    rows: List[Tuple[int, List[float], int, int, int]] = []
    for y in range(y0, y1):
        xs = [x for x in range(x0, x1) if mask[y * w + x]]
        if len(xs) < 3:
            rows.append((y, [], 0, 0, 0))
            continue
        rs = sorted(pixels[(y * w + x) * 4] for x in xs)
        gs = sorted(pixels[(y * w + x) * 4 + 1] for x in xs)
        bs = sorted(pixels[(y * w + x) * 4 + 2] for x in xs)
        m = len(xs) // 2
        rows.append((y, [rs[m], gs[m], bs[m]], len(xs),
                     min(xs), max(xs)))
    # quantize and group consecutive equal-quantum rows
    bands: List[Dict] = []
    cur_key = None
    cur_rows: List[Tuple[int, List[float], int, int, int]] = []

    def flush():
        nonlocal cur_rows
        if not cur_rows:
            return
        ys = [r[0] for r in cur_rows]
        cols = [r[2] for r in cur_rows]
        xmins = [r[3] for r in cur_rows if r[3]]
        xmaxs = [r[4] for r in cur_rows if r[4]]
        rs = [r[1][0] for r in cur_rows if r[1]]
        gs = [r[1][1] for r in cur_rows if r[1]]
        bs = [r[1][2] for r in cur_rows if r[1]]
        bands.append({
            "rows": [min(ys), max(ys)],
            "area": sum(cols),
            "bbox": [min(xmins), min(ys),
                     max(xmaxs) - min(xmins) + 1, max(ys) - min(ys) + 1],
            "mean_rgb": [round(sum(rs) / len(rs), 3),
                         round(sum(gs) / len(gs), 3),
                         round(sum(bs) / len(bs), 3)],
        })
        cur_rows = []

    for row in rows:
        y, col, n, xmin, xmax = row
        if not col:
            key = None
        else:
            key = tuple(min(levels - 1, int(c * levels)) for c in col)
        if key is not None and key == cur_key:
            cur_rows.append(row)
        else:
            flush()
            cur_key = key
            if key is not None:
                cur_rows.append(row)
    flush()
    # merge short bands into the taller neighbor
    merged = True
    while merged and len(bands) > 1:
        merged = False
        for i, b in enumerate(bands):
            if b["bbox"][3] < min_band_rows:
                j = i - 1 if i > 0 else 1
                nb = bands[j]
                nb["bbox"] = [
                    min(nb["bbox"][0], b["bbox"][0]),
                    min(nb["bbox"][1], b["bbox"][1]),
                    max(nb["bbox"][0] + nb["bbox"][2],
                        b["bbox"][0] + b["bbox"][2])
                    - min(nb["bbox"][0], b["bbox"][0]),
                    max(nb["rows"][1], b["rows"][1])
                    - min(nb["rows"][0], b["rows"][0]) + 1]
                nb["area"] += b["area"]
                nb["rows"] = [min(nb["rows"][0], b["rows"][0]),
                              max(nb["rows"][1], b["rows"][1])]
                bands.pop(i)
                merged = True
                break
    return bands


def analyze_sheet(pixels: Sequence[float], w: int, h: int,
                  min_area: int = 400,
                  max_dim: int = 640) -> Dict:
    """Full bounded pipeline → structured observations (no geometry).

    Detection runs on a downscaled buffer (bounded runtime); all reported
    coordinates are in ORIGINAL-image pixel space (scale factor included).
    """
    small, sw, sh, scale = downscale(pixels, w, h, max_dim)
    bg = detect_background(small, sw, sh)
    mask = foreground_mask(small, sw, sh, bg["rgb"], bg["tolerance"])
    comps = connected_components(mask, sw, sh, min_area=min_area)
    inv = 1.0 / scale
    # split merged components at column-density valleys (touching views)
    boxes: List[List[int]] = []
    owners: List[int] = []
    for c in comps:
        for bb in split_valleys(mask, sw, sh, c["bbox"]):
            boxes.append(bb)
            owners.append(c["label"])
    pseudo = []
    for bb, lab in zip(boxes, owners):
        bx, by, bw, bh = bb
        area = sum(mask[y * sw + x] for y in range(by, by + bh)
                   for x in range(bx, bx + bw))
        pseudo.append({"label": lab, "bbox": bb, "area": area})
    views = classify_views(pseudo, sw, sh)
    result = {
        "size": [w, h],
        "analysis_size": [sw, sh],
        "scale": round(scale, 4),
        "background": bg,
        "regions": [],
        "provenance": "deterministic_cv",
        "honesty_note": ("view roles and wireframe segments are ranked "
                         "hypotheses with explicit uncertainty; nothing "
                         "here is authoritative topology or a verified "
                         "observation of a 3D model"),
    }
    for c, v in zip(pseudo, views):
        bx, by, bw, bh = c["bbox"]
        full_bbox = [int(bx * inv), int(by * inv),
                     max(1, int(bw * inv)), max(1, int(bh * inv))]
        entry = {"bbox": full_bbox, "area": c["area"],
                 "centroid": [round((bx + bw / 2.0) * inv, 1),
                              round((by + bh / 2.0) * inv, 1)],
                 "classification": v}
        entry["contours"] = [
            [[int(px * inv), int(py * inv)] for px, py in loop]
            for loop in extract_contours(mask, sw, sh, c["bbox"])]
        entry["wireframe_segments"] = wireframe_candidates(
            pixels, w, h, full_bbox, bg=bg["rgb"], bg_tol=bg["tolerance"])
        entry["color_regions"] = [
            {**r, "bbox": [int(r["bbox"][0] * inv), int(r["bbox"][1] * inv),
                           max(1, int(r["bbox"][2] * inv)),
                           max(1, int(r["bbox"][3] * inv))]}
            for r in color_regions(small, sw, sh, c["bbox"], mask)]
        entry["landmark_candidates"] = landmark_candidates(
            entry["wireframe_segments"], entry["contours"])
        result["regions"].append(entry)
    return result