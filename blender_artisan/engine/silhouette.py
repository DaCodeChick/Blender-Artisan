"""Silhouette extraction and comparison — pure python.

Masks are flat bytearray grids (1 = foreground, 0 = background) with
row-major indexing `y * width + x`, y growing downwards (raster
convention). Pixel buffers are flat RGBA sequences.

Honesty rules encoded here:
  * background is never guessed: alpha-based extraction requires real
    alpha, solid-background extraction requires an explicit background
    color — dark pixels are NOT assumed to be background;
  * a silhouette match does not establish 3D shape correctness; a single
    projection cannot uniquely determine a 3D model;
  * comparison reports what is missing (reference-only mass) and what is
    excessive (model-only mass) instead of a single pass/fail.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple


class SilhouetteError(ValueError):
    pass


def _check_size(w: int, h: int) -> None:
    if w <= 0 or h <= 0:
        raise SilhouetteError(f"invalid image size {w}x{h}")


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------

def mask_from_alpha(pixels: Sequence[float], width: int, height: int,
                    alpha_threshold: float = 0.5) -> bytearray:
    """Foreground mask from real alpha. Antialiasing is handled by the
    threshold: edge pixels with partial alpha above/below it are included/
    excluded consistently. Images without alpha must use explicit mask or
    solid-background extraction instead."""
    _check_size(width, height)
    if not 0.0 <= alpha_threshold <= 1.0:
        raise SilhouetteError("alpha_threshold must be 0..1")
    n = width * height
    if len(pixels) < n * 4:
        raise SilhouetteError("pixel buffer too small")
    mask = bytearray(n)
    for i in range(n):
        a = pixels[4 * i + 3]
        if a > 255.0:
            a /= 255.0
        if a >= alpha_threshold:
            mask[i] = 1
    return mask


def mask_from_solid_background(pixels: Sequence[float], width: int,
                               height: int, background_rgb: Sequence[float],
                               tolerance: float = 0.08) -> bytearray:
    """Foreground mask for an opaque image with a *known* flat background.
    `background_rgb` is required — there is no default, because dark or
    white backgrounds must never be inferred."""
    _check_size(width, height)
    if background_rgb is None or len(background_rgb) != 3:
        raise SilhouetteError(
            "solid-background extraction requires an explicit "
            "background_rgb; ambiguous foregrounds must use an explicit mask")
    bg = [c / 255.0 if c > 1.0 else float(c) for c in background_rgb]
    n = width * height
    if len(pixels) < n * 4:
        raise SilhouetteError("pixel buffer too small")
    mask = bytearray(n)
    for i in range(n):
        r = pixels[4 * i] / 255.0 if pixels[4 * i] > 1.0 else pixels[4 * i]
        g = pixels[4 * i + 1] / 255.0 if pixels[4 * i + 1] > 1.0 \
            else pixels[4 * i + 1]
        b = pixels[4 * i + 2] / 255.0 if pixels[4 * i + 2] > 1.0 \
            else pixels[4 * i + 2]
        if (abs(r - bg[0]) > tolerance or abs(g - bg[1]) > tolerance
                or abs(b - bg[2]) > tolerance):
            mask[i] = 1
    return mask


def mask_to_rgba(mask: bytearray, width: int, height: int) -> List[float]:
    """Flat RGBA buffer (white opaque fg, transparent bg) for saving a mask
    as a PNG."""
    _check_size(width, height)
    if len(mask) != width * height:
        raise SilhouetteError("mask size mismatch")
    out = [0.0] * (width * height * 4)
    for i in range(width * height):
        if mask[i]:
            out[4 * i:4 * i + 4] = [1.0, 1.0, 1.0, 1.0]
    return out


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def area(mask: bytearray) -> int:
    return sum(mask)


def centroid(mask: bytearray, width: int, height: int) -> Tuple[float, float]:
    _check_size(width, height)
    sx = sy = 0
    cnt = 0
    for y in range(height):
        row = y * width
        for x in range(width):
            if mask[row + x]:
                sx += x
                sy += y
                cnt += 1
    if cnt == 0:
        return (float(width) / 2, float(height) / 2)
    return (sx / cnt, sy / cnt)


def bbox(mask: bytearray, width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    _check_size(width, height)
    x0 = y0 = 10 ** 9
    x1 = y1 = -1
    for y in range(height):
        row = y * width
        for x in range(width):
            if mask[row + x]:
                if x < x0:
                    x0 = x
                if x > x1:
                    x1 = x
                if y < y0:
                    y0 = y
                if y > y1:
                    y1 = y
    if x1 < 0:
        return None
    return (x0, y0, x1, y1)


def boundary_pixels(mask: bytearray, width: int, height: int) -> List[Tuple[int, int]]:
    _check_size(width, height)
    out = []
    for y in range(height):
        row = y * width
        for x in range(width):
            if not mask[row + x]:
                continue
            if (x == 0 or not mask[row + x - 1]
                    or x == width - 1 or not mask[row + x + 1]
                    or y == 0 or not mask[row - width + x]
                    or y == height - 1 or not mask[row + width + x]):
                out.append((x, y))
    return out


def _distance_transform(mask: bytearray, width: int, height: int,
                        sources: Sequence[Tuple[int, int]]) -> List[float]:
    """Multi-source BFS (city-block) distance from `sources`."""
    n = width * height
    dist = [-1.0] * n
    q = deque()
    for (x, y) in sources:
        i = y * width + x
        if dist[i] < 0:
            dist[i] = 0.0
            q.append((x, y))
    while q:
        x, y = q.popleft()
        d = dist[y * width + x] + 1.0
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < width and 0 <= ny < height:
                j = ny * width + nx
                if dist[j] < 0:
                    dist[j] = d
                    q.append((nx, ny))
    return dist


def boundary_distance_stats(mask_a: bytearray, mask_b: bytearray,
                            width: int, height: int) -> dict:
    """Symmetric boundary distance: for each boundary pixel of each mask,
    distance to the nearest boundary pixel of the other mask."""
    ba = boundary_pixels(mask_a, width, height)
    bb = boundary_pixels(mask_b, width, height)
    if not ba or not bb:
        return {"mean_a_to_b": None, "mean_b_to_a": None, "max": None}
    dt_a = _distance_transform(mask_a, width, height, ba)
    dt_b = _distance_transform(mask_b, width, height, bb)
    a_to_b = [dt_b[y * width + x] for (x, y) in ba]
    b_to_a = [dt_a[y * width + x] for (x, y) in bb]
    allv = a_to_b + b_to_a
    return {
        "mean_a_to_b": round(sum(a_to_b) / len(a_to_b), 4),
        "mean_b_to_a": round(sum(b_to_a) / len(b_to_a), 4),
        "max": round(max(allv), 4),
    }


def iou(mask_a: bytearray, mask_b: bytearray) -> Optional[float]:
    if len(mask_a) != len(mask_b):
        raise SilhouetteError("mask size mismatch")
    inter = 0
    union = 0
    for a, b in zip(mask_a, mask_b):
        if a and b:
            inter += 1
            union += 1
        elif a or b:
            union += 1
    if union == 0:
        return None
    return round(inter / union, 6)


def normalize_mask(mask: bytearray, width: int, height: int,
                   ref_mask: bytearray, ref_w: int, ref_h: int) -> bytearray:
    """Translate + uniformly scale `mask` so its centroid matches
    `ref_mask`'s and its sqrt-area matches (nearest-neighbor resample).
    Removes translation/scale error before comparison; shape error remains."""
    _check_size(width, height)
    a_src = area(mask)
    a_ref = area(ref_mask)
    if a_src == 0 or a_ref == 0:
        raise SilhouetteError("cannot normalize an empty mask")
    cx, cy = centroid(mask, width, height)
    rx, ry = centroid(ref_mask, ref_w, ref_h)
    scale = math.sqrt(a_ref / a_src)
    out = bytearray(ref_w * ref_h)
    for y in range(ref_h):
        for x in range(ref_w):
            sx = int(round(cx + (x - rx) / scale))
            sy = int(round(cy + (y - ry) / scale))
            if 0 <= sx < width and 0 <= sy < height:
                out[y * ref_w + x] = mask[sy * width + sx]
    return out


def region_breakdown(mask_a: bytearray, mask_b: bytearray, width: int,
                     height: int, grid: int = 4) -> List[dict]:
    """Per-cell IoU over a grid — per-region comparison support."""
    out = []
    ch = height // grid
    cw = width // grid
    for gy in range(grid):
        for gx in range(grid):
            x0, y0 = gx * cw, gy * ch
            x1 = x0 + cw if gx < grid - 1 else width
            y1 = y0 + ch if gy < grid - 1 else height
            a = bytearray()
            b = bytearray()
            for y in range(y0, y1):
                for x in range(x0, x1):
                    a.append(mask_a[y * width + x])
                    b.append(mask_b[y * width + x])
            out.append({"cell": [gx, gy], "iou": iou(a, b)})
    return out


def diff_rgba(mask_ref: bytearray, mask_model: bytearray, width: int,
              height: int) -> List[float]:
    """Difference visualization: gray = match, red = reference-only mass
    (missing), blue = model-only mass (excessive), transparent bg."""
    _check_size(width, height)
    out = [0.0] * (width * height * 4)
    for i in range(width * height):
        a = mask_ref[i]
        b = mask_model[i]
        if a and b:
            out[4 * i:4 * i + 4] = [0.55, 0.55, 0.55, 1.0]
        elif a:
            out[4 * i:4 * i + 4] = [0.9, 0.15, 0.15, 1.0]
        elif b:
            out[4 * i:4 * i + 4] = [0.15, 0.3, 0.9, 1.0]
    return out


def compare_silhouettes(mask_ref: bytearray, mask_model: bytearray,
                        width: int, height: int,
                        normalized: bool = False) -> dict:
    """Full comparison: IoU, missing/excessive mass, boundary distance,
    per-region breakdown, and a diff buffer.

    `reference` is the first argument (target); model-only mass is
    excessive, reference-only mass is missing. A high IoU is *necessary*
    but not sufficient evidence of 3D correctness.
    """
    if len(mask_ref) != width * height or len(mask_model) != width * height:
        raise SilhouetteError("mask size mismatch")
    work = mask_model
    if normalized:
        work = normalize_mask(mask_model, width, height, mask_ref,
                              width, height)
    a_ref = area(mask_ref)
    inter = 0
    ref_only = 0
    model_only = 0
    for a, b in zip(mask_ref, work):
        if a and b:
            inter += 1
        elif a:
            ref_only += 1
        elif b:
            model_only += 1
    union = a_ref + model_only
    result = {
        "normalized": normalized,
        "iou": (round(inter / union, 6) if union else None),
        "missing_fraction": (round(ref_only / a_ref, 6) if a_ref else None),
        "excess_fraction": (round(model_only / a_ref, 6) if a_ref else None),
        "boundary": boundary_distance_stats(mask_ref, work, width, height),
        "regions": region_breakdown(mask_ref, work, width, height),
    }
    result["diff_rgba"] = diff_rgba(mask_ref, work, width, height)
    return result


# ---------------------------------------------------------------------------
# projected mesh silhouettes
# ---------------------------------------------------------------------------

def _cross2(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _point_in_tri2(p, a, b, c, eps: float = 1e-12) -> bool:
    d1 = _cross2(a, b, p)
    d2 = _cross2(b, c, p)
    d3 = _cross2(c, a, p)
    has_neg = (d1 < -eps) or (d2 < -eps) or (d3 < -eps)
    has_pos = (d1 > eps) or (d2 > eps) or (d3 > eps)
    return not (has_neg and has_pos)


def _triangulate_polygon(poly: Sequence[Sequence[float]]) -> List[Tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple 2D polygon.

    Fan triangulation is invalid for non-convex polygons (it paints over
    concavities); ear clipping is exact for simple polygons. Degenerate
    input falls back to a fan rather than raising: a silhouette rasterizer
    must not crash on malformed geometry, and the fallback is documented.
    """
    n = len(poly)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    area = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    idx = list(range(n))
    if area < 0.0:
        idx.reverse()
    tris: List[Tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        m = len(idx)
        clipped = False
        for i in range(m):
            a, b, c = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            pa, pb, pc = poly[a], poly[b], poly[c]
            if _cross2(pa, pb, pc) <= 1e-12:
                continue  # reflex or degenerate corner: not an ear
            if any(_point_in_tri2(poly[k], pa, pb, pc)
                   for k in idx if k not in (a, b, c)):
                continue
            tris.append((a, b, c))
            idx.pop(i)
            clipped = True
            break
        if not clipped:
            tris.extend((idx[0], idx[i], idx[i + 1])
                        for i in range(1, len(idx) - 1))
            idx = []
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris

def project_mesh_silhouette(positions: Sequence[float],
                            faces: Sequence[Sequence[int]],
                            projection: str = "orthographic",
                            resolution: object = 256,
                            calib: Optional[dict] = None,
                            camera: Optional[dict] = None,
                            margin: float = 0.08) -> bytearray:
    """Rasterize the mesh silhouette into a mask.

    ``resolution`` is either an int (square ``res x res`` buffer, the
    historical behaviour) or a ``(width, height)`` tuple for a
    non-square frame. Non-square frames matter: the exact-calibration
    mapping places world points at their true reference pixel rows, so
    a square buffer smaller than a tall reference truncates everything
    below the buffer height (observed on 309x688 sheet crops: content
    at 602-688px vanished at res=309 but landed correctly at res=688).
    Passing the reference's true ``(w, h)`` keeps the projection in the
    reference's pixel space without truncation or resampling.

    Two pixel mappings are supported:

    * **exact calibration** — when an orthographic `calib` carries
      `world_per_pixel` and `origin_px`, world points map through the
      calibration exactly (inverse of `coords.ortho_world_to_image`), so
      the mask shares the reference image's pixel space and IoU/compare
      results validate the calibration itself. Mask rows follow the same
      bottom-up order as Blender image pixel buffers (row 0 = bottom).
    * **auto-fit** — otherwise the projected bounds are fitted to the
      frame with `margin`; useful for shape-only comparisons where the
      framing is irrelevant (and what `compare_silhouettes(normalized=True)`
      aligns anyway).

    orthographic: `calib` supplies u_axis/d_axis (or defaults to the XY
    plane axes when omitted via calib=None -> u=+X, d=+Y).
    perspective: `camera` = {position[3], forward[3], up[3], fov_deg};
    triangles with any vertex behind the camera plane are skipped (a
    documented limitation, not a silent correction).
    """
    if isinstance(resolution, (tuple, list)):
        res_w, res_h = int(resolution[0]), int(resolution[1])
    else:
        res_w = res_h = int(resolution)
    _check_size(res_w, res_h)
    if not positions:
        raise SilhouetteError("empty mesh")
    n_verts = len(positions) // 3
    if projection == "orthographic":
        u = (1.0, 0.0, 0.0)
        d = (0.0, 1.0, 0.0)
        if calib is not None:
            if calib.get("projection", "unknown") != "orthographic":
                raise SilhouetteError(
                    "refusing to project perspective/unknown calibration "
                    "orthographically")
            u = tuple(calib["u_axis"])
            d = tuple(calib["d_axis"])
        pts = []
        for i in range(n_verts):
            x = positions[3 * i]
            y = positions[3 * i + 1]
            z = positions[3 * i + 2]
            pts.append((x * u[0] + y * u[1] + z * u[2],
                        x * d[0] + y * d[1] + z * d[2]))
    elif projection == "perspective":
        if not camera:
            raise SilhouetteError("perspective projection requires camera")
        pos = tuple(camera["position"])
        fwd = tuple(camera["forward"])
        up = tuple(camera.get("up", (0.0, 0.0, 1.0)))
        fov = float(camera.get("fov_deg", 45.0))
        fn = math.sqrt(sum(c * c for c in fwd))
        f = tuple(c / fn for c in fwd)
        r = (f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2],
             f[0] * up[1] - f[1] * up[0])
        rn = math.sqrt(sum(c * c for c in r))
        r = tuple(c / rn for c in r)
        tu = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2],
              r[0] * f[1] - r[1] * f[0])
        tan_half = math.tan(math.radians(fov) / 2.0)
        pts = []
        for i in range(n_verts):
            dx = positions[3 * i] - pos[0]
            dy = positions[3 * i + 1] - pos[1]
            dz = positions[3 * i + 2] - pos[2]
            zc = dx * f[0] + dy * f[1] + dz * f[2]
            if zc <= 1e-6:
                pts.append(None)
                continue
            xc = dx * r[0] + dy * r[1] + dz * r[2]
            yc = dx * tu[0] + dy * tu[1] + dz * tu[2]
            pts.append((xc / (zc * tan_half), yc / (zc * tan_half)))
    else:
        raise SilhouetteError(f"projection {projection!r} unsupported")

    finite = [p for p in pts if p is not None]
    if not finite:
        raise SilhouetteError("all vertices behind camera plane")

    wpp = calib.get("world_per_pixel") if calib else None
    origin_px = calib.get("origin_px") if calib else None
    exact = (projection == "orthographic" and wpp is not None
             and origin_px is not None and float(wpp) > 0)
    if exact:
        # calibration-exact mapping; mask rows are bottom-up like Blender
        # image pixel buffers, so image-down (d axis) maps to -row
        s = float(wpp)
        ox, oy = float(origin_px[0]), float(origin_px[1])
        ow = calib.get("origin_world") or (0.0, 0.0, 0.0)
        ax_u = tuple(calib["u_axis"])
        ax_d = tuple(calib["d_axis"])
        base_u = sum(ow[k] * ax_u[k] for k in range(3))
        base_d = sum(ow[k] * ax_d[k] for k in range(3))

        def to_px(p):
            return (ox + (p[0] - base_u) / s,
                    (res_h - 1) - (oy + (p[1] - base_d) / s))
    else:
        xs = [p[0] for p in finite]
        ys = [p[1] for p in finite]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(max_x - min_x, 1e-9)
        span_y = max(max_y - min_y, 1e-9)
        scale = (min(res_w, res_h) * (1.0 - 2.0 * margin)
                 / max(span_x, span_y))
        off_x = (res_w - span_x * scale) / 2.0 - min_x * scale
        off_y = (res_h - span_y * scale) / 2.0 - min_y * scale

        def to_px(p):
            return (p[0] * scale + off_x, p[1] * scale + off_y)

    mask = bytearray(res_w * res_h)
    for face in faces:
        if len(face) < 3:
            continue
        poly2d = [pts[i] for i in face]
        if any(p is None for p in poly2d):
            continue
        # ear-clipped triangulation: fan triangulation would paint over
        # concavities of non-convex caps (observed on L-shaped profiles)
        for (ia, ib, ic) in _triangulate_polygon(poly2d):
            tri = [poly2d[ia], poly2d[ib], poly2d[ic]]
            if any(p is None for p in tri):
                continue
            px = [to_px(p) for p in tri]
            x0 = max(int(min(p[0] for p in px)), 0)
            x1 = min(int(max(p[0] for p in px)) + 1, res_w - 1)
            y0 = max(int(min(p[1] for p in px)), 0)
            y1 = min(int(max(p[1] for p in px)) + 1, res_h - 1)
            (ax, ay), (bx, by), (cx, cy) = px
            denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(denom) < 1e-12:
                continue
            for y in range(y0, y1 + 1):
                row = y * res_w
                for x in range(x0, x1 + 1):
                    # 2x2 supersampled coverage: a pixel is foreground when
                    # >= half its area is inside, matching the >=0.5-alpha
                    # threshold used for rendered reference masks
                    hits = 0
                    for sy in (0.25, 0.75):
                        py = y + sy
                        for sx in (0.25, 0.75):
                            pxr = x + sx
                            l1 = ((pxr - cx) * (by - cy)
                                  + (py - cy) * (cx - bx)) / denom
                            l2 = ((pxr - ax) * (cy - ay)
                                  - (py - ay) * (cx - ax)) / denom
                            l3 = 1.0 - l1 - l2
                            if l1 >= 0.0 and l2 >= 0.0 and l3 >= 0.0:
                                hits += 1
                    if hits >= 2:
                        mask[row + x] = 1
    return mask