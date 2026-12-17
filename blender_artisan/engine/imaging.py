"""Render-output sanity metrics — pure python.

Operates on flat RGBA pixel buffers (floats or ints; both are normalized
to 0..1). Used by the diagnostic renderer's self-checks and by the visual
test suites so that "the render is not empty/clipped/unlit" is *measured*,
not eyeballed.

These metrics establish mechanical properties only: foreground presence,
framing margins, foreground/background separation, unlit-region area, and
silhouette connectivity. They do **not** establish anatomical likeness or
artistic quality — no metric here can tell a good head from a bad one.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple


def _norm(pixel: float) -> float:
    return pixel / 255.0 if pixel > 1.0 else pixel


def analyze(pixels: Sequence[float], width: int, height: int,
            alpha_threshold: float = 0.02,
            dark_threshold: float = 0.05) -> dict:
    """Measure foreground coverage, bounds, border contact, unlit area and
    silhouette connectivity of an RGBA buffer.

    `pixels` is flat row-major RGBA (any row order; geometry of the result
    does not depend on it). Returns a dict with:
      foreground_fraction   fraction of pixels with alpha above threshold
      foreground_bbox       [x0, y0, x1, y1] inclusive pixel bounds, or None
      touches_border        True when the foreground bbox reaches an edge
      dark_foreground_fraction  fraction of *foreground* pixels that are
                            near-black in RGB (unlit surface ≈ invisible
                            against a transparent/black background)
      components            count of 4-connected foreground regions
      size                  [width, height]
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size {width}x{height}")
    n = width * height
    if len(pixels) < n * 4:
        raise ValueError(f"pixel buffer too small: {len(pixels)} < {n * 4}")

    mask = bytearray(n)
    fg_count = 0
    dark_count = 0
    for i in range(n):
        a = _norm(pixels[4 * i + 3])
        if a >= alpha_threshold:
            mask[i] = 1
            fg_count += 1
            r = _norm(pixels[4 * i])
            g = _norm(pixels[4 * i + 1])
            b = _norm(pixels[4 * i + 2])
            if r < dark_threshold and g < dark_threshold and b < dark_threshold:
                dark_count += 1

    result: Dict[str, object] = {
        "size": [width, height],
        "foreground_fraction": round(fg_count / n, 5) if n else 0.0,
        "foreground_bbox": None,
        "touches_border": False,
        "dark_foreground_fraction": (round(dark_count / fg_count, 5)
                                     if fg_count else 0.0),
        "components": 0,
    }
    if fg_count == 0:
        return result

    # bounding box
    x0, y0 = width, height
    x1, y1 = -1, -1
    for i in range(n):
        if mask[i]:
            y, x = divmod(i, width)
            if x < x0:
                x0 = x
            if x > x1:
                x1 = x
            if y < y0:
                y0 = y
            if y > y1:
                y1 = y
    result["foreground_bbox"] = [x0, y0, x1, y1]
    result["touches_border"] = (x0 == 0 or y0 == 0 or x1 == width - 1
                                or y1 == height - 1)

    # 4-connected component count (iterative flood fill; no recursion)
    components = 0
    seen = bytearray(n)
    for start in range(n):
        if not mask[start] or seen[start]:
            continue
        components += 1
        stack = [start]
        seen[start] = 1
        while stack:
            i = stack.pop()
            x, y = divmod(i, width)
            if x > 0:
                j = i - 1
                if mask[j] and not seen[j]:
                    seen[j] = 1
                    stack.append(j)
            if x < width - 1:
                j = i + 1
                if mask[j] and not seen[j]:
                    seen[j] = 1
                    stack.append(j)
            if y > 0:
                j = i - width
                if mask[j] and not seen[j]:
                    seen[j] = 1
                    stack.append(j)
            if y < height - 1:
                j = i + width
                if mask[j] and not seen[j]:
                    seen[j] = 1
                    stack.append(j)
    result["components"] = components
    return result


def bbox_within(inner: Optional[Sequence[float]], outer: Sequence[float],
                tolerance: float = 2.0) -> bool:
    """True when `inner` pixel bbox lies inside `outer` expanded by
    `tolerance` pixels (or inner is None)."""
    if inner is None:
        return True
    ox0, oy0, ox1, oy1 = outer
    ix0, iy0, ix1, iy1 = inner
    return (ix0 >= ox0 - tolerance and iy0 >= oy0 - tolerance
            and ix1 <= ox1 + tolerance and iy1 <= oy1 + tolerance)