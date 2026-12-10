"""Objective geometry metrics — pure python.

Measured, not judged: proportions, mirror symmetry, closedness. The harness
prefers these numbers over subjective visual claims wherever possible.
"""

from __future__ import annotations

import math
from typing import List, Sequence


def bounding_box(positions: Sequence[float]) -> dict:
    n = len(positions) // 3
    if n == 0:
        return {"min": None, "max": None, "size": None, "center": None}
    mn = [float("inf")] * 3
    mx = [float("-inf")] * 3
    for i in range(n):
        for k in range(3):
            v = positions[3 * i + k]
            mn[k] = min(mn[k], v)
            mx[k] = max(mx[k], v)
    size = [mx[k] - mn[k] for k in range(3)]
    center = [(mx[k] + mn[k]) / 2.0 for k in range(3)]
    return {
        "min": [round(v, 6) for v in mn],
        "max": [round(v, 6) for v in mx],
        "size": [round(v, 6) for v in size],
        "center": [round(v, 6) for v in center],
    }


def proportions(positions: Sequence[float]) -> dict:
    """Axis ratios relative to the largest axis dimension."""
    bb = bounding_box(positions)
    if bb["size"] is None:
        return {}
    size = bb["size"]
    largest = max(size)
    if largest <= 1e-12:
        return {"x:y:z": None}
    return {
        "x:y:z": [round(s / largest, 4) for s in size],
        "tallest_axis": "xyz"[size.index(largest)],
    }


def mesh_volume_and_area(positions: Sequence[float], triangles: Sequence[Sequence[int]]) -> dict:
    """Signed tetrahedron volume + surface area from a triangle soup."""
    vol6 = 0.0
    area = 0.0
    for tri in triangles:
        a, b, c = (positions[3 * tri[0]:3 * tri[0] + 3],
                   positions[3 * tri[1]:3 * tri[1] + 3],
                   positions[3 * tri[2]:3 * tri[2] + 3])
        cross = (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )
        area += 0.5 * math.sqrt(cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2)
        vol6 += (a[0] * (b[1] * c[2] - b[2] * c[1])
                 - a[1] * (b[0] * c[2] - b[2] * c[0])
                 + a[2] * (b[0] * c[1] - b[1] * c[0]))
    volume = vol6 / 6.0
    return {"volume": round(abs(volume), 6), "signed_volume": round(volume, 6),
            "surface_area": round(area, 6)}


def mirror_symmetry(positions: Sequence[float], axis: str = "x",
                    quantization: float = 0.01) -> dict:
    """Fraction of vertices whose mirror across an axis plane has a match.

    O(n) using a quantized spatial hash. Symmetry error = 1 - matched fraction.
    `quantization` is the bucket size in world units.
    """
    n = len(positions) // 3
    if n == 0:
        return {"axis": axis, "symmetry_score": None}
    ai = {"x": 0, "y": 1, "z": 2}[axis]
    others = [k for k in range(3) if k != ai]

    def key(px: float, py: float, pz: float, sign: float) -> tuple:
        coords = [px, py, pz]
        coords[ai] *= sign
        return tuple(round(c / quantization) for c in coords)

    buckets: dict = {}
    for i in range(n):
        k = key(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2], 1.0)
        buckets.setdefault(k, 0)
        buckets[k] += 1

    matched = 0
    for i in range(n):
        k = key(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2], -1.0)
        if buckets.get(k, 0) > 0:
            matched += 1
    score = matched / n
    return {
        "axis": axis,
        "symmetry_score": round(score, 4),
        "symmetry_error": round(1.0 - score, 4),
        "quantization": quantization,
    }