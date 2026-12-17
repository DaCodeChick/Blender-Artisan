"""Localized rigid transforms — pure python.

Translate / rotate / scale applied to an explicit set of vertex indices
(the region is chosen by a spatial selector upstream, never by unstable
indices carried across operations). Rotation uses Rodrigues' formula about
an arbitrary axis through an arbitrary pivot; all math is deterministic.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]
VALID_MODES = ("translate", "rotate", "scale")


def _as_vec3(value, name: str) -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-number array, got {value!r}")
    out = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{name} must contain finite numbers, got {value!r}")
        out.append(float(v))
    return (out[0], out[1], out[2])


def _unit(v: Vec3, name: str) -> Vec3:
    length = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    if length < 1e-12:
        raise ValueError(f"{name} must be non-zero, got {v!r}")
    return (v[0] / length, v[1] / length, v[2] / length)


def rotate_point(p: Vec3, pivot: Vec3, axis: Vec3, angle_rad: float) -> Vec3:
    """Rodrigues rotation of p about the axis through pivot."""
    ux, uy, uz = axis
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    d = p[0] - pivot[0], p[1] - pivot[1], p[2] - pivot[2]
    dot = ux * d[0] + uy * d[1] + uz * d[2]
    cross = (uy * d[2] - uz * d[1], uz * d[0] - ux * d[2], ux * d[1] - uy * d[0])
    return (
        pivot[0] + d[0] * c + cross[0] * s + ux * dot * (1 - c),
        pivot[1] + d[1] * c + cross[1] * s + uy * dot * (1 - c),
        pivot[2] + d[2] * c + cross[2] * s + uz * dot * (1 - c),
    )


def transform_vertices(positions: Sequence[float], indices: Sequence[int],
                       mode: str,
                       vector: Optional[Sequence[float]] = None,
                       angle_deg: float = 0.0,
                       axis: Sequence[float] = (0.0, 0.0, 1.0),
                       scale: float = 1.0,
                       pivot: Sequence[float] = (0.0, 0.0, 0.0)) -> dict:
    """Apply a rigid transform to the selected vertices.

    Returns {"positions": new flat list, "moved": int, "max_displacement":
    float}. Vertices outside `indices` are copied unchanged.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    n = len(positions) // 3
    out = list(positions)
    if not indices:
        return {"positions": out, "moved": 0, "max_displacement": 0.0}
    for i in indices:
        if not (0 <= i < n):
            raise ValueError(f"vertex index {i} out of range (n={n})")

    if mode == "translate":
        if vector is None:
            raise ValueError("translate mode requires 'vector'")
        v = _as_vec3(vector, "vector")
        for i in indices:
            px, py, pz = positions[3 * i:3 * i + 3]
            out[3 * i:3 * i + 3] = (px + v[0], py + v[1], pz + v[2])
    elif mode == "rotate":
        axis_u = _unit(_as_vec3(axis, "axis"), "axis")
        piv = _as_vec3(pivot, "pivot")
        if angle_deg == 0.0:
            return {"positions": out, "moved": 0, "max_displacement": 0.0}
        ang = math.radians(angle_deg)
        for i in indices:
            p = tuple(positions[3 * i:3 * i + 3])
            q = rotate_point(p, piv, axis_u, ang)
            out[3 * i:3 * i + 3] = q
    else:  # scale
        if scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale}")
        piv = _as_vec3(pivot, "pivot")
        if scale == 1.0:
            return {"positions": out, "moved": 0, "max_displacement": 0.0}
        for i in indices:
            p = tuple(positions[3 * i:3 * i + 3])
            q = tuple(piv[k] + (p[k] - piv[k]) * scale for k in range(3))
            out[3 * i:3 * i + 3] = q

    moved = 0
    max_disp = 0.0
    for i in indices:
        d2 = sum((out[3 * i + k] - positions[3 * i + k]) ** 2 for k in range(3))
        if d2 > 1e-24:
            moved += 1
            max_disp = max(max_disp, math.sqrt(d2))
    return {"positions": out, "moved": moved,
            "max_displacement": round(max_disp, 6)}