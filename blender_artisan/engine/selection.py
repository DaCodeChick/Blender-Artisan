"""Stable spatial selectors — pure python.

Selectors identify mesh regions by *geometry*, never by vertex/face indices:
indices shift under every topology-changing operation, spatial regions do
not. Every region-editing operation takes a selector so the same intent
("the faces near the chin") survives refinement passes.

Selector kinds:
    {"kind": "sphere", "center": [x, y, z], "radius": r}
    {"kind": "box", "min": [x, y, z], "max": [x, y, z]}

Optional face-only filters (applied by `select_faces`, ignored elsewhere):
    "normal_direction": [x, y, z]  keep faces whose normal points this way
    "min_dot": float               minimum dot(normal, direction) to keep

All functions take flat position lists (`[x0,y0,z0, x1,y1,z1, ...]`) and
return index lists or stats dicts. No bpy.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

VALID_KINDS = ("sphere", "box")


def _as_vec3(value, name: str) -> Tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-number array, got {value!r}")
    out = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name} must contain numbers, got {value!r}")
        out.append(float(v))
    return (out[0], out[1], out[2])


def validate_selector(sel: dict) -> dict:
    """Normalize and validate a selector dict. Raises ValueError with a
    precise message on any structural problem."""
    if not isinstance(sel, dict):
        raise ValueError(f"selector must be an object, got {type(sel).__name__}")
    kind = sel.get("kind")
    if kind not in VALID_KINDS:
        raise ValueError(f"selector kind must be one of {VALID_KINDS}, got {kind!r}")
    out: Dict[str, object] = {"kind": kind}
    if kind == "sphere":
        if "center" not in sel:
            raise ValueError("sphere selector requires 'center'")
        if "radius" not in sel:
            raise ValueError("sphere selector requires 'radius'")
        center = _as_vec3(sel["center"], "selector.center")
        radius = sel["radius"]
        if isinstance(radius, bool) or not isinstance(radius, (int, float)):
            raise ValueError(f"selector.radius must be a number, got {radius!r}")
        radius = float(radius)
        if radius <= 0.0:
            raise ValueError(f"selector.radius must be > 0, got {radius}")
        out["center"] = center
        out["radius"] = radius
    else:  # box
        if "min" not in sel or "max" not in sel:
            raise ValueError("box selector requires 'min' and 'max'")
        lo = _as_vec3(sel["min"], "selector.min")
        hi = _as_vec3(sel["max"], "selector.max")
        for k in range(3):
            if lo[k] > hi[k]:
                raise ValueError(
                    f"selector.min must be <= selector.max per axis "
                    f"(axis {k}: {lo[k]} > {hi[k]})")
        out["min"] = lo
        out["max"] = hi
    # optional face-normal filter
    if "normal_direction" in sel and sel["normal_direction"] is not None:
        out["normal_direction"] = _as_vec3(sel["normal_direction"],
                                           "selector.normal_direction")
    if "min_dot" in sel and sel["min_dot"] is not None:
        md = sel["min_dot"]
        if isinstance(md, bool) or not isinstance(md, (int, float)):
            raise ValueError(f"selector.min_dot must be a number, got {md!r}")
        md = float(md)
        if not (-1.0 <= md <= 1.0):
            raise ValueError(f"selector.min_dot must be within [-1, 1], got {md}")
        out["min_dot"] = md
    if "normal_direction" in out and "min_dot" not in out:
        out["min_dot"] = 0.0
    return out


def point_in_selector(point: Sequence[float], sel: dict) -> bool:
    """True when a 3-number point lies inside the (validated) selector."""
    if sel["kind"] == "sphere":
        cx, cy, cz = sel["center"]
        dx = point[0] - cx
        dy = point[1] - cy
        dz = point[2] - cz
        return dx * dx + dy * dy + dz * dz <= sel["radius"] ** 2
    lo, hi = sel["min"], sel["max"]
    return all(lo[k] <= point[k] <= hi[k] for k in range(3))


def select_vertices(positions: Sequence[float], sel: dict) -> List[int]:
    """Indices of vertices whose position lies inside the selector."""
    sel = validate_selector(sel)
    n = len(positions) // 3
    return [i for i in range(n)
            if point_in_selector(positions[3 * i:3 * i + 3], sel)]


def select_edges(positions: Sequence[float], edges: Sequence[Sequence[int]],
                 sel: dict) -> List[int]:
    """Indices of edges whose midpoint lies inside the selector."""
    sel = validate_selector(sel)
    out = []
    for ei, (a, b) in enumerate(edges):
        mid = tuple((positions[3 * a + k] + positions[3 * b + k]) * 0.5
                    for k in range(3))
        if point_in_selector(mid, sel):
            out.append(ei)
    return out


def face_centroids(positions: Sequence[float],
                   faces: Sequence[Sequence[int]]) -> List[Tuple[float, float, float]]:
    out = []
    for face in faces:
        n = len(face)
        if n == 0:
            out.append((0.0, 0.0, 0.0))
            continue
        sx = sy = sz = 0.0
        for vi in face:
            sx += positions[3 * vi]
            sy += positions[3 * vi + 1]
            sz += positions[3 * vi + 2]
        out.append((sx / n, sy / n, sz / n))
    return out


def face_normal(positions: Sequence[float], face: Sequence[int]) -> Tuple[float, float, float]:
    """Newell's method normal — robust for convex and mildly concave faces."""
    nx = ny = nz = 0.0
    n = len(face)
    for i in range(n):
        a = face[i]
        b = face[(i + 1) % n]
        ax, ay, az = positions[3 * a], positions[3 * a + 1], positions[3 * a + 2]
        bx, by, bz = positions[3 * b], positions[3 * b + 1], positions[3 * b + 2]
        nx += (ay - by) * (az + bz)
        ny += (az - bz) * (ax + bx)
        nz += (ax - bx) * (ay + by)
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-15:
        return (0.0, 0.0, 0.0)
    return (nx / length, ny / length, nz / length)


def select_faces(positions: Sequence[float], faces: Sequence[Sequence[int]],
                 sel: dict) -> List[int]:
    """Indices of faces whose centroid lies inside the selector region.

    When the selector carries `normal_direction`/`min_dot`, faces whose
    Newell normal does not point roughly along the direction are excluded —
    e.g. "top faces" = box region + normal_direction [0,0,1] + min_dot 0.9.
    """
    sel = validate_selector(sel)
    centroids = face_centroids(positions, faces)
    direction = sel.get("normal_direction")
    min_dot = sel.get("min_dot", 0.0) if direction else None
    out = []
    for fi, face in enumerate(faces):
        if not point_in_selector(centroids[fi], sel):
            continue
        if direction is not None:
            nrm = face_normal(positions, face)
            dot = (nrm[0] * direction[0] + nrm[1] * direction[1]
                   + nrm[2] * direction[2])
            if dot < min_dot:
                continue
        out.append(fi)
    return out


def region_stats(positions: Sequence[float], indices: Sequence[int]) -> dict:
    """Count and axis-aligned bounding box of the selected vertices."""
    if not indices:
        return {"count": 0, "min": None, "max": None, "size": None}
    mn = [float("inf")] * 3
    mx = [float("-inf")] * 3
    for i in indices:
        for k in range(3):
            v = positions[3 * i + k]
            mn[k] = min(mn[k], v)
            mx[k] = max(mx[k], v)
    return {
        "count": len(indices),
        "min": [round(v, 6) for v in mn],
        "max": [round(v, 6) for v in mx],
        "size": [round(mx[k] - mn[k], 6) for k in range(3)],
    }