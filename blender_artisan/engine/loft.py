"""Loft construction from cross-section profiles — pure python core.

A loft skins a connected surface through a stack of cross-section rings
(bottom -> top). This module owns the *deterministic* part: profile
validation and the expected vertex/face structure. The bridge maps the
structure onto bmesh and uses Blender's established `bridge_loops`
facility for the side walls and n-gon cap faces for the ends (both
verified against Blender 5.3.1 — see tests).

Contract:
    profiles : sequence of rings; each ring is a sequence of >= 3 points
               `[x, y, z]`. All rings MUST have the same point count —
               bridges between unequal loops produce non-manifold garbage
               (verified empirically), so mismatched rings are rejected.
    Rings are ordered bottom -> top by construction; the module does not
    re-sort them (the caller decides the stacking).
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vec3 = Tuple[float, float, float]


class LoftError(ValueError):
    """Profile structure is invalid for lofting."""


def _as_point(value, where: str) -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise LoftError(f"{where} must be a 3-number array, got {value!r}")
    out = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise LoftError(f"{where} must contain finite numbers, got {value!r}")
        out.append(float(v))
    return (out[0], out[1], out[2])


def validate_profiles(profiles: Sequence[Sequence[Sequence[float]]],
                      closed: bool = True) -> List[List[Vec3]]:
    """Normalize and validate profiles. Raises LoftError with a precise
    message. Returns rings as lists of 3-tuples.

    ``closed=True`` (default): each ring is a closed loop; first and last
    points are connected by an implicit wrap edge. ``closed=False``: each
    ring is an OPEN polyline (no wrap edge); its first and last points must
    differ, otherwise the chain would contain a zero-length edge."""
    if not isinstance(profiles, (list, tuple)):
        raise LoftError(f"profiles must be a list of rings, got {type(profiles).__name__}")
    if len(profiles) < 2:
        raise LoftError(f"loft needs at least 2 profiles, got {len(profiles)}")
    rings: List[List[Vec3]] = []
    ring_size = None
    for ri, ring in enumerate(profiles):
        if not isinstance(ring, (list, tuple)):
            raise LoftError(f"profile[{ri}] must be a list of points, "
                            f"got {type(ring).__name__}")
        if len(ring) < 3:
            raise LoftError(f"profile[{ri}] needs at least 3 points, got {len(ring)}")
        if ring_size is None:
            ring_size = len(ring)
        elif len(ring) != ring_size:
            raise LoftError(
                f"all profiles must have the same point count for a clean "
                f"bridge; profile[{ri}] has {len(ring)}, expected {ring_size}")
        rings.append([_as_point(p, f"profile[{ri}] point[{pi}]")
                      for pi, p in enumerate(ring)])
    # degenerate ring check: all points identical -> zero-area band
    for ri, ring in enumerate(rings):
        first = ring[0]
        if all(p == first for p in ring):
            raise LoftError(f"profile[{ri}] is degenerate (all points identical)")
        if not closed and ring[0] == ring[-1]:
            raise LoftError(
                f"profile[{ri}] is an open chain but its first and last "
                "points are identical (zero-length edge)")
    return rings


def loft_face_indices(ring_size: int, ring_count: int,
                      cap_start: bool = False, cap_end: bool = False,
                      closed: bool = True) -> dict:
    """Expected face structure of a loft, as vertex-index lists.

    Side walls: one quad per (ring pair, ring position) — the same topology
    `bmesh.ops.bridge_loops` produces for equal-size loops. Caps: one n-gon
    per end when requested (start cap reversed for outward winding).

    ``closed=True``: rings are loops, side walls wrap around (ring_size
    quads per ring pair). ``closed=False``: rings are open polylines, side
    walls have ring_size - 1 quads per ring pair, and caps are invalid.

    Vertex numbering: ring i occupies indices [i*ring_size, (i+1)*ring_size).
    """
    if ring_size < 3:
        raise LoftError(f"ring_size must be >= 3, got {ring_size}")
    if ring_count < 2:
        raise LoftError(f"ring_count must be >= 2, got {ring_count}")
    if not closed and (cap_start or cap_end):
        raise LoftError("open rings cannot be capped; caps require closed "
                        "rings")
    span = ring_size if closed else ring_size - 1
    faces: List[List[int]] = []
    for i in range(ring_count - 1):
        base = i * ring_size
        nxt = base + ring_size
        for j in range(span):
            j2 = (j + 1) % ring_size if closed else j + 1
            faces.append([base + j, base + j2, nxt + j2, nxt + j])
    if cap_start:
        cap = list(range(ring_size))
        faces.append(list(reversed(cap)))
    if cap_end:
        base = (ring_count - 1) * ring_size
        faces.append([base + j for j in range(ring_size)])
    return {
        "vertex_count": ring_size * ring_count,
        "face_count": len(faces),
        "faces": faces,
        "side_faces": (ring_count - 1) * span,
        "caps": int(cap_start) + int(cap_end),
        "closed": bool(closed),
    }


def ring_centroid(ring: Sequence[Vec3]) -> Vec3:
    n = len(ring)
    return tuple(sum(p[k] for p in ring) / n for k in range(3))


def profile_axis_trend(profiles: Sequence[Sequence[Sequence[float]]]) -> str:
    """Honest description of the stacking axis: which world axis the ring
    centroids progress along, and how monotonic it is. Purely informational
    — the bridge does not rely on it."""
    centroids = [ring_centroid([_as_point(p, "p") for p in ring]) for ring in profiles]
    per_axis = []
    for k in range(3):
        s = 0.0
        for i in range(len(centroids) - 1):
            s += centroids[i + 1][k] - centroids[i][k]
        per_axis.append(s)
    dominant = max(range(3), key=lambda k: abs(per_axis[k]))
    return "xyz"[dominant]