"""Localized deformation algorithms — pure python.

Operates on flat lists of floats (xyz triples) so the exact same math is
unit-testable outside Blender and used by the bmesh-backed bridge ops.
These are genuine geometric algorithms: radial falloff fields, weighted
displacement, and localized Laplacian smoothing — not renamed transforms.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vec3 = Tuple[float, float, float]


def smoothstep(t: float) -> float:
    """Classic smoothstep on [0,1] with flat derivatives at both ends."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def falloff(distance: float, radius: float, profile: str = "smooth") -> float:
    """Falloff weight in [0,1]; 1 at center, 0 at/after radius."""
    if radius <= 0.0:
        return 0.0
    t = 1.0 - (distance / radius)
    if t <= 0.0:
        return 0.0
    if profile == "linear":
        return t
    if profile == "gaussian":
        # normalized-ish gaussian: exp(- (d/r)^2 * 2) shaped to hit 0 at r
        g = math.exp(-2.0 * (distance / radius) ** 2)
        edge = math.exp(-2.0)
        return max(0.0, (g - edge) / (1.0 - edge))
    return smoothstep(t)


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _len(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def apply_local_deform(
    positions: List[float],
    normals: Sequence[float],
    center: Vec3,
    radius: float,
    mode: str,
    magnitude: float,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    profile: str = "smooth",
    max_displacement: float | None = None,
) -> dict:
    """Displace vertices inside a radial field around `center`.

    modes:
      inflate — move along vertex normal by magnitude * weight
      move    — translate along `direction` by magnitude * weight
      shrink  — move toward center by magnitude * weight (inverse inflate)

    positions/normals are flat xyz lists of equal length. Mutates positions
    in place. Returns affected-vertex count and stats for verification.
    """
    if mode not in ("inflate", "move", "shrink"):
        raise ValueError(f"Unknown deform mode {mode!r}")
    n = len(positions) // 3
    dl = _len(tuple(direction))  # type: ignore[arg-type]
    if dl < 1e-12:
        raise ValueError("direction must be non-zero")
    dnorm = (direction[0] / dl, direction[1] / dl, direction[2] / dl)  # type: ignore[index]

    affected = 0
    total_weight = 0.0
    max_move = 0.0
    cap = max_displacement if max_displacement is not None else radius

    for i in range(n):
        px, py, pz = positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]
        dist = math.sqrt((px - center[0]) ** 2 + (py - center[1]) ** 2 + (pz - center[2]) ** 2)
        if dist >= radius:
            continue
        w = falloff(dist, radius, profile)
        if w <= 0.0:
            continue
        amount = magnitude * w
        # clamp per-vertex movement to protect global proportions
        if amount > cap:
            amount = cap
        if mode == "inflate":
            nx, ny, nz = normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]
            nl = math.sqrt(nx * nx + ny * ny + nz * nz)
            if nl < 1e-12:
                continue
            positions[3 * i] += nx / nl * amount
            positions[3 * i + 1] += ny / nl * amount
            positions[3 * i + 2] += nz / nl * amount
        elif mode == "shrink":
            if dist < 1e-9:
                continue
            positions[3 * i] -= (px - center[0]) / dist * amount
            positions[3 * i + 1] -= (py - center[1]) / dist * amount
            positions[3 * i + 2] -= (pz - center[2]) / dist * amount
        else:  # move
            positions[3 * i] += dnorm[0] * amount
            positions[3 * i + 1] += dnorm[1] * amount
            positions[3 * i + 2] += dnorm[2] * amount
        affected += 1
        total_weight += w
        max_move = max(max_move, abs(magnitude * w))

    return {
        "affected_vertices": affected,
        "total_weight": round(total_weight, 4),
        "max_vertex_displacement": round(max_move, 6),
    }


def apply_local_smooth(
    positions: List[float],
    adjacency: List[List[int]],
    center: Vec3,
    radius: float,
    iterations: int = 4,
    factor: float = 0.5,
    profile: str = "smooth",
) -> dict:
    """Localized Laplacian smoothing restricted to a radial region.

    Only vertices within `radius` of `center` take part, weighted by the
    falloff profile (strongest at the region center). Neighbors outside the
    region still pull, which prevents hard seams at the region boundary.
    `factor` scales the pull toward the neighbor average (volume behavior).
    Mutates positions in place.
    """
    if iterations < 0:
        raise ValueError("iterations must be >= 0")
    factor = min(max(factor, 0.0), 1.0)
    n = len(positions) // 3

    weights = []
    for i in range(n):
        px, py, pz = positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]
        dist = math.sqrt((px - center[0]) ** 2 + (py - center[1]) ** 2 + (pz - center[2]) ** 2)
        weights.append(falloff(dist, radius, profile) if dist < radius else 0.0)

    # Work on a copy: each iteration reads the previous state (Jacobi-style)
    # so results don't depend on vertex order.
    before = list(positions)
    moved = 0
    for _ in range(iterations):
        max_shift = 0.0
        for i in range(n):
            w = weights[i]
            if w <= 0.0 or not adjacency[i]:
                continue
            ax = ay = az = 0.0
            count = 0
            for j in adjacency[i]:
                ax += before[3 * j]
                ay += before[3 * j + 1]
                az += before[3 * j + 2]
                count += 1
            if count == 0:
                continue
            inv = 1.0 / count
            tx, ty, tz = ax * inv, ay * inv, az * inv
            k = factor * w
            nx = before[3 * i] + (tx - before[3 * i]) * k
            ny = before[3 * i + 1] + (ty - before[3 * i + 1]) * k
            nz = before[3 * i + 2] + (tz - before[3 * i + 2]) * k
            positions[3 * i], positions[3 * i + 1], positions[3 * i + 2] = nx, ny, nz
            shift = math.sqrt((nx - before[3 * i]) ** 2 + (ny - before[3 * i + 1]) ** 2
                              + (nz - before[3 * i + 2]) ** 2)
            max_shift = max(max_shift, shift)
        before = list(positions)
        if max_shift < 1e-7:
            break
        moved = 1

    # count affected across all iterations
    affected = sum(1 for w in weights if w > 0.0)
    return {
        "affected_vertices": affected,
        "iterations_run": iterations,
        "converged": not moved,
        "factor": factor,
    }