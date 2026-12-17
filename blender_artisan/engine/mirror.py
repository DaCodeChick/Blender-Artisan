"""Symmetry enforcement — pure python.

Bilateral symmetry as a *measured, correctable* property: pair each vertex
with the vertex at its mirror position (within tolerance) and move the pair
to a symmetric consensus. Vertices without a partner are left untouched and
reported honestly as `unmatched` — the operation never invents geometry.

Modes:
    average : each pair moves to the midpoint of the two mirror-consistent
              positions (preserves the pair's centroid).
    snap    : each pair takes the exact mirrored coordinates of its partner.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _mirror(p: Sequence[float], ai: int) -> Tuple[float, float, float]:
    q = [p[0], p[1], p[2]]
    q[ai] = -q[ai]
    return (q[0], q[1], q[2])


def _dist2(a: Sequence[float], b: Sequence[float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def enforce_symmetry(positions: Sequence[float], axis: str = "x",
                     tolerance: float = 0.01, mode: str = "average") -> dict:
    """Return a new flat position list plus statistics.

    Pairing is deterministic: vertices are scanned in index order and each
    is matched with the lowest-index unused vertex at its mirror position
    within `tolerance`.
    """
    if axis not in AXIS_INDEX:
        raise ValueError(f"axis must be one of {sorted(AXIS_INDEX)}, got {axis!r}")
    if mode not in ("average", "snap"):
        raise ValueError(f"mode must be 'average' or 'snap', got {mode!r}")
    if tolerance <= 0:
        raise ValueError(f"tolerance must be > 0, got {tolerance}")
    ai = AXIS_INDEX[axis]
    n = len(positions) // 3
    pts = [tuple(positions[3 * i:3 * i + 3]) for i in range(n)]
    tol2 = tolerance * tolerance

    # candidate buckets keyed on vertex *position*; a partner for vertex i
    # sits at i's mirror position, so we look up buckets around the mirror.
    quant = max(tolerance, 1e-6)
    buckets: Dict[Tuple[int, int, int], List[int]] = {}
    for i, p in enumerate(pts):
        key = tuple(math.floor(c / quant) for c in p)
        buckets.setdefault(key, []).append(i)

    used = [False] * n
    pairs: List[Tuple[int, int]] = []
    for i in range(n):
        if used[i]:
            continue
        p = pts[i]
        # a vertex sitting on the mirror plane mirrors onto itself
        if abs(p[ai]) <= tolerance:
            used[i] = True
            continue
        m = _mirror(p, ai)
        key = tuple(math.floor(c / quant) for c in m)
        best = -1
        best_d2 = tol2
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in buckets.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if j == i or used[j]:
                            continue
                        d2 = _dist2(pts[j], m)
                        if d2 <= best_d2:
                            best_d2 = d2
                            best = j
        if best >= 0:
            used[i] = True
            used[best] = True
            pairs.append((i, best))

    out = list(positions)
    moved = 0
    max_shift = 0.0
    for i, j in pairs:
        pi, pj = pts[i], pts[j]
        mi, mj = _mirror(pi, ai), _mirror(pj, ai)
        if mode == "average":
            ni = tuple((pi[k] + mj[k]) * 0.5 for k in range(3))
            nj = tuple((pj[k] + mi[k]) * 0.5 for k in range(3))
        else:  # snap: adopt the partner's mirrored side exactly
            ni = mj
            nj = _mirror(ni, ai)
        for idx, new in ((i, ni), (j, nj)):
            shift = math.sqrt(_dist2(out[3 * idx:3 * idx + 3], new))
            if shift > 1e-12:
                moved += 1
                max_shift = max(max_shift, shift)
            out[3 * idx:3 * idx + 3] = (new[0], new[1], new[2])

    unmatched = n - 2 * len(pairs) - sum(
        1 for i in range(n) if abs(pts[i][ai]) <= tolerance)
    return {
        "positions": out,
        "axis": axis,
        "mode": mode,
        "tolerance": tolerance,
        "pairs": len(pairs),
        "moved": moved,
        "unmatched": unmatched,
        "max_shift": round(max_shift, 6),
    }