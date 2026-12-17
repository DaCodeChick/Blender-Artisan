"""Topology analysis over plain index structures — pure python.

Input convention shared by every function:
    positions : flat xyz list, `[x0,y0,z0, x1,y1,z1, ...]`
    edges     : list of `(a, b)` vertex-index pairs
    faces     : list of faces, each a list of vertex indices (any size >= 3)

No bpy. The bridge extracts these structures from bmesh/mesh data; the
analysis itself is deterministic and unit-testable.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

Edge = Tuple[int, int]


def _edge_key(a: int, b: int) -> Edge:
    return (a, b) if a <= b else (b, a)


def edge_face_counts(edges: Sequence[Edge],
                     faces: Sequence[Sequence[int]]) -> Dict[Edge, int]:
    """Map every referenced edge to the number of faces using it."""
    counts: Dict[Edge, int] = {}
    for a, b in edges:
        counts.setdefault(_edge_key(a, b), 0)
    for face in faces:
        n = len(face)
        for i in range(n):
            a, b = face[i], face[(i + 1) % n]
            key = _edge_key(a, b)
            counts[key] = counts.get(key, 0) + 1
    return counts


def components(n_verts: int, edges: Sequence[Edge]) -> int:
    """Number of connected components (union-find). Isolated vertices each
    count as one component."""
    parent = list(range(n_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in edges:
        union(a, b)
    roots = {find(i) for i in range(n_verts)}
    return len(roots)


def boundary_edges(edges: Sequence[Edge],
                   faces: Sequence[Sequence[int]]) -> List[Edge]:
    """Edges used by exactly one face (open border of the surface)."""
    counts = edge_face_counts(edges, faces)
    return [e for e, c in sorted(counts.items()) if c == 1]


def non_manifold_edges(edges: Sequence[Edge],
                       faces: Sequence[Sequence[int]]) -> List[Edge]:
    """Edges used by three or more faces (true non-manifold junctions).

    Boundary (1 face) and wire (0 faces) edges are reported separately by
    `boundary_edges` / `wire_edges`; this category is deliberately disjoint
    from them.
    """
    counts = edge_face_counts(edges, faces)
    return [e for e, c in sorted(counts.items()) if c >= 3]


def wire_edges(edges: Sequence[Edge],
               faces: Sequence[Sequence[int]]) -> List[Edge]:
    """Edges not used by any face."""
    counts = edge_face_counts(edges, faces)
    return [e for e, c in sorted(counts.items()) if c == 0]


def face_area(positions: Sequence[float], face: Sequence[int]) -> float:
    """Triangle-fan area of one face via cross products."""
    if len(face) < 3:
        return 0.0
    ax, ay, az = (positions[3 * face[0]], positions[3 * face[0] + 1],
                  positions[3 * face[0] + 2])
    area = 0.0
    for i in range(1, len(face) - 1):
        b = face[i]
        c = face[i + 1]
        bx, by, bz = positions[3 * b], positions[3 * b + 1], positions[3 * b + 2]
        cx, cy, cz = positions[3 * c], positions[3 * c + 1], positions[3 * c + 2]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        area += 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)
    return area


def degenerate_faces(positions: Sequence[float], faces: Sequence[Sequence[int]],
                     eps: float = 1e-9) -> List[int]:
    """Indices of faces with (near-)zero area — collapsed or duplicated
    vertices that would render as specks and break subdivision."""
    return [fi for fi, face in enumerate(faces)
            if face_area(positions, face) <= eps]


def euler_characteristic(n_verts: int, n_edges: int, n_faces: int) -> int:
    return n_verts - n_edges + n_faces


def topology_report(positions: Sequence[float], edges: Sequence[Edge],
                    faces: Sequence[Sequence[int]],
                    degenerate_eps: float = 1e-9) -> dict:
    """Full aggregated report. Edge categories are disjoint: wire (0 faces),
    boundary (1 face), manifold (2 faces), non-manifold (>= 3 faces).
    `closed_manifold` is true only when the surface has no border, no
    non-manifold/wire edges, no loose geometry, and no degenerate faces.
    """
    n_verts = len(positions) // 3
    counts = edge_face_counts(edges, faces)
    boundary = [e for e, c in sorted(counts.items()) if c == 1]
    non_manifold = [e for e, c in sorted(counts.items()) if c >= 3]
    wires = [e for e, c in sorted(counts.items()) if c == 0]
    referenced = {vi for e in edges for vi in e} | {vi for f in faces for vi in f}
    loose_vertices = n_verts - len(referenced)
    degen = degenerate_faces(positions, faces, eps=degenerate_eps)
    n_e = len(edges)
    return {
        "vertices": n_verts,
        "edges": n_e,
        "faces": len(faces),
        "components": components(n_verts, edges),
        "boundary_edges": len(boundary),
        "non_manifold_edges": len(non_manifold),
        "wire_edges": len(wires),
        "loose_vertices": loose_vertices,
        "degenerate_faces": len(degen),
        "degenerate_face_indices": degen[:32],
        "euler_characteristic": euler_characteristic(n_verts, n_e, len(faces)),
        "closed_manifold": (not boundary and not non_manifold and not wires
                            and loose_vertices == 0 and not degen),
    }