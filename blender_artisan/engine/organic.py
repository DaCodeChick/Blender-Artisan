"""Organic shape-field algorithms — pure python.

Deterministic, seeded radial deformation fields used to produce continuous
organic meshes from a base sphere: multi-lobe modulation + smooth pseudo-
noise. Given the same seed and parameters the result is identical, which
supports reproducible revisions.
"""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

Vec3 = Tuple[float, float, float]


class LCG:
    """Small deterministic LCG so we don't depend on platform RNG streams."""

    def __init__(self, seed: int):
        self.state = (seed * 2654435761 + 1013904223) & 0xFFFFFFFF

    def next_float(self) -> float:
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        return self.state / 0x100000000

    def uniform(self, a: float, b: float) -> float:
        return a + (b - a) * self.next_float()


def value_noise_3d(seed: int) -> "ValueNoise3D":
    return ValueNoise3D(seed)


class ValueNoise3D:
    """Trilinearly-interpolated value noise on a hashed integer lattice."""

    def __init__(self, seed: int, table_size: int = 256):
        rng = random.Random(seed)
        self.table = [rng.uniform(-1.0, 1.0) for _ in range(table_size)]
        self.mask = table_size - 1

    @staticmethod
    def _hash(x: int, y: int, z: int, mask: int) -> int:
        h = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791)
        return h & mask

    def sample(self, x: float, y: float, z: float) -> float:
        xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
        xf, yf, zf = x - xi, y - yi, z - zi
        # smoothstep interpolation weights
        u = xf * xf * (3 - 2 * xf)
        v = yf * yf * (3 - 2 * yf)
        w = zf * zf * (3 - 2 * zf)
        m = self.mask
        c000 = self.table[self._hash(xi, yi, zi, m)]
        c100 = self.table[self._hash(xi + 1, yi, zi, m)]
        c010 = self.table[self._hash(xi, yi + 1, zi, m)]
        c110 = self.table[self._hash(xi + 1, yi + 1, zi, m)]
        c001 = self.table[self._hash(xi, yi, zi + 1, m)]
        c101 = self.table[self._hash(xi + 1, yi, zi + 1, m)]
        c011 = self.table[self._hash(xi, yi + 1, zi + 1, m)]
        c111 = self.table[self._hash(xi + 1, yi + 1, zi + 1, m)]
        x00 = c000 + (c100 - c000) * u
        x10 = c010 + (c110 - c010) * u
        x01 = c001 + (c101 - c001) * u
        x11 = c011 + (c111 - c011) * u
        y0 = x00 + (x10 - x00) * v
        y1 = x01 + (x11 - x01) * v
        return y0 + (y1 - y0) * w


def lobes_from_seed(seed: int, count: int) -> List[dict]:
    """Generate deterministic deformation lobes (direction, angular width, amp)."""
    rng = random.Random(seed)
    lobes = []
    for _ in range(count):
        # uniform direction on sphere
        z = rng.uniform(-1.0, 1.0)
        theta = rng.uniform(0.0, 2.0 * math.pi)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        lobes.append({
            "direction": (r * math.cos(theta), r * math.sin(theta), z),
            "width": rng.uniform(0.35, 1.1),   # angular falloff scale
            "amplitude": rng.uniform(-1.0, 1.0),
        })
    return lobes


def lobe_field(p: Vec3, lobes: Sequence[dict]) -> float:
    """Sum of smooth angular lobes at unit direction p."""
    total = 0.0
    for lobe in lobes:
        d = lobe["direction"]
        dot = p[0] * d[0] + p[1] * d[1] + p[2] * d[2]
        # cosine of angular distance
        ang = math.acos(max(-1.0, min(1.0, dot)))
        width = max(lobe["width"], 1e-6)
        total += lobe["amplitude"] * math.exp(-(ang * ang) / (2.0 * width * width))
    return total


def radial_displacement(
    unit_positions: List[float],
    seed: int,
    lobe_count: int = 5,
    lobe_strength: float = 0.22,
    noise_frequency: float = 1.8,
    noise_strength: float = 0.10,
) -> List[float]:
    """Displace unit-sphere positions along their radius into an organic blob.

    Returns a new flat xyz list. Deterministic given `seed`.
    """
    n = len(unit_positions) // 3
    lobes = lobes_from_seed(seed, lobe_count)
    noise = value_noise_3d(seed ^ 0x5EED)
    out = [0.0] * len(unit_positions)
    for i in range(n):
        x, y, z = unit_positions[3 * i], unit_positions[3 * i + 1], unit_positions[3 * i + 2]
        length = math.sqrt(x * x + y * y + z * z)
        if length < 1e-12:
            out[3 * i : 3 * i + 3] = (x, y, z)
            continue
        ux, uy, uz = x / length, y / length, z / length
        disp = lobe_strength * lobe_field((ux, uy, uz), lobes)
        disp += noise_strength * noise.sample(
            ux * noise_frequency + 7.31,
            uy * noise_frequency + 2.17,
            uz * noise_frequency + 5.53,
        )
        r = length * (1.0 + disp)
        out[3 * i] = ux * r
        out[3 * i + 1] = uy * r
        out[3 * i + 2] = uz * r
    return out