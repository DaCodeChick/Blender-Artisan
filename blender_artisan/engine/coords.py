"""Image <-> world coordinate conversion for calibrated reference views.

Pure python: deterministic, unit-testable without Blender.

Conventions (made explicit, never assumed):
  * image space: pixel (px, py), origin at top-left, +px to the right,
    +py downwards (standard raster convention);
  * a view calibration carries the world directions of image +x (`u_axis`)
    and image +y (`d_axis`); camera forward is f = u x d;
  * orthographic calibration maps image pixels to a world plane through
    `origin_world` with a single uniform `world_per_pixel` scale;
  * perspective references are *not* convertible with these utilities —
    `perspective_uncertainty()` states what cannot be claimed, and
    `require_orthographic()` refuses silent misuse.

A calibration dict looks like:
    {
      "projection": "orthographic" | "perspective" | "unknown",
      "u_axis": [1, 0, 0],
      "d_axis": [0, 0, -1],
      "origin_world": [0.0, 0.0, 0.0],
      "origin_px": [0, 0],
      "world_per_pixel": 0.01,
    }
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

VALID_PROJECTIONS = ("orthographic", "perspective", "unknown")
VALID_ROLES = ("front", "back", "left", "right", "top", "bottom",
               "three_quarter", "custom")

# default world axes per role: (u_axis, d_axis) — image +x / image +y(down)
DEFAULT_VIEW_AXES: Dict[str, Tuple[Tuple[float, float, float],
                                   Tuple[float, float, float]]] = {
    "front": ((1, 0, 0), (0, 0, -1)),     # camera looks along +Y
    "back": ((-1, 0, 0), (0, 0, -1)),     # camera looks along -Y
    "left": ((0, -1, 0), (0, 0, -1)),     # camera looks along +X
    "right": ((0, 1, 0), (0, 0, -1)),     # camera looks along -X
    "top": ((1, 0, 0), (0, 1, 0)),        # camera looks along -Z
    "bottom": ((1, 0, 0), (0, -1, 0)),    # camera looks along +Z
}


class CalibrationError(ValueError):
    """Calibration failed structural validation."""


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a) -> float:
    return math.sqrt(_dot(a, a))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def default_axes(role: str) -> Tuple[Tuple[float, float, float],
                                     Tuple[float, float, float]]:
    if role not in DEFAULT_VIEW_AXES:
        raise CalibrationError(
            f"role {role!r} has no default axes; supply u_axis/d_axis")
    return DEFAULT_VIEW_AXES[role]


def validate_calibration(calib: dict) -> dict:
    """Structural validation. Returns a normalized copy. Raises
    CalibrationError with actionable messages."""
    if not isinstance(calib, dict):
        raise CalibrationError(f"calibration must be an object, got "
                               f"{type(calib).__name__}")
    projection = calib.get("projection", "unknown")
    if projection not in VALID_PROJECTIONS:
        raise CalibrationError(
            f"projection {projection!r} invalid; expected one of "
            f"{list(VALID_PROJECTIONS)}")
    out = dict(calib)
    out["projection"] = projection
    if projection != "orthographic":
        # orthographic pixel->world mapping is meaningless for these;
        # keep them stored but refuse conversions (see require_orthographic)
        return out
    u = calib.get("u_axis")
    d = calib.get("d_axis")
    for name, axis in (("u_axis", u), ("d_axis", d)):
        if not isinstance(axis, (list, tuple)) or len(axis) != 3 or not all(
                isinstance(v, (int, float)) for v in axis):
            raise CalibrationError(f"{name} must be 3 numbers")
    u = tuple(float(v) for v in u)
    d = tuple(float(v) for v in d)
    if abs(_dot(u, d)) > 1e-6:
        raise CalibrationError("u_axis and d_axis must be perpendicular")
    if abs(_norm(u) - 1.0) > 1e-6 or abs(_norm(d) - 1.0) > 1e-6:
        raise CalibrationError("u_axis and d_axis must be unit vectors")
    s = calib.get("world_per_pixel")
    if not isinstance(s, (int, float)) or isinstance(s, bool) or s <= 0:
        raise CalibrationError("world_per_pixel must be a positive number")
    origin_world = calib.get("origin_world")
    if not isinstance(origin_world, (list, tuple)) or len(origin_world) != 3 \
            or not all(isinstance(v, (int, float)) for v in origin_world):
        raise CalibrationError("origin_world must be 3 numbers")
    origin_px = calib.get("origin_px", [0, 0])
    if not isinstance(origin_px, (list, tuple)) or len(origin_px) != 2:
        raise CalibrationError("origin_px must be 2 numbers")
    out["u_axis"] = list(u)
    out["d_axis"] = list(d)
    out["origin_world"] = [float(v) for v in origin_world]
    out["origin_px"] = [float(v) for v in origin_px]
    out["world_per_pixel"] = float(s)
    return out


def require_orthographic(calib: dict) -> dict:
    """Raise if the calibration is not orthographic — perspective or
    unknown projections must never be silently treated as orthographic."""
    calib = validate_calibration(calib)
    if calib["projection"] != "orthographic":
        raise CalibrationError(
            f"projection is {calib['projection']!r}; orthographic conversion "
            f"refused. Perspective/unknown references cannot claim exact "
            f"dimensional correspondence.")
    return calib


def perspective_uncertainty(calib: dict) -> dict:
    """What cannot be claimed for a non-orthographic reference."""
    calib = validate_calibration(calib)
    return {
        "projection": calib["projection"],
        "exact_dimensional_correspondence": False,
        "silhouette_scale_known": False,
        "notes": [
            "camera focal length and position are not determined",
            "silhouette size varies with depth; no single world_per_pixel",
            "use landmarks with per-landmark uncertainty or orthographic "
            "references for dimensional checks",
        ],
    }


def ortho_image_to_world(px: float, py: float, calib: dict) -> List[float]:
    """Image pixel -> world point on the calibrated projection plane."""
    calib = require_orthographic(calib)
    s = calib["world_per_pixel"]
    ox, oy = calib["origin_px"]
    ow = calib["origin_world"]
    u = calib["u_axis"]
    d = calib["d_axis"]
    a = (px - ox) * s
    b = (py - oy) * s
    return [ow[0] + u[0] * a + d[0] * b,
            ow[1] + u[1] * a + d[1] * b,
            ow[2] + u[2] * a + d[2] * b]


def ortho_world_to_image(point: Sequence[float], calib: dict) -> List[float]:
    """World point -> image pixel (inverse of ortho_image_to_world)."""
    calib = require_orthographic(calib)
    s = calib["world_per_pixel"]
    ox, oy = calib["origin_px"]
    ow = calib["origin_world"]
    delta = (point[0] - ow[0], point[1] - ow[1], point[2] - ow[2])
    a = _dot(delta, calib["u_axis"]) / s
    b = _dot(delta, calib["d_axis"]) / s
    return [ox + a, oy + b]


def solve_scale_from_known_dimension(calib: dict, world_length: float,
                                     pixel_length: float) -> dict:
    """Set world_per_pixel from a known dimension measured in pixels."""
    if world_length <= 0 or pixel_length <= 0:
        raise CalibrationError("world_length and pixel_length must be > 0")
    calib = validate_calibration(calib)
    out = dict(calib)
    out["world_per_pixel"] = world_length / pixel_length
    return out


def solve_ortho_from_two_points(px_a: Sequence[float], px_b: Sequence[float],
                                world_a: Sequence[float],
                                world_b: Sequence[float],
                                template: dict) -> dict:
    """Uniform-scale + translation calibration from two landmark
    correspondences. The two world points must be separated; the two image
    points must be separated; aspect is preserved by using pixel distance
    and world distance directly."""
    dpix = math.hypot(px_b[0] - px_a[0], px_b[1] - px_a[1])
    dwld = math.dist(tuple(world_a[:2]), tuple(world_b[:2])) \
        if len(world_a) >= 2 else math.dist(world_a, world_b)
    if dpix <= 0:
        raise CalibrationError("landmark pixel correspondence is degenerate "
                               "(both points identical)")
    if dwld <= 0:
        raise CalibrationError("landmark world correspondence is degenerate")
    calib = validate_calibration(template)
    out = dict(calib)
    out["projection"] = "orthographic"
    out["world_per_pixel"] = dwld / dpix
    # origin: world point of image point a
    out["origin_px"] = [float(px_a[0]), float(px_a[1])]
    out["origin_world"] = [float(v) for v in world_a[:3]]
    return validate_calibration(out)


def check_view_consistency(calibs: Dict[str, dict],
                           extents: Dict[str, Tuple[float, float]],
                           dims: Optional[Dict[str, float]] = None,
                           tolerance: float = 0.05,
                           check_absolute: bool = False) -> dict:
    """Cross-view consistency for orthographic references.

    `calibs`: role -> calibration; `extents`: role -> (width_px, height_px).

    Primary check (margin-independent): for every world axis, the image
    span that each view implies must agree across views that measure that
    axis (e.g. front and left both measure z). Disagreeing scales between
    views of the same target are a calibration conflict.

    Optional absolute check (`check_absolute=True` with `dims`): each view's
    implied span must also match the known world dimensions — only valid
    when the reference image is cropped to the object (no framing margin).

    Returns {"consistent": bool, "checks": [...], "conflicts": [...]}.
    """
    axis_of = {"front": ("x", "z"), "back": ("x", "z"),
               "left": ("y", "z"), "right": ("y", "z"),
               "top": ("x", "y"), "bottom": ("x", "y"),
               "three_quarter": None, "custom": None}
    checks = []
    conflicts = []
    spans: Dict[str, List[Tuple[str, float]]] = {"x": [], "y": [], "z": []}
    for role, calib in calibs.items():
        if calib.get("projection") != "orthographic":
            checks.append({"role": role, "skipped": True,
                           "reason": f"projection "
                                     f"{calib.get('projection')!r} is not "
                                     f"orthographic"})
            continue
        pair = axis_of.get(role)
        if pair is None:
            checks.append({"role": role, "skipped": True,
                           "reason": "role has no fixed axis mapping"})
            continue
        calib = validate_calibration(calib)
        wh = extents.get(role)
        if wh is None:
            conflicts.append(f"{role}: missing image extent")
            continue
        spans[pair[0]].append((role, wh[0] * calib["world_per_pixel"]))
        spans[pair[1]].append((role, wh[1] * calib["world_per_pixel"]))
        if check_absolute and dims:
            for span, axis, px in ((wh[0] * calib["world_per_pixel"],
                                    pair[0], wh[0]),
                                   (wh[1] * calib["world_per_pixel"],
                                    pair[1], wh[1])):
                target = dims.get(axis)
                if target is None:
                    continue
                ok = abs(span - target) <= tolerance * max(target, 1e-9)
                checks.append({"role": role, "axis": axis,
                               "implied": round(span, 6),
                               "expected": target, "ok": ok})
                if not ok:
                    conflicts.append(
                        f"{role}: image extent implies {axis} span "
                        f"{span:.6f}, known dimension is {target}")
    for axis, entries in spans.items():
        if len(entries) < 2:
            continue
        base_role, base_span = entries[0]
        for role, span in entries[1:]:
            ok = abs(span - base_span) <= tolerance * max(base_span, 1e-9)
            checks.append({"axis": axis, "roles": [base_role, role],
                           "spans": [round(base_span, 6), round(span, 6)],
                           "ok": ok})
            if not ok:
                conflicts.append(
                    f"axis {axis}: {base_role} implies span {base_span:.6f} "
                    f"but {role} implies {span:.6f}")
    return {"consistent": not conflicts, "checks": checks,
            "conflicts": conflicts}