"""Pure placement logic for the Artisan Chat editor area.

No bpy imports here — the geometry rules are unit-testable outside
Blender. ``bridge/chat.py`` applies the results to real areas.

Coordinate convention (verified empirically on Blender 5.3.1):
``Area.x/y`` and ``Region.x/y`` are window pixels with a **bottom-left
origin — y grows upward**. Proof: a text area rendered at the top of a
1922-px window reports ``y=1367..1869``, and its HEADER region reports
``y=1817`` (the visually-topmost strip), while the bottom timeline bar
reports ``y=47``. ``bpy.ops.screen.area_join`` cursor coordinates and
``Area`` rects share this same system, so rects and operator coordinates
are directly comparable.

``bpy.ops.screen.area_split`` semantics — verified in
``screen_edit.cc::area_split`` / ``screen_geometry.cc`` and re-verified
empirically across three distinct layouts (default Layout, Animation
workspace, and a pre-split nonstandard layout), which is why the factor
alone is never trusted: ``bridge/chat.py`` always classifies the result
from real area rectangles afterwards.

* the ``cursor`` property is ignored by exec;
* the split line sits at ``factor`` of the source area's extent;
* the *new* area always takes the minority-side size ``min(f, 1-f)``:
  ``factor <= 0.5`` puts it LEFT (vertical) / BOTTOM (horizontal);
  ``factor > 0.5`` puts it RIGHT (vertical) / TOP (horizontal);
* the new area is a full copy of the source area's space data, so the
  original viewport is never destroyed by creating a chat next to it;
* the operator returns FINISHED even when the split is refused (area too
  small), so callers must detect failure by diffing the area list;
* the new area's rect reads (0, 0, 0, 0) until the layout settles
  asynchronously — geometry must be checked from a later main-thread
  tick, not immediately.

``bpy.ops.screen.area_swap`` exchanges the *space data* of two adjacent
areas, not their geometry — for two areas of the same type it is a
visual no-op, so it can never repair a wrong side. The repair strategy
in ``bridge/chat.py`` is therefore: remove the misplaced area with
``area_join`` (a supported operation that restores the original layout)
and retry the split once with the reciprocal factor.
"""

from __future__ import annotations

from typing import Optional, Tuple

SIDES = ("LEFT", "RIGHT", "TOP", "BOTTOM")

MIN_CHAT_PCT = 10
MAX_CHAT_PCT = 50
DEFAULT_WIDTH_PCT = 28
DEFAULT_HEIGHT_PCT = 30

# rects are (x, y, w, h) in window pixel coordinates with a bottom-left
# origin (y grows upward), as reported by Area.x/y in Blender 5.3
Rect = Tuple[int, int, int, int]

# tolerance for "touching" comparisons between area rects (Blender
# leaves a few-pixel separator gap between areas)
_EDGE_TOL = 8


def clamp_pct(value: float) -> int:
    """Clamp a requested chat size into the supported range."""
    try:
        v = int(round(float(value)))
    except (TypeError, ValueError):
        v = DEFAULT_WIDTH_PCT
    return max(MIN_CHAT_PCT, min(MAX_CHAT_PCT, v))


def split_params(side: str,
                 width_pct: float = DEFAULT_WIDTH_PCT,
                 height_pct: float = DEFAULT_HEIGHT_PCT,
                 inverse: bool = False) -> Tuple[str, float]:
    """Return ``(direction, factor)`` for ``bpy.ops.screen.area_split``.

    The returned factor makes the *new* area (which becomes the chat)
    land on the requested side with the requested size, per the verified
    minority-side rule:

    * LEFT   -> VERTICAL,   factor = w          (near side, size w)
    * RIGHT  -> VERTICAL,   factor = 1 - w      (far side,  size w)
    * TOP    -> HORIZONTAL, factor = 1 - h      (far side,  size h)
    * BOTTOM -> HORIZONTAL, factor = h          (near side, size h)

    ``inverse=True`` returns the reciprocal factor — used by the repair
    retry when the first split landed on the opposite side.
    """
    if side not in SIDES:
        raise ValueError(f"unknown chat placement side: {side!r}")
    horizontal = side in ("TOP", "BOTTOM")
    # fraction the chat should occupy, expressed as the new area's size
    pct = clamp_pct(height_pct if horizontal else width_pct) / 100.0
    if side in ("LEFT", "BOTTOM"):
        factor = pct            # near side takes size == factor
    else:
        factor = 1.0 - pct      # far side takes size == 1 - factor
    if inverse:
        factor = 1.0 - factor
    return ("HORIZONTAL" if horizontal else "VERTICAL"), factor


def _rect(area) -> Rect:
    return (int(area.x), int(area.y), int(area.width), int(area.height))


def classify_side(chat: Rect, viewport: Rect) -> Optional[str]:
    """Classify where ``chat`` sits relative to ``viewport``.

    Rects use the bottom-left origin (y grows upward). Returns "LEFT",
    "RIGHT", "TOP", "BOTTOM", or None when the areas are not adjacent on
    one of the supported sides (e.g. the layout did something
    unexpected).
    """
    cx, cy, cw, ch = chat
    vx, vy, vw, vh = viewport
    if cw <= 0 or ch <= 0 or vw <= 0 or vh <= 0:
        return None
    v_right = vx + vw
    v_top = vy + vh

    vertical_overlap = cy < v_top and (cy + ch) > vy
    horizontal_overlap = cx < v_right and (cx + cw) > vx

    # left column: shares the vertical span, ends at the viewport's
    # left edge (allowing the separator gap)
    if vertical_overlap and cx + cw <= vx + _EDGE_TOL:
        return "LEFT"
    # right column
    if vertical_overlap and cx >= v_right - _EDGE_TOL:
        return "RIGHT"
    # row below the viewport: chat's top edge meets the viewport's bottom
    # edge (chat has the smaller y)
    if horizontal_overlap and cy + ch <= vy + _EDGE_TOL:
        return "BOTTOM"
    # row above the viewport: chat's bottom edge meets the viewport's top
    if horizontal_overlap and cy >= v_top - _EDGE_TOL:
        return "TOP"
    return None


def boundary_cursor(a: Rect, b: Rect) -> Optional[Tuple[int, int]]:
    """Window-pixel cursor position on the shared edge between two rects.

    Coordinates use the same bottom-left-origin system as ``Area`` rects.
    Returns the midpoint of the gap between two adjacent rects, or None
    when the rects do not share an edge.
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    # vertical adjacency (a left of b, or b left of a)
    if ay < by + bh and (ay + ah) > by:  # vertical overlap
        if abs((ax + aw) - bx) <= _EDGE_TOL:
            return (ax + aw + 2, (max(ay, by) + min(ay + ah, by + bh)) // 2)
        if abs((bx + bw) - ax) <= _EDGE_TOL:
            return (bx + bw + 2, (max(ay, by) + min(ay + ah, by + bh)) // 2)
    # horizontal adjacency (a below b, or b below a — y-up agnostic)
    if ax < bx + bw and (ax + aw) > bx:  # horizontal overlap
        if abs((ay + ah) - by) <= _EDGE_TOL:
            return ((max(ax, bx) + min(ax + aw, bx + bw)) // 2, ay + ah + 2)
        if abs((by + bh) - ay) <= _EDGE_TOL:
            return ((max(ax, bx) + min(ax + aw, bx + bw)) // 2, by + bh + 2)
    return None