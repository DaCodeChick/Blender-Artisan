"""Pure placement logic for the Artisan Chat editor area.

No bpy imports here — the geometry rules are unit-testable outside
Blender. ``bridge/chat.py`` applies the results to real areas.

Blender 5.3 ``bpy.ops.screen.area_split`` semantics (verified empirically
against 5.3.1 and confirmed in ``screen_edit.cc::area_split``):

* the ``cursor`` property is ignored by ``exec``;
* ``factor`` is the split fraction; the *new* area always takes the
  minority side: ``factor <= 0.5`` puts it on the near side (left for
  VERTICAL, top for HORIZONTAL) with size ``factor``; ``factor > 0.5``
  puts it on the far side (right / bottom) with size ``1 - factor``;
* the new area is a full copy of the source area's space data, so the
  original viewport is never destroyed by creating a chat next to it;
* the operator returns FINISHED even when the split is refused (area too
  small), so callers must detect failure by diffing the area list;
* the new area's rect reads (0, 0, 0, 0) until the layout settles
  asynchronously — geometry must be checked from a later main-thread
  tick, not immediately.

Because the new area can never take more than half the source area, chat
sizes are capped at 50% ("subject to Blender's layout constraints").
"""

from __future__ import annotations

from typing import Optional, Tuple

SIDES = ("LEFT", "RIGHT", "BOTTOM")

MIN_CHAT_PCT = 10
MAX_CHAT_PCT = 50
DEFAULT_WIDTH_PCT = 28
DEFAULT_HEIGHT_PCT = 30

# rects are (x, y, w, h) in window pixel coordinates (y grows downward,
# as in Blender's Area properties)
Rect = Tuple[int, int, int, int]

# tolerance for "touching" comparisons between region rects (Blender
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
                 height_pct: float = DEFAULT_HEIGHT_PCT) -> Tuple[str, float]:
    """Return ``(direction, factor)`` for ``bpy.ops.screen.area_split``.

    The returned factor places the *new* area (which becomes the chat) on
    the requested side with the requested size:

    * LEFT   -> VERTICAL,   factor = w          (near side, size w)
    * RIGHT  -> VERTICAL,   factor = 1 - w      (far side, size w)
    * BOTTOM -> HORIZONTAL, factor = 1 - h      (far side, size h)
    """
    if side == "LEFT":
        return "VERTICAL", clamp_pct(width_pct) / 100.0
    if side == "RIGHT":
        return "VERTICAL", 1.0 - clamp_pct(width_pct) / 100.0
    if side == "BOTTOM":
        return "HORIZONTAL", 1.0 - clamp_pct(height_pct) / 100.0
    raise ValueError(f"unknown chat placement side: {side!r}")


def _rect(area) -> Rect:
    return (int(area.x), int(area.y), int(area.width), int(area.height))


def classify_side(chat: Rect, viewport: Rect) -> Optional[str]:
    """Classify where ``chat`` sits relative to ``viewport``.

    Returns "LEFT", "RIGHT", "BOTTOM", or None when the areas are not on
    one of the requested sides (e.g. the layout did something unexpected).
    """
    cx, cy, cw, ch = chat
    vx, vy, vw, vh = viewport
    if cw <= 0 or ch <= 0 or vw <= 0 or vh <= 0:
        return None
    v_right = vx + vw
    v_bottom = vy + vh

    vertical_overlap = cy < v_bottom and (cy + ch) > vy
    horizontal_overlap = cx < v_right and (cx + cw) > vx

    # left column: shares the vertical span and ends at the viewport's
    # left edge (allowing the separator gap)
    if vertical_overlap and cx + cw <= vx + _EDGE_TOL:
        return "LEFT"
    # right column
    if vertical_overlap and cx >= v_right - _EDGE_TOL:
        return "RIGHT"
    # bottom row
    if horizontal_overlap and cy >= v_bottom - _EDGE_TOL:
        return "BOTTOM"
    return None


def boundary_cursor(a: Rect, b: Rect) -> Optional[Tuple[int, int]]:
    """Window-pixel cursor position on the shared edge between two rects.

    ``bpy.ops.screen.area_swap`` only accepts a cursor lying on an area
    boundary (its exec looks up the edge under the cursor). This returns
    the midpoint of the gap between two adjacent rects, or None when the
    rects do not share an edge.
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    # vertical adjacency (a left of b, or b left of a)
    if ay < by + bh and (ay + ah) > by:  # vertical overlap
        if abs((ax + aw) - bx) <= _EDGE_TOL:
            return (ax + aw + 2, (max(ay, by) + min(ay + ah, by + bh)) // 2)
        if abs((bx + bw) - ax) <= _EDGE_TOL:
            return (bx + bw + 2, (max(ay, by) + min(ay + ah, by + bh)) // 2)
    # horizontal adjacency (a above b, or b above a)
    if ax < bx + bw and (ax + aw) > bx:  # horizontal overlap
        if abs((ay + ah) - by) <= _EDGE_TOL:
            return ((max(ax, bx) + min(ax + aw, bx + bw)) // 2, ay + ah + 2)
        if abs((by + bh) - ay) <= _EDGE_TOL:
            return ((max(ax, bx) + min(ax + aw, bx + bw)) // 2, by + bh + 2)
    return None