"""Unit tests for the pure chat-placement geometry rules.

The Blender-side application of these rules (area_split, area_join) is
covered by the headless and GUI suites; here we verify the split-factor
mapping and side classification that the bridge relies on.

Coordinate convention: rects use the bottom-left origin (y grows
upward), as reported by Area.x/y in Blender 5.3 — verified empirically
(see core/placement.py docstring).
"""

import pytest

from blender_artisan.core import placement


class TestClamp:
    def test_within_range(self):
        assert placement.clamp_pct(28) == 28

    def test_clamps_to_bounds(self):
        assert placement.clamp_pct(5) == placement.MIN_CHAT_PCT
        assert placement.clamp_pct(90) == placement.MAX_CHAT_PCT

    def test_garbage_falls_back(self):
        assert placement.clamp_pct(None) == placement.DEFAULT_WIDTH_PCT
        assert placement.clamp_pct("nonsense") == placement.DEFAULT_WIDTH_PCT


class TestSplitParams:
    def test_left_uses_near_side(self):
        # new area on the near (left) side takes `factor` of the width
        direction, factor = placement.split_params("LEFT", 28, 30)
        assert direction == "VERTICAL"
        assert factor == pytest.approx(0.28)

    def test_right_uses_far_side(self):
        direction, factor = placement.split_params("RIGHT", 28, 30)
        assert direction == "VERTICAL"
        assert factor == pytest.approx(0.72)

    def test_top_uses_far_side(self):
        # factor > 0.5 puts the new area on the far (top) side with the
        # minority size (1 - factor) — empirically verified on 5.3.1
        direction, factor = placement.split_params("TOP", 28, 30)
        assert direction == "HORIZONTAL"
        assert factor == pytest.approx(0.70)

    def test_bottom_uses_near_side(self):
        # factor <= 0.5 puts the new area on the near (bottom, y-up)
        # side with size == factor — the old code used 1 - h here, which
        # placed the chat ABOVE the viewport
        direction, factor = placement.split_params("BOTTOM", 28, 30)
        assert direction == "HORIZONTAL"
        assert factor == pytest.approx(0.30)

    def test_top_and_bottom_share_height_pct(self):
        _, ft = placement.split_params("TOP", 28, 30)
        _, fb = placement.split_params("BOTTOM", 28, 30)
        # both give the chat a 30% share of the height
        assert min(ft, 1 - ft) == pytest.approx(0.30)
        assert min(fb, 1 - fb) == pytest.approx(0.30)

    def test_inverse_returns_reciprocal(self):
        for side in placement.SIDES:
            _, f = placement.split_params(side, 28, 30)
            _, fi = placement.split_params(side, 28, 30, inverse=True)
            assert f + fi == pytest.approx(1.0)

    def test_sizes_never_exceed_half(self):
        # Blender's split operator can only give the new area the
        # minority side; the mapping must therefore never produce a
        # factor implying a >50% new area
        for side in placement.SIDES:
            _, f = placement.split_params(side, 28, 30)
            minority = min(f, 1.0 - f)
            assert minority <= 0.5 + 1e-9
            assert minority >= placement.MIN_CHAT_PCT / 100.0 - 1e-9

    def test_out_of_range_pct_clamped(self):
        _, f = placement.split_params("LEFT", 90, 30)
        assert f == placement.MAX_CHAT_PCT / 100.0
        _, f = placement.split_params("BOTTOM", 28, 90)
        assert f == placement.MAX_CHAT_PCT / 100.0

    def test_unknown_side_raises(self):
        with pytest.raises(ValueError):
            placement.split_params("MIDDLE")


class TestClassifySide:
    # bottom-left origin (y-up): viewport occupies y 100..400
    VIEWPORT = (100, 100, 400, 300)

    def test_left(self):
        chat = (0, 100, 96, 300)  # ends at viewport left edge (gap 4px)
        assert placement.classify_side(chat, self.VIEWPORT) == "LEFT"

    def test_right(self):
        chat = (504, 100, 100, 300)  # starts at viewport right edge + gap
        assert placement.classify_side(chat, self.VIEWPORT) == "RIGHT"

    def test_bottom_is_lower_y(self):
        # chat BELOW the viewport has the smaller y (y grows upward)
        chat = (100, 0, 400, 96)
        assert placement.classify_side(chat, self.VIEWPORT) == "BOTTOM"

    def test_top_is_higher_y(self):
        chat = (100, 404, 400, 100)
        assert placement.classify_side(chat, self.VIEWPORT) == "TOP"

    def test_all_four_sides_round_trip_with_split_params(self):
        # simulate a 1000x1000 window: split per split_params, place the
        # new area (the chat) per the verified minority-side rule, and
        # give the original viewport the complementary rect (with a small
        # separator gap); classify must agree with the requested side
        for side in placement.SIDES:
            direction, factor = placement.split_params(side, 28, 30)
            size = int(round((factor if factor <= 0.5 else 1 - factor)
                             * 1000))
            near = factor <= 0.5
            if direction == "VERTICAL":
                if near:   # LEFT: chat on the left
                    chat, vp = (0, 0, size, 1000), (size + 4, 0,
                                                    1000 - size - 4, 1000)
                else:      # RIGHT: chat on the right
                    chat, vp = (1000 - size, 0, size, 1000), (0, 0,
                                                              1000 - size - 4,
                                                              1000)
            else:
                if near:   # BOTTOM (y-up): chat at the low-y side
                    chat, vp = (0, 0, 1000, size), (0, size + 4, 1000,
                                                    1000 - size - 4)
                else:      # TOP: chat at the high-y side
                    chat, vp = (0, 1000 - size, 1000, size), (0, 0, 1000,
                                                              1000 - size - 4)
            assert placement.classify_side(chat, vp) == side, (
                f"{side}: factor={factor} chat={chat} vp={vp}")

    def test_zero_sized_rect_is_none(self):
        # the not-yet-settled (0,0,0,0) rect must never classify
        assert placement.classify_side((0, 0, 0, 0), self.VIEWPORT) is None
        assert placement.classify_side((0, 0, 100, 100), (0, 0, 0, 0)) is None

    def test_unrelated_position_is_none(self):
        chat = (150, 150, 50, 50)  # inside the viewport footprint
        assert placement.classify_side(chat, self.VIEWPORT) is None

    def test_disjoint_rows_are_none(self):
        chat = (0, 600, 96, 100)  # left-ish x but far above the viewport
        assert placement.classify_side(chat, self.VIEWPORT) is None


class TestBoundaryCursor:
    def test_vertical_gap_midpoint(self):
        a = (4, 183, 845, 1686)
        b = (856, 183, 1980, 1686)
        cursor = placement.boundary_cursor(a, b)
        assert cursor is not None
        x, y = cursor
        assert 849 <= x <= 856
        assert 183 < y < 183 + 1686

    def test_reversed_order(self):
        a = (856, 183, 1980, 1686)
        b = (4, 183, 845, 1686)
        assert placement.boundary_cursor(a, b) is not None

    def test_horizontal_gap(self):
        a = (4, 183, 2832, 500)
        b = (4, 690, 2832, 1170)
        cursor = placement.boundary_cursor(a, b)
        assert cursor is not None
        _, y = cursor
        assert 683 <= y <= 690

    def test_non_adjacent_returns_none(self):
        a = (0, 0, 100, 100)
        b = (500, 500, 100, 100)
        assert placement.boundary_cursor(a, b) is None