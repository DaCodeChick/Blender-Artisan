"""Tests for pure render-output sanity metrics."""

import pytest

from blender_artisan.engine import imaging


def _rgba(w, h, pixels):
    """pixels: dict (x, y) -> (r,g,b,a) overrides; default transparent."""
    buf = [0.0] * (w * h * 4)
    for (x, y), (r, g, b, a) in pixels.items():
        i = 4 * (y * w + x)
        buf[i:i + 4] = [r, g, b, a]
    return buf


def test_empty_render():
    m = imaging.analyze([0.0] * (4 * 4 * 4), 4, 4)
    assert m["foreground_fraction"] == 0.0
    assert m["foreground_bbox"] is None
    assert m["components"] == 0
    assert m["dark_foreground_fraction"] == 0.0


def test_solid_square_coverage_and_bounds():
    px = _rgba(8, 8, {(x, y): (0.8, 0.8, 0.8, 1.0)
                      for x in range(2, 6) for y in range(2, 6)})
    m = imaging.analyze(px, 8, 8)
    assert m["foreground_fraction"] == pytest.approx(16 / 64)
    assert m["foreground_bbox"] == [2, 2, 5, 5]
    assert m["touches_border"] is False
    assert m["dark_foreground_fraction"] == 0.0
    assert m["components"] == 1


def test_border_contact_detected():
    px = _rgba(8, 8, {(x, 0): (0.8, 0.8, 0.8, 1.0) for x in range(8)})
    m = imaging.analyze(px, 8, 8)
    assert m["touches_border"] is True


def test_dark_foreground_fraction():
    # 2 lit + 2 unlit-but-opaque foreground pixels
    px = _rgba(4, 4, {(0, 0): (0.9, 0.9, 0.9, 1.0), (1, 0): (0.9, 0.9, 0.9, 1.0),
                      (2, 0): (0.0, 0.0, 0.0, 1.0), (3, 0): (0.0, 0.0, 0.0, 1.0)})
    m = imaging.analyze(px, 4, 4)
    assert m["foreground_fraction"] == pytest.approx(4 / 16)
    assert m["dark_foreground_fraction"] == pytest.approx(0.5)


def test_transparent_unlit_pixels_are_not_foreground():
    # opaque black pixels count as foreground-and-dark; alpha=0 pixels do not
    px = _rgba(4, 4, {(0, 0): (0.0, 0.0, 0.0, 1.0), (1, 0): (0.0, 0.0, 0.0, 0.0)})
    m = imaging.analyze(px, 4, 4)
    assert m["foreground_fraction"] == pytest.approx(1 / 16)
    assert m["dark_foreground_fraction"] == 1.0


def test_two_components_disconnected():
    px = _rgba(8, 8, {(1, 1): (0.8, 0.8, 0.8, 1.0), (2, 1): (0.8, 0.8, 0.8, 1.0),
                      (6, 6): (0.8, 0.8, 0.8, 1.0), (6, 5): (0.8, 0.8, 0.8, 1.0)})
    m = imaging.analyze(px, 8, 8)
    assert m["components"] == 2


def test_diag_band_is_eight_components_under_4_connectivity():
    px = _rgba(8, 8, {(x, x): (0.8, 0.8, 0.8, 1.0) for x in range(8)})
    m = imaging.analyze(px, 8, 8)
    # documents the connectivity model: 4-connected flooding leaves each
    # diagonal pixel isolated
    assert m["components"] == 8


def test_uint8_buffers_normalized():
    px = _rgba(4, 4, {(0, 0): (255, 255, 255, 255)})
    m = imaging.analyze(px, 4, 4)
    assert m["foreground_fraction"] == pytest.approx(1 / 16)
    assert m["dark_foreground_fraction"] == 0.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        imaging.analyze([0.0] * 16, 0, 4)
    with pytest.raises(ValueError):
        imaging.analyze([0.0] * 16, 4, 4)


def test_bbox_within():
    assert imaging.bbox_within([2, 2, 5, 5], [0, 0, 7, 7])
    assert imaging.bbox_within([1, 1, 6, 6], [2, 2, 5, 5], tolerance=1.0)
    assert not imaging.bbox_within([0, 0, 7, 7], [2, 2, 5, 5], tolerance=1.0)
    assert imaging.bbox_within(None, [2, 2, 5, 5])