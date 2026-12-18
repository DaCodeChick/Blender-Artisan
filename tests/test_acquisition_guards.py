"""Pure tests for acquisition guards (M4 §8/§15): magic sniffing, dimension
parsing, SSRF destination checks, safe filenames, payload validation.

No network, no Blender, no Pi.
"""

import struct

import pytest

from blender_artisan.engine import acquisition as acq
from blender_artisan.engine.acquisition import AcquisitionError

# a real 1x1 PNG (8-byte signature + IHDR + IDAT + IEND, minimal valid enough
# for magic/dimension parsing)
_PNG_1x1 = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06"
    b"\x00\x00\x00\x1f\x15\xc4\x89"
    b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _jpeg_header(w=16, h=32):
    return (b"\xff\xd8\xff\xc0" + struct.pack(">H", 17) +
            struct.pack(">BHH", 8, h, w) + b"\x00" * 8)


def test_sniff_magic_bytes():
    assert acq.sniff_image_kind(_PNG_1x1) == "png"
    assert acq.sniff_image_kind(b"\xff\xd8\xff\xe0....") == "jpeg"
    assert acq.sniff_image_kind(b"GIF89a....") == "gif"
    assert acq.sniff_image_kind(b"not an image") is None


def test_png_and_jpeg_dimension_parsing():
    assert acq.png_dimensions(_PNG_1x1) == (1, 1)
    assert acq.jpeg_dimensions(_jpeg_header(640, 480)) == (640, 480)
    assert acq.jpeg_dimensions(b"\xff\xd8") is None
    big = _PNG_1x1[:16] + struct.pack(">II", 9999, 9999) + _PNG_1x1[24:]
    assert acq.png_dimensions(big) == (9999, 9999)


def test_private_address_detection():
    for ip in ("127.0.0.1", "10.0.0.5", "192.168.1.10", "169.254.1.1",
               "::1", "fe80::1", "0.0.0.0"):
        assert acq.is_private_address(ip), ip
    for ip in ("8.8.8.8", "1.1.1.1", "93.184.216.34"):
        assert not acq.is_private_address(ip), ip
    assert acq.is_private_address("garbage")  # unparseable = unsafe


def test_check_destination_ssrf_guard():
    with pytest.raises(AcquisitionError):
        acq.check_destination("internal.example", ["10.0.0.7"], False)
    res = acq.check_destination("public.example", ["93.184.216.34"], False)
    assert res["allowed"]
    res = acq.check_destination("fixture.local", ["127.0.0.1"], True)
    assert res["allowed"]  # explicit opt-in for trusted local fixtures
    with pytest.raises(AcquisitionError):
        acq.check_destination("noresolve.example", [], False)
    with pytest.raises(AcquisitionError):
        acq.check_destination("", ["1.2.3.4"], False)


def test_safe_filename():
    assert acq.safe_filename("../../etc/passwd") == "passwd"
    assert acq.safe_filename("my ref sheet.png") == "my ref sheet.png"
    assert acq.safe_filename("üñîçø∂ é.jpg") == "______ ___.jpg" or \
        acq.safe_filename("üñîçø∂ é.jpg").endswith(".jpg")
    assert acq.safe_filename("") == "reference"
    assert acq.safe_filename("a" * 200 + ".png").endswith(".png")
    assert len(acq.safe_filename("a" * 200 + ".png")) <= 120


def test_url_host_scheme_restriction():
    assert acq.url_host("https://example.com/a.png") == "example.com"
    assert acq.url_host("http://example.com:8080/x") == "example.com"
    with pytest.raises(AcquisitionError):
        acq.url_host("ftp://example.com/x.png")
    with pytest.raises(AcquisitionError):
        acq.url_host("file:///etc/passwd")


def test_validate_image_bytes():
    info = acq.validate_image_bytes(_PNG_1x1)
    assert info["kind"] == "png" and info["width"] == 1
    with pytest.raises(AcquisitionError):
        acq.validate_image_bytes(b"")
    with pytest.raises(AcquisitionError):
        acq.validate_image_bytes(b"MZ\x90\x00 exe")  # not an image
    with pytest.raises(AcquisitionError):
        acq.validate_image_bytes(_PNG_1x1[:20])  # truncated
    with pytest.raises(AcquisitionError):
        acq.validate_image_bytes(_PNG_1x1, max_bytes=10)
    big = _PNG_1x1[:16] + struct.pack(">II", 9000, 9000) + _PNG_1x1[24:]
    with pytest.raises(AcquisitionError):
        acq.validate_image_bytes(big, max_dim=8192)