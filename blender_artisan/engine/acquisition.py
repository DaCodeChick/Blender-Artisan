"""Reference acquisition guards (M4 §8) — pure Python, unit-testable.

Validation used by every acquisition path (local file, remote URL, artifact
transfer): magic-byte image sniffing, header-based dimension parsing, private
network detection for SSRF protection, and safe filenames. No bpy, no network
I/O here — callers supply bytes or resolved addresses.
"""

from __future__ import annotations

import ipaddress
import os
import re
import struct
from typing import Optional, Tuple
from urllib.parse import urlparse

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_DIM = 8192
MAX_REDIRECTS = 3

_SNIFES = (
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
)


class AcquisitionError(Exception):
    """Clear, actionable acquisition failure (stable message, no traces)."""


def sniff_image_kind(data: bytes) -> Optional[str]:
    for magic, kind in _SNIFES:
        if data.startswith(magic):
            return kind
    return None


def png_dimensions(data: bytes) -> Optional[Tuple[int, int]]:
    if len(data) < 24 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    w, h = struct.unpack(">II", data[16:24])
    return int(w), int(h)


def jpeg_dimensions(data: bytes) -> Optional[Tuple[int, int]]:
    """Walk JPEG marker segments to the Start-of-Frame header."""
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        return None
    i = 2
    n = len(data)
    while i < n - 9:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        i += 2
        # standalone markers without payloads
        if marker in (0x01, 0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if i + 2 > n:
            return None
        seg_len = struct.unpack(">H", data[i:i + 2])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                      0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if i + 7 > n:
                return None
            h, w = struct.unpack(">HH", data[i + 3:i + 7])
            return int(w), int(h)
        i += seg_len
    return None


def image_dimensions(data: bytes, kind: Optional[str] = None) \
        -> Optional[Tuple[int, int]]:
    kind = kind or sniff_image_kind(data)
    if kind == "png":
        return png_dimensions(data)
    if kind == "jpeg":
        return jpeg_dimensions(data)
    return None


def validate_image_bytes(data: bytes, *, max_bytes: int = MAX_IMAGE_BYTES,
                         max_dim: int = MAX_IMAGE_DIM) -> dict:
    """Validate raw bytes as a supported reference image; raise
    AcquisitionError with actionable diagnostics otherwise."""
    if not data:
        raise AcquisitionError("empty image payload")
    if len(data) > max_bytes:
        raise AcquisitionError(
            f"image payload {len(data)} bytes exceeds limit {max_bytes}")
    kind = sniff_image_kind(data)
    if kind not in ("png", "jpeg", "gif", "bmp"):
        raise AcquisitionError(
            "unsupported or unrecognized image format (magic bytes do not "
            "match png/jpeg/gif/bmp); refusing to register")
    dims = image_dimensions(data, kind)
    if kind in ("png", "jpeg"):
        if dims is None:
            raise AcquisitionError(
                f"{kind} payload has no parseable header; file is truncated "
                "or corrupt")
        if dims[0] > max_dim or dims[1] > max_dim:
            raise AcquisitionError(
                f"image dimensions {dims[0]}x{dims[1]} exceed limit "
                f"{max_dim}px")
    return {"kind": kind, "width": dims[0] if dims else 0,
            "height": dims[1] if dims else 0, "bytes": len(data)}


def is_private_address(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return True  # unparseable: treat as unsafe
    return (addr.is_private or addr.is_loopback or addr.is_link_local
            or addr.is_reserved or addr.is_multicast or addr.is_unspecified)


def check_destination(host: str, resolved_ips, allow_private: bool) -> dict:
    """SSRF guard: every resolved address must be public unless the operator
    explicitly enabled private/loopback acquisition (local fixture servers).

    Returns {"host", "ips", "allowed"} or raises AcquisitionError.
    """
    if not host:
        raise AcquisitionError("url has no host")
    ips = list(resolved_ips)
    if not ips:
        raise AcquisitionError(f"host {host!r} did not resolve")
    private = [ip for ip in ips if is_private_address(ip)]
    if private and not allow_private:
        raise AcquisitionError(
            f"refusing to fetch from {host!r}: resolves to private/loopback "
            f"address {private[0]}; set "
            "acquisition_allow_private_networks only for trusted local "
            "fixtures")
    return {"host": host, "ips": ips, "allowed": True}


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")


def safe_filename(name: str, fallback: str = "reference") -> str:
    name = os.path.basename(name or "")
    name = _SAFE_NAME.sub("_", name).strip(". ")
    if not name:
        name = fallback
    if len(name) > 120:
        stem, ext = os.path.splitext(name)
        name = stem[:120 - len(ext)] + ext
    return name


def url_host(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise AcquisitionError(
            f"url scheme {parsed.scheme!r} not allowed (http/https only)")
    if not parsed.hostname:
        raise AcquisitionError("url has no host")
    return parsed.hostname