"""Optional document acquisition handlers (M4 §11).

Supports practical reference-bearing documents — PDFs first — without making
document tooling a core dependency: PyMuPDF (``fitz``) is imported lazily and
its absence fails clearly with an actionable message. Active document content
is never executed; extracted/rendered page images are validated image
artifacts registered through the existing reference system with page
provenance. Not every extracted image is treated as an independent target:
callers pass one shared ``target_name`` and explicit per-view roles.
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import List, Optional

from ..core.errors import ArtisanError
from . import acquisition as _acq

MAX_DOCUMENT_BYTES = 50 * 1024 * 1024
MAX_PAGES = 24
RENDER_DPI = 150


def _require_fitz():
    try:
        import fitz  # PyMuPDF
        return fitz
    except ImportError:
        raise ArtisanError(
            "PDF document support requires PyMuPDF (fitz), which is not "
            "installed; install it in the Blender Python environment or "
            "provide page images directly")


def document_info(p: dict) -> dict:
    path = p.get("path", "")
    if not path or not os.path.isfile(path):
        raise ArtisanError(f"not a readable file: {path}")
    size = os.path.getsize(path)
    if size > MAX_DOCUMENT_BYTES:
        raise ArtisanError(f"document {size} bytes exceeds limit "
                           f"{MAX_DOCUMENT_BYTES}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        fitz = _require_fitz()
        doc = fitz.open(path)
        try:
            return {"kind": "pdf", "pages": doc.page_count,
                    "bytes": size, "path": path}
        finally:
            doc.close()
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp"):
        return {"kind": "image", "pages": 1, "bytes": size, "path": path}
    raise ArtisanError(
        f"unsupported document format {ext!r}; supported: pdf, png, jpeg, "
        "gif, bmp")


def document_extract_images(p: dict) -> dict:
    """Render/extract validated page images and register them as references.

    Params: path, target_name, pages (optional 1-based list), dpi (capped),
    role per page optional, notes. Returns registered references + provenance.
    """
    path = p.get("path", "")
    target = p.get("target_name", "")
    if not target:
        raise ArtisanError("target_name is required: every extracted view "
                           "belongs to ONE modeling target")
    info = document_info(p)
    if info["kind"] != "pdf":
        raise ArtisanError("document_extract_images handles PDFs; image "
                           "files register directly via "
                           "reference.acquire_local")
    fitz = _require_fitz()
    pages = p.get("pages") or list(range(1, min(info["pages"], MAX_PAGES) + 1))
    if len(pages) > MAX_PAGES:
        raise ArtisanError(f"page selection exceeds limit {MAX_PAGES}")
    dpi = min(int(p.get("dpi", RENDER_DPI)), 300)
    roles = p.get("roles") or {}
    doc = fitz.open(path)
    registered = []
    try:
        ref_dir = os.path.join(_project_dir(p), "references")
        os.makedirs(ref_dir, exist_ok=True)
        for page_no in pages:
            if not 1 <= int(page_no) <= doc.page_count:
                raise ArtisanError(f"page {page_no} outside document range "
                                   f"1..{doc.page_count}")
            page = doc.load_page(int(page_no) - 1)
            pix = page.get_pixmap(dpi=dpi)
            data = pix.tobytes("png")
            _acq.validate_image_bytes(data)
            out_path = os.path.join(
                ref_dir, f"doc_page_{int(page_no):03d}.png")
            with open(out_path, "wb") as fh:
                fh.write(data)
            role = roles.get(str(page_no), "custom")
            result = _acq._register_staged(
                p.get("_ctx"), out_path,
                {"target_name": target, "role": role,
                 "custom_role": roles.get(f"{page_no}_label", "")
                 or "unassigned_view",
                 "projection": p.get("projection", "unknown"),
                 "notes": p.get("notes", "")},
                {"source_kind": "document_page", "source_path": path,
                 "page": int(page_no), "dpi": dpi,
                 "sha256": hashlib.sha256(data).hexdigest(),
                 "bytes": len(data), "acquired_at": time.time()})
            registered.append(result["reference"])
    finally:
        doc.close()
    return {"references": registered, "count": len(registered),
            "source": path, "target_name": target}


def _project_dir(p: dict) -> str:
    ctx = p.get("_ctx")
    if ctx is None:
        raise ArtisanError("internal: context missing")
    return ctx.project_dir