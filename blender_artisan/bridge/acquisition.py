"""Reference acquisition operations (M4 §8/§9).

External agents hand Artisan a *source* (local path, HTTPS URL, or transferred
artifact); this module validates and stages it, then registers it through the
EXISTING reference system (reference_ops' managed-copy/metadata/persistence —
no competing database).

Threading: remote downloads run on daemon worker threads (never Blender's main
thread). The op returns an acquire handle immediately; a bounded bpy timer
poll completes registration on the main thread. Clients poll
``reference.acquire_status``.

Security: URL destinations are DNS-resolved and checked against private/
loopback/reserved ranges before connecting (opt-in override for trusted local
fixtures); the TCP connection is pinned to the checked address (DNS-rebinding
guard); redirects are bounded and each hop re-validated; size and dimension
limits apply; MIME is confirmed by magic bytes, not by the server's claim;
temporary files are cleaned up on failure. No arbitrary filesystem or network
access is exposed: only validated image artifacts become references.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import os
import socket
import ssl
import tempfile
import threading
import time
from typing import Optional
from urllib.parse import urlparse, urljoin

import bpy

from ..engine import acquisition as acq
from ..engine.acquisition import AcquisitionError
from ..core.errors import ArtisanError
from . import reference_ops

# ---------------------------------------------------------------------------
# async download jobs (main-thread registration via bounded timer poll)
# ---------------------------------------------------------------------------

_JOBS: dict = {}
_job_lock = threading.Lock()
_poll_registered = False
_seq = 0


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host, pinned_ip, port=None, timeout=10.0, **kw):
        super().__init__(host, port=port, timeout=timeout, **kw)
        self._pinned_ip = pinned_ip

    def connect(self):  # noqa: D102 — pin TCP to the vetted address
        sock = socket.create_connection((self._pinned_ip, self.port),
                                        timeout=self.timeout)
        self.sock = sock


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, pinned_ip, port=None, timeout=10.0, **kw):
        super().__init__(host, port=port, timeout=timeout, **kw)
        self._pinned_ip = pinned_ip

    def connect(self):  # noqa: D102 — pin TCP, verify cert against hostname
        sock = socket.create_connection((self._pinned_ip, self.port),
                                        timeout=self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _open_url(url: str, allow_private: bool, timeout: float):
    """Fetch with bounded redirects, destination vetting, and pinning."""
    current = url
    for _hop in range(acq.MAX_REDIRECTS + 1):
        parsed = urlparse(current)
        scheme = parsed.scheme
        host = acq.url_host(current)
        port = parsed.port or (443 if scheme == "https" else 80)
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        ips = sorted({i[4][0] for i in infos})
        acq.check_destination(host, ips, allow_private)
        conn_cls = _PinnedHTTPS if scheme == "https" else _PinnedHTTP
        kw = {"timeout": timeout}
        if scheme == "https":
            kw["context"] = ssl.create_default_context()
        conn = conn_cls(host, ips[0], port=port, **kw)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        conn.request("GET", path, headers={"Host": parsed.netloc,
                                           "User-Agent": "artisan-acquisition/1"})
        resp = conn.getresponse()
        if resp.status in (301, 302, 303, 307, 308):
            location = resp.getheader("Location")
            resp.read()
            conn.close()
            if not location:
                raise AcquisitionError(f"redirect {resp.status} without "
                                       "Location header")
            current = urljoin(current, location)
            continue
        if resp.status != 200:
            resp.read()
            conn.close()
            raise AcquisitionError(f"server returned HTTP {resp.status}")
        length = int(resp.getheader("Content-Length") or 0)
        if length > acq.MAX_IMAGE_BYTES:
            conn.close()
            raise AcquisitionError(
                f"Content-Length {length} exceeds limit "
                f"{acq.MAX_IMAGE_BYTES}")
        chunks = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > acq.MAX_IMAGE_BYTES:
                conn.close()
                raise AcquisitionError(
                    f"payload exceeded limit {acq.MAX_IMAGE_BYTES} bytes")
            chunks.append(chunk)
        conn.close()
        return b"".join(chunks), resp.getheader("Content-Type", "")
    raise AcquisitionError("too many redirects "
                           f"(> {acq.MAX_REDIRECTS})")


def _register_staged(ctx, path: str, params: dict, meta: dict) -> dict:
    """Register a staged file through the existing reference system."""
    set_params = {
        "target_name": params["target_name"],
        "role": params.get("role", "custom"),
        "custom_role": params.get("custom_role", "") or params.get("label", ""),
        "projection": params.get("projection", "unknown"),
        "source_path": path,
        "provenance": params.get("provenance", "user"),
        "notes": params.get("notes", ""),
    }
    if set_params["role"] == "custom" and not set_params["custom_role"]:
        # never guess a view label: unassigned sheets get an explicit marker
        set_params["custom_role"] = "unassigned_view"
    result = reference_ops._op_reference_set(ctx, set_params)
    rid = result["reference"]["id"]
    store = reference_ops._store(ctx)
    spec = store.get(rid)
    if spec is not None:
        spec.acquisition = meta
        reference_ops._persist(ctx, store)
        result["reference"] = spec.to_dict()
    return result


def _poll_jobs() -> Optional[float]:
    """Main-thread completion poll (bounded; unregisters when idle).

    Completed jobs are RETAINED so clients can read their outcome idempotently;
    retention is bounded by a TTL sweep inside the same poll.
    """
    global _poll_registered
    done = []
    with _job_lock:
        for jid, job in list(_JOBS.items()):
            if job["state"] in ("done", "error") and job["result"] is None:
                done.append((jid, job))
    for jid, job in done:
        try:
            if job["state"] == "done":
                job["result"] = _register_staged(
                    job["ctx"], job["path"], job["params"], job["meta"])
            else:
                job["result"] = {"status": "error",
                                 "error": job["error"]}
        except Exception as exc:  # noqa: BLE001 — surface, never hang
            job["state"] = "error"
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["result"] = {"status": "error", "error": job["error"]}
        job["finished_at"] = time.monotonic()
    with _job_lock:
        now = time.monotonic()
        stale = [jid for jid, job in _JOBS.items()
                 if job["result"] is not None and job.get("finished_at")
                 and now - job["finished_at"] > 120.0]
        for jid in stale:
            _JOBS.pop(jid, None)
        pending = bool(_JOBS)
    if not pending and _poll_registered:
        try:
            bpy.app.timers.unregister(_poll_jobs)
        except Exception:  # noqa: BLE001
            pass
        _poll_registered = False
        return None
    return 0.1


def _ensure_poll() -> None:
    global _poll_registered
    if not _poll_registered:
        bpy.app.timers.register(_poll_jobs, first_interval=0.1)
        _poll_registered = True


def _start_download(ctx, params: dict, meta_base: dict,
                    allow_private: bool) -> str:
    global _seq
    _seq += 1
    jid = f"acq_{int(time.time())}_{_seq}"
    _JOBS[jid] = {"state": "running", "result": None, "error": None,
                  "ctx": ctx, "params": params, "meta": meta_base,
                  "path": None, "finished_at": None}

    def worker(jid=jid, url=params["url"]):
        job = _JOBS.get(jid)
        if job is None:
            return
        tmp_path = None
        try:
            data, mime = _open_url(url, allow_private, timeout=15.0)
            info = acq.validate_image_bytes(data)
            if info["kind"] not in ("png", "jpeg", "gif", "bmp"):
                raise AcquisitionError(f"content-type {mime!r} but magic "
                                       "bytes say otherwise")
            ext = ".png" if info["kind"] == "png" else \
                (".jpg" if info["kind"] == "jpeg" else
                 (".gif" if info["kind"] == "gif" else ".bmp"))
            fd, tmp_path = tempfile.mkstemp(prefix="artisan_acq_", suffix=ext)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            meta = dict(meta_base)
            meta.update({"source_kind": "url", "source_url": url,
                         "sha256": hashlib.sha256(data).hexdigest(),
                         "bytes": len(data), "kind": info["kind"],
                         "content_type": mime,
                         "width": info["width"], "height": info["height"],
                         "acquired_at": time.time()})
            job["path"] = tmp_path
            job["meta"] = meta
            job["state"] = "done"
        except Exception as exc:  # noqa: BLE001
            if tmp_path:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            job["state"] = "error"
            job["error"] = f"{type(exc).__name__}: {exc}"

    threading.Thread(target=worker, daemon=True,
                     name="artisan-acquisition").start()
    _ensure_poll()
    return jid


# ---------------------------------------------------------------------------
# operations
# ---------------------------------------------------------------------------

def _allow_private_networks(addon_prefs) -> bool:
    """Explicit configuration first (addon preference); the environment
    override exists only so headless tests can exercise the guarded path
    against local fixtures without touching the user's preferences."""
    import os
    if os.environ.get("ARTISAN_ACQUIRE_ALLOW_PRIVATE") == "1":
        return True
    try:
        return bool(addon_prefs.get_prefs()
                    .acquisition_allow_private_networks)
    except Exception:  # noqa: BLE001 — prefs unavailable (headless, no addon)
        return False


def _op_acquire_local(ctx, p: dict) -> dict:
    path = p.get("path", "")
    if not path:
        raise ArtisanError("path is required")
    if not os.path.isfile(path):
        raise ArtisanError(f"not a readable file: {path}")
    if not os.access(path, os.R_OK):
        raise ArtisanError(f"file not readable: {path}")
    size = os.path.getsize(path)
    if size > acq.MAX_IMAGE_BYTES:
        raise ArtisanError(f"file {size} bytes exceeds limit "
                           f"{acq.MAX_IMAGE_BYTES}")
    with open(path, "rb") as fh:
        data = fh.read()
    info = acq.validate_image_bytes(data)
    meta = {"source_kind": "local_file",
            "source_name": os.path.basename(path),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": size, "kind": info["kind"],
            "width": info["width"], "height": info["height"],
            "acquired_at": time.time()}
    result = _register_staged(ctx, path, p, meta)
    result["acquisition"] = meta
    return result


def _op_acquire_url(ctx, p: dict) -> dict:
    url = p.get("url", "")
    if not url:
        raise ArtisanError("url is required")
    acq.url_host(url)  # scheme/host validation, raises on bad input
    from . import addon_prefs
    allow_private = _allow_private_networks(addon_prefs)
    jid = _start_download(ctx, p, {"source_kind": "url_pending"}, allow_private)
    return {"status": "downloading", "acquire_id": jid,
            "note": "download runs off the main thread; poll "
                    "reference.acquire_status"}


def _op_acquire_status(ctx, p: dict) -> dict:
    jid = p.get("acquire_id", "")
    job = _JOBS.get(jid)
    if job is None:
        return {"status": "unknown", "acquire_id": jid}
    if job["state"] in ("done", "error") and job["result"] is not None:
        return {"status": job["state"], "acquire_id": jid,
                **job["result"]}
    if job["state"] in ("done", "error"):
        # download finished but main-thread registration has not run yet;
        # never report "done" before the reference actually exists
        return {"status": "registering", "acquire_id": jid,
                "note": "download complete; waiting for main-thread "
                        "registration (reference not yet available)"}
    return {"status": job["state"], "acquire_id": jid,
            "error": job["error"]}


def _op_acquire_artifact(ctx, p: dict) -> dict:
    b64 = p.get("content_b64", "")
    if not b64:
        raise ArtisanError("content_b64 is required")
    expected_sha = p.get("sha256", "")
    expected_size = int(p.get("size", 0) or 0)
    try:
        data = base64.b64decode(b64, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise ArtisanError(f"content_b64 is not valid base64: {exc}")
    if len(data) > acq.MAX_IMAGE_BYTES:
        raise ArtisanError("artifact exceeds size limit")
    if expected_size and len(data) != expected_size:
        raise ArtisanError(f"size mismatch: declared {expected_size}, "
                           f"received {len(data)}")
    if expected_sha:
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_sha:
            raise ArtisanError(f"hash mismatch: declared {expected_sha}, "
                               f"received {actual}")
    info = acq.validate_image_bytes(data)
    name = acq.safe_filename(p.get("name", "artifact"), fallback="artifact")
    ext = ".png" if info["kind"] == "png" else \
        (".jpg" if info["kind"] == "jpeg" else
         (".gif" if info["kind"] == "gif" else ".bmp"))
    ref_dir = os.path.join(ctx.project_dir, "references")
    os.makedirs(ref_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="artisan_artifact_", suffix=ext,
                                    dir=ref_dir)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    meta = {"source_kind": "artifact_transfer", "source_name": name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data), "kind": info["kind"],
            "width": info["width"], "height": info["height"],
            "acquired_at": time.time()}
    result = _register_staged(ctx, tmp_path, p, meta)
    result["acquisition"] = meta
    return result


def _op_crop(ctx, p: dict) -> dict:
    """Explicit crop of an existing reference into a new managed artifact.

    Crop coordinates are user/agent-supplied; view roles are never inferred
    from image content. Without an explicit role the new reference is
    registered as custom/unassigned_view (evidence-sufficient labeling).
    """
    rid = p.get("reference_id", "")
    store = reference_ops._store(ctx)
    spec = store.get(rid)
    if spec is None:
        raise ArtisanError(f"unknown reference {rid!r}")
    src_path = spec.effective_path(ctx.project_dir)
    if not os.path.isfile(src_path):
        raise ArtisanError(f"reference source file missing: {src_path}")
    x, y = int(p.get("x", 0)), int(p.get("y", 0))
    w, h = int(p.get("width", 0)), int(p.get("height", 0))
    if w <= 0 or h <= 0:
        raise ArtisanError("crop width/height must be positive")
    if spec.width_px and (x + w > spec.width_px or y + h > spec.height_px):
        raise ArtisanError(
            f"crop {w}x{h}+{x}+{y} outside source bounds "
            f"{spec.width_px}x{spec.height_px}")
    img = bpy.data.images.load(src_path)
    try:
        sw, sh = img.size
        pixels = list(img.pixels)  # bottom-up RGBA
        # convert top-left origin crop rect to bottom-up row index
        y0 = sh - (y + h)
        new = bpy.data.images.new(f"{rid}_crop", w, h, alpha=True)
        out = []
        for row in range(h):
            src_row = (y0 + row) * sw
            out.extend(pixels[(src_row + x) * 4:(src_row + x + w) * 4])
        new.pixels = out
        ref_dir = os.path.join(ctx.project_dir, "references")
        os.makedirs(ref_dir, exist_ok=True)
        out_path = os.path.join(ref_dir, f"{rid}_crop.png")
        new.filepath_raw = out_path
        new.file_format = "PNG"
        new.save()
        bpy.data.images.remove(new)
    finally:
        bpy.data.images.remove(img)
    meta = {"source_kind": "crop", "source_reference": rid,
            "crop": [x, y, w, h], "acquired_at": time.time()}
    result = _register_staged(ctx, out_path, p, meta)
    # provenance for the cropped artifact itself (hash/size/dimensions)
    try:
        import hashlib
        with open(out_path, "rb") as fh:
            data = fh.read()
        meta.update({"sha256": hashlib.sha256(data).hexdigest(),
                     "bytes": len(data), "width": w, "height": h})
    except OSError:
        pass
    result["acquisition"] = meta
    return result


def register_all(reg) -> None:
    from ..core.params import ParamGroup, ParamSpec
    from ..core.registry import Operation
    from .documents import (document_info, document_extract_images)  # noqa: F401

    reg.register(Operation(
        name="document.info",
        summary="Inspect a reference-bearing document (format, pages).",
        description="Validates the document and reports kind/pages/bytes. "
                    "Unsupported formats fail clearly. Active content is "
                    "never executed.",
        params=ParamGroup([ParamSpec(name="path", type="string",
                                     required=True)]),
        tags=["document", "pdf", "acquisition"],
        handler=lambda ctx, p: document_info(p | {"_ctx": ctx})))

    reg.register(Operation(
        name="document.extract_images",
        summary="Render/extract PDF pages as registered reference views.",
        description="One shared target_name for every extracted view; explicit "
                    "per-page roles; page provenance preserved. Requires "
                    "PyMuPDF; absence fails clearly.",
        params=ParamGroup([
            ParamSpec(name="path", type="string", required=True),
            ParamSpec(name="target_name", type="string", required=True),
            ParamSpec(name="pages", type="array",
                      items=ParamSpec(name="n", type="integer")),
            ParamSpec(name="dpi", type="integer", default=150, min=36,
                      max=300),
            ParamSpec(name="roles", type="object",
                      description="Optional {page: role} explicit assignments"),
            ParamSpec(name="projection", type="enum",
                      enum=["orthographic", "perspective", "unknown"],
                      default="unknown"),
            ParamSpec(name="notes", type="string", default=""),
        ]),
        tags=["document", "pdf", "acquisition"],
        handler=lambda ctx, p: document_extract_images(p | {"_ctx": ctx})))

    target_spec = ParamSpec(name="target_name", type="string", required=True,
                            description="Object/component this reference "
                                        "constrains (shared across views of "
                                        "one subject).")
    role_spec = ParamSpec(
        name="role", type="enum",
        enum=["front", "back", "left", "right", "top", "bottom",
              "three_quarter", "custom"],
        default="custom",
        description="Explicit view role. Omit for sheet crops without "
                    "evidence: registered as custom/unassigned_view, never "
                    "guessed.")
    common = [target_spec, role_spec,
              ParamSpec(name="custom_role", type="string",
                        description="Label when role=custom."),
              ParamSpec(name="projection", type="enum",
                        enum=["orthographic", "perspective", "unknown"],
                        default="unknown"),
              ParamSpec(name="notes", type="string", default="")]

    reg.register(Operation(
        name="reference.acquire_local",
        summary="Acquire and register a local image file as a reference.",
        description="Validates readability, magic-byte format, size and "
                    "dimensions, then registers through the existing "
                    "reference system (managed copy + provenance). Unicode "
                    "paths and spaces are supported. The file must be "
                    "visible to Blender's process.",
        params=ParamGroup(common + [
            ParamSpec(name="path", type="string", required=True,
                      description="Local image path (png/jpeg/gif/bmp)."),
        ]),
        tags=["reference", "acquisition", "local"],
        handler=_op_acquire_local))

    reg.register(Operation(
        name="reference.acquire_url",
        summary="Acquire and register an image from an HTTPS/HTTP URL.",
        description="Downloads off the main thread with timeout, redirect "
                    "limit, size limit, magic-byte validation, and "
                    "private/loopback destination restrictions (DNS-rebinding "
                    "safe). Returns an acquire_id; poll "
                    "reference.acquire_status for the registered reference.",
        params=ParamGroup(common + [
            ParamSpec(name="url", type="string", required=True),
        ]),
        tags=["reference", "acquisition", "url"],
        handler=_op_acquire_url))

    reg.register(Operation(
        name="reference.acquire_status",
        summary="Poll an asynchronous acquisition job.",
        description="Returns {status: downloading|done|error|unknown} and, "
                    "when done, the registered reference.",
        params=ParamGroup([
            ParamSpec(name="acquire_id", type="string", required=True),
        ]),
        tags=["reference", "acquisition", "status"],
        handler=_op_acquire_status))

    reg.register(Operation(
        name="reference.acquire_artifact",
        summary="Register image bytes transferred by an external agent.",
        description="Bounded, hash-verified artifact transfer for agents "
                    "that do not share Blender's filesystem. Content must be "
                    "base64 image bytes with declared sha256/size; arbitrary "
                    "filesystem reads are never exposed.",
        params=ParamGroup(common + [
            ParamSpec(name="content_b64", type="string", required=True),
            ParamSpec(name="sha256", type="string", required=True),
            ParamSpec(name="size", type="integer", required=True, min=1),
            ParamSpec(name="name", type="string", default="artifact"),
        ]),
        tags=["reference", "acquisition", "artifact"],
        handler=_op_acquire_artifact))

    reg.register(Operation(
        name="reference.crop",
        summary="Extract an explicit crop region of a reference as a new "
                "reference.",
        description="For multi-view sheets: register one view per crop with "
                    "shared target identity and preserved provenance "
                    "(source reference + crop rect). View roles are only "
                    "taken from explicit parameters — never inferred.",
        params=ParamGroup([
            ParamSpec(name="reference_id", type="string", required=True),
            ParamSpec(name="x", type="integer", required=True, min=0),
            ParamSpec(name="y", type="integer", required=True, min=0),
            ParamSpec(name="width", type="integer", required=True, min=1),
            ParamSpec(name="height", type="integer", required=True, min=1),
            target_spec, role_spec,
            ParamSpec(name="custom_role", type="string"),
            ParamSpec(name="projection", type="enum",
                      enum=["orthographic", "perspective", "unknown"],
                      default="unknown"),
            ParamSpec(name="notes", type="string", default=""),
        ]),
        tags=["reference", "sheet", "crop"],
        handler=_op_crop))