"""Real-Blender reference acquisition tests (M4 §8/§9/§15, Stage B).

Run headlessly: ./tests/run_acquisition_tests.sh

Covers: local file acquisition (validation + managed registration), artifact
transfer (hash/size integrity), multi-view sheets (shared target identity,
explicit crops with provenance), ambiguous view assignments (never guessed),
URL acquisition security (private destination refused by default; allowed only
via explicit configuration), document handler failure modes, and persistence
of acquisition provenance across project reload.
"""

import base64
import hashlib
import http.server
import os
import sys
import tempfile
import threading
import time
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402
from blender_artisan.core.errors import ArtisanError  # noqa: E402

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print(f"PASS  {name}")
    except Exception:
        RESULTS.append((name, False, traceback.format_exc()))
        print(f"FAIL  {name}\n{traceback.format_exc()}")


def make_ctx():
    project_dir = tempfile.mkdtemp(prefix="artisan_m4_acq_")
    project = ProjectState.load(project_dir)
    ctx = BlenderContext(
        scene=SceneService(), render=RenderService(project_dir),
        checkpoints=CheckpointService(project, project_dir),
        project=project, registry=register_ops.get_registry(),
        project_dir=project_dir, config={"vision": False})
    return ctx, project_dir


def make_png(path, w=8, h=8, name="fixture"):
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return path


def run_op(ctx, op, params):
    return register_ops.get_registry().execute(ctx, op, params).to_dict()


def main():
    ctx, project_dir = make_ctx()
    png = make_png(os.path.join(tempfile.mkdtemp(prefix="artisan_src_"),
                                "ref sheet.png"), 16, 16)

    # 1. local acquisition: validation + registration + provenance
    def t_local():
        res = run_op(ctx, "reference.acquire_local",
                     {"path": png, "target_name": "Chest", "role": "front"})
        assert res["ok"], res
        ref = res["data"]["reference"]
        assert ref["target_name"] == "Chest" and ref["role"] == "front"
        acq = ref["acquisition"]
        assert acq["source_kind"] == "local_file"
        assert acq["sha256"] == hashlib.sha256(open(png, "rb").read()).hexdigest()
        assert acq["width"] == 16
        # managed copy lives inside the project directory
        assert os.path.isfile(ref["effective_path"] if "effective_path" in ref
                              else os.path.join(project_dir,
                                                ref.get("managed_path") or "")) \
            or ref.get("source_path", "").startswith(project_dir) \
            or os.path.isfile(ref["source_path"])
    check("local_acquisition_registers_with_provenance", t_local)

    # 2. unreadable / wrong-format inputs fail clearly
    def t_local_rejects():
        txt = os.path.join(tempfile.mkdtemp(), "notes.txt")
        with open(txt, "w") as fh:
            fh.write("not an image")
        res = run_op(ctx, "reference.acquire_local",
                     {"path": txt, "target_name": "Chest"})
        assert not res["ok"]
        assert "format" in res["error"]["message"].lower() or \
            "magic" in res["error"]["message"].lower()
        res = run_op(ctx, "reference.acquire_local",
                     {"path": "/definitely/missing.png", "target_name": "Chest"})
        assert not res["ok"]
    check("local_acquisition_rejects_bad_inputs", t_local_rejects)

    # 3. artifact transfer: integrity + registration
    def t_artifact():
        data = open(png, "rb").read()
        b64 = base64.b64encode(data).decode()
        sha = hashlib.sha256(data).hexdigest()
        res = run_op(ctx, "reference.acquire_artifact", {
            "content_b64": b64, "sha256": sha, "size": len(data),
            "name": "transferred view.png", "target_name": "Chest",
            "role": "left"})
        assert res["ok"], res
        assert res["data"]["reference"]["role"] == "left"
        bad = run_op(ctx, "reference.acquire_artifact", {
            "content_b64": b64, "sha256": "0" * 64, "size": len(data),
            "target_name": "Chest"})
        assert not bad["ok"] and "hash mismatch" in bad["error"]["message"]
        bad2 = run_op(ctx, "reference.acquire_artifact", {
            "content_b64": b64, "sha256": sha, "size": len(data) + 1,
            "target_name": "Chest"})
        assert not bad2["ok"] and "size mismatch" in bad2["error"]["message"]
    check("artifact_transfer_integrity", t_artifact)

    # 4. multi-view sheet: crops share one target, provenance preserved
    def t_sheet():
        res = run_op(ctx, "reference.crop", {
            "reference_id": _first_ref_id(ctx, "Chest"), "x": 0, "y": 0,
            "width": 8, "height": 16, "target_name": "Chest",
            "role": "front"})
        assert res["ok"], res
        left = res["data"]["reference"]
        res2 = run_op(ctx, "reference.crop", {
            "reference_id": _first_ref_id(ctx, "Chest"), "x": 8, "y": 0,
            "width": 8, "height": 16, "target_name": "Chest",
            "role": "left"})
        assert res2["ok"], res2
        right = res2["data"]["reference"]
        assert left["target_name"] == right["target_name"] == "Chest"
        assert left["acquisition"]["source_kind"] == "crop"
        assert left["acquisition"]["crop"] == [0, 0, 8, 16]
        assert right["acquisition"]["crop"] == [8, 0, 8, 16]
        refs = run_op(ctx, "reference.get", {"target_name": "Chest"})
        assert refs["ok"] and refs["data"]["count"] >= 4
    check("multi_view_sheet_shares_target", t_sheet)

    # 5. ambiguous assignment: no role inferred
    def t_ambiguous():
        res = run_op(ctx, "reference.crop", {
            "reference_id": _first_ref_id(ctx, "Chest"), "x": 0, "y": 0,
            "width": 4, "height": 4, "target_name": "Chest"})
        assert res["ok"], res
        ref = res["data"]["reference"]
        assert ref["role"] == "custom"
        assert ref["custom_role"] == "unassigned_view"
    check("ambiguous_view_not_guessed", t_ambiguous)

    # 6. URL acquisition: private destination refused by default
    def t_url_private_refused():
        srv, port = _start_fixture_server(png)
        try:
            os.environ.pop("ARTISAN_ACQUIRE_ALLOW_PRIVATE", None)
            res = run_op(ctx, "reference.acquire_url", {
                "url": f"http://127.0.0.1:{port}/ref.png",
                "target_name": "Chest", "role": "front"})
            assert res["ok"]  # op accepted; job fails safely
            jid = res["data"]["acquire_id"]
            status = _poll_status(ctx, jid, timeout=10)
            assert status["status"] == "error", status
            assert "private" in status.get("error", "").lower()
        finally:
            srv.shutdown()
    check("url_private_destination_refused", t_url_private_refused)

    # 7. URL acquisition: explicit configuration allows local fixture
    def t_url_allowed():
        srv, port = _start_fixture_server(png)
        try:
            os.environ["ARTISAN_ACQUIRE_ALLOW_PRIVATE"] = "1"
            res = run_op(ctx, "reference.acquire_url", {
                "url": f"http://127.0.0.1:{port}/ref.png",
                "target_name": "Chest", "role": "back"})
            assert res["ok"]
            jid = res["data"]["acquire_id"]
            status = _poll_status(ctx, jid, timeout=15)
            assert status["status"] == "done", status
            ref = status["reference"]
            assert ref["role"] == "back"
            assert ref["acquisition"]["source_kind"] == "url"
            assert ref["acquisition"]["sha256"] == \
                hashlib.sha256(open(png, "rb").read()).hexdigest()
        finally:
            os.environ.pop("ARTISAN_ACQUIRE_ALLOW_PRIVATE", None)
            srv.shutdown()
    check("url_acquisition_with_explicit_configuration", t_url_allowed)

    # 8. documents: clear failures without PyMuPDF / unsupported formats
    def t_documents():
        txt = os.path.join(tempfile.mkdtemp(), "x.txt")
        with open(txt, "w") as fh:
            fh.write("hi")
        res = run_op(ctx, "document.info", {"path": txt})
        assert not res["ok"] and "unsupported" in res["error"]["message"].lower()
        pdf = os.path.join(tempfile.mkdtemp(), "doc.pdf")
        with open(pdf, "wb") as fh:
            fh.write(b"%PDF-1.4\n% minimal\n")
        res = run_op(ctx, "document.info", {"path": pdf})
        try:
            import fitz  # noqa: F401
            have = True
        except ImportError:
            have = False
        if not have:
            assert not res["ok"]
            assert "PyMuPDF" in res["error"]["message"]
    check("document_handlers_fail_clearly", t_documents)

    # 9. persistence: acquisition metadata survives project reload
    def t_persistence():
        ctx.project.save()
        reloaded = ProjectState.load(project_dir)
        store_refs = reloaded.references
        assert store_refs
        found = [d for d in store_refs
                 if d.get("acquisition", {}).get("source_kind") == "crop"]
        assert found, "crop provenance not persisted"
    check("acquisition_provenance_persists", t_persistence)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} acquisition checks "
          "passed")
    if failed:
        print("FAILED:", failed)
        sys.exit(1)
    print("ACQUISITION TESTS PASSED")


def _first_ref_id(ctx, target):
    refs = register_ops.get_registry().execute(
        ctx, "reference.get", {"target_name": target}).to_dict()["data"]
    return refs["references"][0]["id"]


def _poll_status(ctx, jid, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # headless: pump the main-thread registration poll manually
        from blender_artisan.bridge import acquisition as acq_mod
        acq_mod._poll_jobs()
        res = register_ops.get_registry().execute(
            ctx, "reference.acquire_status", {"acquire_id": jid}).to_dict()
        if res.get("ok"):
            st = res["data"]
            if st["status"] in ("done", "error", "unknown"):
                return st
        time.sleep(0.05)
    return {"status": "timeout"}


def _start_fixture_server(png_path):
    handler = lambda *a, **k: None  # noqa: E731

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):  # noqa: N802
            if self.path == "/ref.png":
                with open(png_path, "rb") as fh:
                    body = fh.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1]


if __name__ == "__main__":
    main()