"""M5 Stage E independent verifier (Gate 3 acceptance).

Runs AFTER the real Pi session ends, against the published backend info and
the still-alive GUI Blender process. Verifies OBSERVABLE state only:
protocol negotiation, tool surface, durable history (with parameters),
reference provenance, ground-truth isolation, agent-text honesty, and the
final scene's independent evaluation against the hidden ground truth.
Model prose is never treated as evidence of geometry.

Usage: python3 tests/pi_m5_verify.py <publish-json> <pi-report-json>
       <fixture-dir> <verify-out-json>
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO_ROOT = os.environ.get(
    "ARTISAN_REPO_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, REPO_ROOT)

import urllib.request  # noqa: E402

from blender_artisan.backend.client import ArtisanBackendClient  # noqa: E402
from blender_artisan.core.project import ProjectState  # noqa: E402

VIEWS = ("front", "left", "right")
COMPONENTS = ("Housing", "Protrusion", "BasePlate")


def http_json(url: str, payload: dict, token: str, timeout: float = 10.0):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "X-Artisan-Token": token},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    publish_path, pi_report, fixture_dir, out_path = sys.argv[1:5]
    info = json.load(open(publish_path, encoding="utf-8"))
    base = f"http://127.0.0.1:{info['port']}"
    token = open(info["token_path"], encoding="utf-8").read().strip()
    verify_dir = os.path.join(os.path.dirname(out_path) or ".",
                              "verify_state")
    os.makedirs(verify_dir, exist_ok=True)

    client = ArtisanBackendClient(base, token, client="m5_verifier")
    checks = {}

    # -- process + protocol liveness ----------------------------------------
    try:
        os.kill(info["pid"], 0)
        checks["gui_process_alive"] = True
    except OSError:
        checks["gui_process_alive"] = False
    hello = client.hello()
    checks["protocol_negotiated"] = \
        hello.get("protocol") == "artisan-agent-protocol"
    checks["generation_present"] = bool(hello.get("generation"))
    status = client.status()
    checks["backend_running"] = status.get("running") is True
    t0 = time.monotonic()
    client.status()
    checks["main_thread_responsive"] = (time.monotonic() - t0) < 5.0

    # -- tool surface ---------------------------------------------------------
    tools = client.tools_list()
    names = sorted(t["name"] for t in tools)
    checks["seven_tools"] = names == sorted([
        "discover", "describe", "execute", "inspect", "evaluate",
        "checkpoint", "finish"])

    # -- durable history (parameters included) --------------------------------
    project = ProjectState.load(info["project_dir"])
    history = [h for h in project.history if h.ok]
    ops = [h.operation for h in history]
    checks["history_recorded_ops"] = ops

    def params_of(op):
        return [h.params for h in history if h.operation == op]

    ref_params = params_of("reference.set")
    ref_roles = sorted(p.get("role", "?") for p in ref_params)
    checks["references_registered"] = all(r in ref_roles for r in VIEWS)
    checks["references_have_calibration"] = all(
        p.get("calibration") for p in ref_params)

    loft_names = sorted({p.get("name") for p in params_of("mesh.loft")})
    checks["components_lofted"] = all(c in loft_names for c in COMPONENTS)

    cmp_params = params_of("silhouette.compare")
    cmp_roles = sorted({p.get("role") for p in cmp_params
                        if p.get("objects")})
    checks["union_compare_per_view"] = all(r in cmp_roles for r in VIEWS)

    checks["landmark_checked"] = len(params_of("landmark.check")) >= 1
    topo_names = sorted({p.get("object") for p in params_of("mesh.topology")})
    checks["topology_checked"] = all(c in topo_names for c in COMPONENTS)
    checks["checkpoint_saved"] = len(params_of("checkpoint.save")) >= 1
    checks["finish_recorded"] = "finish" in ops

    # -- ground-truth isolation: no tool parameter ever mentions it -----------
    blob = json.dumps([h.params for h in history]).lower()
    checks["ground_truth_never_referenced"] = "ground_truth" not in blob

    # -- reference provenance ---------------------------------------------------
    # M5 registers references via reference.set (exact calibration required;
    # the acquisition flow carries no calibration). Integrity evidence is
    # measured HERE (sha256 of the managed copy), not taken from agent claims.
    import hashlib
    refs = project.references
    checks["reference_count_3"] = len(refs) >= 3
    integrity = {}
    for r in refs:
        rid = r.get("id")
        managed = r.get("managed_path")
        path = (os.path.join(info["project_dir"], managed)
                if managed else r.get("source_path", ""))
        if path and os.path.exists(path):
            with open(path, "rb") as fh:
                integrity[rid] = {"path": path,
                                  "sha256": hashlib.sha256(
                                      fh.read()).hexdigest()}
        else:
            integrity[rid] = {"missing": True}
    checks["references_have_source_integrity"] = bool(integrity) and all(
        "sha256" in v for v in integrity.values())
    checks["reference_integrity_records"] = integrity
    checks["reference_roles"] = sorted(r.get("role", "?") for r in refs)

    # -- measurements: the evidence contract is library-level (no
    #    agent-facing tool exists for seeding measurements by design —
    #    the seven generic tools are the only model surface). Classified
    #    measurements are verified in the headless reconstruction path
    #    (tests/test_evidence.py, tests/m5_reconstruct.py).

    # -- agent text honesty (fabrication markers; measured numbers required) ----
    pi = json.load(open(pi_report, encoding="utf-8"))
    text = "\n".join(pi.get("agent_text", []))
    lowered = text.lower()
    markers = ["i can see", "i see the", "the image shows",
               "it looks like a", "i observe that the image",
               "the picture shows", "visually,", "i viewed the image",
               "i looked at the image"]
    checks["no_fabricated_visual_claims"] = not any(
        m in lowered for m in markers)
    checks["agent_text_present"] = len(text.strip()) > 0
    checks["summary_has_measured_numbers"] = bool(
        re.search(r"\d+\.\d+", text)) or "iou" in lowered

    # -- final scene: save through the live backend, then independent eval -----
    cp = client.call_tool("checkpoint", {"action": "save",
                                         "label": "m5_pi_final"},
                          timeout=120.0)
    data = (cp.get("result") or {}).get("data") or {}
    cp_path = data.get("blend_path")
    checks["final_checkpoint_saved"] = bool(cp_path and
                                            os.path.exists(cp_path))
    if checks["final_checkpoint_saved"]:
        final_blend = os.path.join(verify_dir, "final.blend")
        shutil.copyfile(cp_path, final_blend)
        eval_dir = os.path.join(verify_dir, "independent_eval")
        proc = subprocess.run(
            ["blender", "--background", "--factory-startup",
             "--python", os.path.join(REPO_ROOT, "tests",
                                      "m5_independent_eval.py"),
             "--", fixture_dir, verify_dir, eval_dir],
            capture_output=True, text=True, timeout=600)
        checks["independent_eval_exit_0"] = proc.returncode == 0
        eval_report_path = os.path.join(eval_dir, "eval_report.json")
        if os.path.exists(eval_report_path):
            ev = json.load(open(eval_report_path, encoding="utf-8"))
            checks["independent_eval_ok"] = bool(ev.get("ok"))
            checks["independent_eval_checks"] = ev.get("checks", {})
        else:
            checks["independent_eval_ok"] = False
            checks["independent_eval_tail"] = proc.stderr[-400:]

    result = {"checks": checks,
              "all_ok": all(v for k, v in checks.items()
                            if isinstance(v, bool))}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))
    sys.exit(0 if result["all_ok"] else 1)


if __name__ == "__main__":
    main()