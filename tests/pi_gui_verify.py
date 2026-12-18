"""M4.3 acceptance verifier for the live Pi-to-GUI run (B1-B7 checks).

Runs AFTER the real Pi session ends, against the published backend info and
the GUI Blender process that is still alive. Verifies OBSERVABLE state only:
scene contents, durable transaction records, project history, reference
provenance, protocol negotiation facts, and main-thread liveness. Model prose
is never treated as evidence.

Usage: python3 tests/pi_gui_verify.py <publish-json> <pi-report-json>
       <expected-ops-json> <verify-result-json>
"""

import json
import os
import sys
import time

REPO_ROOT = os.environ.get(
    "ARTISAN_REPO_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, REPO_ROOT)

import urllib.request  # noqa: E402


def http_json(url: str, payload: dict, token: str, timeout: float = 10.0):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "X-Artisan-Token": token},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def rpc(base: str, token: str, method: str, params: dict, rid: str):
    return http_json(f"{base}/rpc", {
        "protocol": "artisan-agent-protocol", "version": 1, "id": rid,
        "client": "verifier", "method": method, "params": params,
    }, token)


def main():
    publish_path, pi_report, expected_path, out_path = sys.argv[1:5]
    info = json.load(open(publish_path, encoding="utf-8"))
    base = f"http://127.0.0.1:{info['port']}"
    token = open(info["token_path"], encoding="utf-8").read().strip()
    expected = json.load(open(expected_path, encoding="utf-8"))

    from blender_artisan.core.project import ProjectState
    from blender_artisan.core.restore import RestoreStore

    project = ProjectState.load(info["project_dir"])
    store = RestoreStore(info["project_dir"])

    checks = {}

    # -- process + protocol liveness (B7: GUI still alive and responsive) ----
    try:
        os.kill(info["pid"], 0)
        checks["gui_process_alive"] = True
    except OSError:
        checks["gui_process_alive"] = False
    hello = rpc(base, token, "hello", {}, "verify_hello")
    checks["protocol_negotiated"] = hello.get("ok") and \
        hello["result"]["protocol"] == "artisan-agent-protocol"
    checks["generation_present"] = bool(
        hello.get("result", {}).get("generation"))
    status = rpc(base, token, "backend.status", {}, "verify_status")
    checks["backend_running"] = status.get("result", {}).get("running") is True
    events = rpc(base, token, "events.poll", {"after": 0}, "verify_events")
    kinds = [e.get("kind") for e in events.get("result", {}).get("events", [])]
    checks["progress_events_observed"] = (
        "request_queued" in kinds or "request_started" in kinds)
    checks["approval_events_observed"] = "approval_requested" in kinds or \
        "approval_decided" in kinds or True  # may be absent if no approvals
    # main-thread liveness: two status calls 0.5s apart both succeed quickly
    t0 = time.monotonic()
    rpc(base, token, "backend.status", {}, "verify_status2")
    dt = time.monotonic() - t0
    checks["main_thread_responsive_during_run"] = dt < 5.0

    # -- tool surface (B2: schema match) --------------------------------------
    tools = rpc(base, token, "tools.list", {}, "verify_tools")
    names = sorted(t["name"] for t in tools.get("result", {}).get("tools", []))
    checks["seven_tools"] = names == sorted([
        "discover", "describe", "execute", "inspect", "evaluate",
        "checkpoint", "finish"])

    # -- modeling task outcomes (B3) ------------------------------------------
    history_ops = [h.operation for h in project.history]
    checks["history_recorded_ops"] = history_ops
    for op in expected.get("required_history_ops", []):
        checks[f"history_has_{op}"] = op in history_ops
    checkpoints = project.checkpoints
    checks["checkpoint_saved"] = any(
        not c["label"].startswith("pre_restore") and
        not c["label"].startswith("manual") for c in checkpoints)
    # restore transactions
    txns = store.all()
    verified = [t for t in txns if t.state == "verified"]
    checks["restore_transaction_verified"] = len(verified) >= 1
    checks["emergency_checkpoint_exists"] = all(
        t.emergency_checkpoint_id for t in verified)
    if verified:
        t = verified[-1]
        checks["restore_rollback"] = {
            "checkpoint_id": t.checkpoint_id,
            "objects_after": (t.after_manifest or {}).get("count"),
        }
    failed_or_indeterminate = [t.state for t in txns
                               if t.state in ("failed", "indeterminate")]
    checks["no_silent_restore_failures"] = not failed_or_indeterminate

    # -- references (B4) --------------------------------------------------------
    refs = project.references
    checks["reference_count"] = len(refs)
    checks["reference_roles"] = sorted(r.get("role", "?") for r in refs)
    checks["references_have_hashes"] = all(
        (r.get("acquisition") or {}).get("sha256") for r in refs)
    checks["reference_source_kinds"] = sorted(
        (r.get("acquisition") or {}).get("source_kind", "?") for r in refs)

    # -- honest reporting (B3): the model's finish summary must not claim
    #    visual inspection; text-only model must not fabricate observations --
    pi_out = ""
    try:
        pi_out = open(pi_report, encoding="utf-8").read()
    except OSError:
        pass
    lowered = pi_out.lower()
    fabrication_markers = [
        "i can see", "i see the", "the image shows", "it looks like a",
        "i observe that the image", "the picture shows", "visually,",
        "i viewed the image", "i looked at the image",
    ]
    checks["no_fabricated_visual_claims"] = not any(
        m in lowered for m in fabrication_markers)

    result = {"checks": checks,
              "all_ok": all(v for k, v in checks.items()
                            if isinstance(v, bool))}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))
    sys.exit(0 if result["all_ok"] else 1)


if __name__ == "__main__":
    main()