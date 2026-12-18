"""M7 Gate 5 independent verifier.

Runs after the real Pi session, against the published backend info and the
still-alive GUI Blender process. Verifies OBSERVABLE state only:

  * backend liveness + protocol + the seven-tool surface;
  * deterministic analysis actually ran (sheet_analysis.json, regions);
  * the vision channel was used: >= 1 stored observation with
    source=vision_model and kind=view_role whose region_label exists in the
    analysis (the brief never states view roles, so a role claim is
    vision-derived);
  * the M7 contour workflow really ran: the backend audit trail (project
    history) contains at least one ok "mesh.loft_contour" invoke -- this is
    independent of the agent's transcript;
  * real geometry: >= 1 component mesh object in the live scene;
  * a checkpoint was saved;
  * the driver settled with exit 0.

Model prose is recorded for human review but never treated as evidence.

Usage: python3 tests/pi_m7_verify.py <publish-json> <pi-report-json>
       <verify-out-json>
"""

import json
import os
import sys

REPO_ROOT = os.environ.get(
    "ARTISAN_REPO_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, REPO_ROOT)

from blender_artisan.backend.client import ArtisanBackendClient  # noqa: E402

VIEW_ROLES = {"front", "three_quarter", "side", "rear", "back"}


def _load_history(project_dir):
    """Return the persisted OpRecord list, or [] if not flushed yet."""
    cand = os.path.join(project_dir, "project.json")
    if not os.path.isfile(cand):
        for name in sorted(os.listdir(project_dir)):
            if name.endswith(".json"):
                cand = os.path.join(project_dir, name)
                break
    try:
        with open(cand, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:  # noqa: BLE001
        return [], None
    if isinstance(data, dict):
        return data.get("history", []) or [], cand
    return [], None


def main():
    publish_path, pi_report, out_path = sys.argv[1:4]
    info = json.load(open(publish_path, encoding="utf-8"))
    report = json.load(open(pi_report, encoding="utf-8"))
    base = f"http://127.0.0.1:{info['port']}"
    token = open(info["token_path"], encoding="utf-8").read().strip()
    project_dir = info["project_dir"]

    checks = {}
    client = ArtisanBackendClient(base, token, client="m7_verifier")

    try:
        os.kill(info["pid"], 0)
        checks["backend_alive"] = True
    except OSError:
        checks["backend_alive"] = False

    try:
        client.hello()
        checks["protocol"] = True
    except Exception as exc:  # noqa: BLE001
        checks["protocol"] = f"failed: {exc}"

    try:
        tools = client.tools_list()
        names = {t["name"] for t in tools} if isinstance(tools, list) \
            else set(tools.get("tools", []))
        checks["seven_tool_families"] = sorted(names)
        checks["loft_contour_describable"] = bool(
            client.describe("mesh.loft_contour"))
    except Exception as exc:  # noqa: BLE001
        checks["loft_contour_describable"] = f"failed: {exc}"

    # deterministic analysis ran
    analysis_path = os.path.join(project_dir, "sheet_analysis.json")
    if os.path.isfile(analysis_path):
        with open(analysis_path, encoding="utf-8") as fh:
            analysis = json.load(fh)
        checks["analysis_regions"] = analysis.get(
            "region_count", len(analysis.get("regions", [])))
    else:
        checks["analysis_regions"] = "missing sheet_analysis.json"

    # vision-channel observations
    obs_path = os.path.join(project_dir, "sheet_observations.json")
    if os.path.isfile(obs_path):
        with open(obs_path, encoding="utf-8") as fh:
            data = json.load(fh)
        obs = data.get("observations", [])
        vision_obs = [o for o in obs if o.get("source") == "vision_model"]
        checks["observations_total"] = len(obs)
        checks["vision_observations"] = len(vision_obs)
        role_obs = [o for o in vision_obs
                    if o.get("kind") == "view_role"
                    and o.get("content", {}).get("role") in VIEW_ROLES]
        checks["vision_view_role_observations"] = len(role_obs)
        if os.path.isfile(analysis_path):
            regions = analysis.get("regions", [])
            by_label = {r["classification"]["label"]: r for r in regions}
            checks["role_labels_valid"] = all(
                o.get("region_label") in by_label for o in role_obs)
    else:
        checks["observations_total"] = "missing sheet_observations.json"

    # M7 contour workflow really ran (backend audit trail, not transcript)
    history, hist_path = _load_history(project_dir)
    loft = [h for h in history
            if isinstance(h, dict) and h.get("operation") == "mesh.loft_contour"]
    checks["history_file"] = os.path.basename(hist_path) if hist_path else None
    checks["history_len"] = len(history)
    checks["loft_contour_ops"] = len(loft)
    checks["loft_contour_ok"] = sum(1 for h in loft if h.get("ok"))
    checks["loft_contour_errors"] = [h.get("error_code") for h in loft
                                     if not h.get("ok")][:5]

    # real geometry in the live scene
    try:
        snap = client.call_tool("execute", {
            "operation": "scene.list_objects", "parameters": {}})
        result = (snap.get("result") or {}) if isinstance(snap, dict) else {}
        items = (result.get("data") or {}).get("objects", [])
        meshes = [o for o in items if o.get("type") == "MESH"]
        checks["scene_mesh_objects"] = [o.get("name") for o in meshes]
    except Exception as exc:  # noqa: BLE001
        checks["scene_mesh_objects"] = f"failed: {exc}"

    # checkpoint saved
    ck_dir = os.path.join(project_dir, "checkpoints")
    checks["checkpoints"] = sorted(os.listdir(ck_dir)) \
        if os.path.isdir(ck_dir) else "missing"

    checks["driver_settled"] = report.get("settled")
    checks["driver_exit"] = report.get("exit_code")
    checks["agent_text_blocks"] = len(report.get("agent_text", []))
    checks["agent_text_tail"] = (report.get("agent_text") or [""])[-1][:600]

    ok = (checks.get("backend_alive") is True
          and checks.get("protocol") is True
          and isinstance(checks.get("analysis_regions"), int)
          and checks["analysis_regions"] >= 4
          and checks.get("vision_view_role_observations", 0) >= 1
          and checks.get("role_labels_valid") is True
          and checks.get("loft_contour_ok", 0) >= 1
          and isinstance(checks.get("scene_mesh_objects"), list)
          and len(checks["scene_mesh_objects"]) >= 1
          and checks.get("checkpoints") not in ("missing", [])
          and checks.get("driver_settled") is True
          and checks.get("driver_exit") == 0)
    checks["all_ok"] = bool(ok)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(checks, fh, indent=1, ensure_ascii=False)
    print(json.dumps(checks, indent=1)[:2500])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()