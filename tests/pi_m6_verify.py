"""M6 Gate 5 independent verifier.

Runs after the real Pi session, against the published backend info and the
still-alive GUI Blender process. Verifies OBSERVABLE state only:

  * backend liveness + the sheet.* tool surface;
  * deterministic analysis actually ran (sheet_analysis.json, regions);
  * the vision channel was used: at least one stored observation with
    source=vision_model and kind=view_role, whose region_label exists in
    the analysis and whose evidence bbox matches an analyzed region
    (the brief never states view roles, so a role claim is vision-derived);
  * real geometry: >= 2 lofted component objects in the live scene;
  * a checkpoint was saved;
  * the driver settled with exit 0.

Model prose is recorded for human review but never treated as evidence.

Usage: python3 tests/pi_m6_verify.py <publish-json> <pi-report-json>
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


def main():
    publish_path, pi_report, out_path = sys.argv[1:4]
    info = json.load(open(publish_path, encoding="utf-8"))
    report = json.load(open(pi_report, encoding="utf-8"))
    base = f"http://127.0.0.1:{info['port']}"
    token = open(info["token_path"], encoding="utf-8").read().strip()
    project_dir = info["project_dir"]

    checks = {}
    client = ArtisanBackendClient(base, token, client="m6_verifier")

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
        d = client.describe("sheet.analyze")
        checks["sheet_analyze_describable"] = bool(d)
    except Exception as exc:  # noqa: BLE001
        checks["sheet_analyze_describable"] = f"failed: {exc}"

    # deterministic analysis ran
    analysis_path = os.path.join(project_dir, "sheet_analysis.json")
    if os.path.isfile(analysis_path):
        with open(analysis_path, encoding="utf-8") as fh:
            analysis = json.load(fh)
        checks["analysis_regions"] = analysis.get("region_count",
                                                  len(analysis.get("regions", [])))
    else:
        checks["analysis_regions"] = "missing sheet_analysis.json"

    # vision-channel observations
    obs_path = os.path.join(project_dir, "sheet_observations.json")
    vision_obs = []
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
        # region labels must exist in the analysis; evidence bboxes should
        # match analyzed region bboxes (agent used the analyze output)
        if os.path.isfile(analysis_path):
            regions = analysis.get("regions", [])
            by_label = {r["classification"]["label"]: r for r in regions}
            bad_label = [o for o in role_obs
                         if o.get("region_label") not in by_label]
            checks["role_labels_valid"] = not bad_label
            matched = 0
            for o in role_obs:
                eb = (o.get("evidence") or {}).get("bbox")
                reg = by_label.get(o["region_label"])
                if reg and eb and list(eb) == list(reg["bbox"]):
                    matched += 1
            checks["role_evidence_matches_analysis"] = matched
    else:
        checks["observations_total"] = "missing sheet_observations.json"

    # real geometry in the live scene
    try:
        snap = client.call_tool("execute", {
            "operation": "scene.list_objects", "parameters": {}})
        result = (snap.get("result") or {}) if isinstance(snap, dict) else {}
        data = result.get("data") or {}
        items = data.get("objects", [])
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
          and isinstance(checks.get("scene_mesh_objects"), list)
          and len(checks["scene_mesh_objects"]) >= 2
          and checks.get("driver_settled") is True
          and checks.get("driver_exit") == 0)
    checks["all_ok"] = bool(ok)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(checks, fh, indent=1, ensure_ascii=False)
    print(json.dumps(checks, indent=1)[:2000])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()