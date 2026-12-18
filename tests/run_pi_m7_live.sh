#!/usr/bin/env bash
# M7 Gate 5: real Pi CLI + real Artisan extension + the user's configured
# VLM, with the character sheet ATTACHED as a real image, inside a REAL
# interactive Blender GUI (isolated project — never the user's Blender
# session). Exercises the M7 contour workflow (mesh.loft_contour). The brief
# states the workflow and the scale assumption; it does NOT state view
# roles, so any role claim is vision-derived and verified against stored
# observations. No scripted replay: the backend audit trail independently
# records which operations ran.
#
# Time budget note (AGENTS.md §3): the driver timeout is an explicitly
# identified inference workload (real local VLM generation across many tool
# rounds with a large image attached), not a GUI placement test; GUI liveness
# is proven by the host heartbeat and responsive status calls.
#
# Usage: ./tests/run_pi_m7_live.sh [report-json] [timeout-seconds]
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHEET="${ARTISAN_M7_SHEET:?set ARTISAN_M7_SHEET to the benchmark sheet PNG}"
REPORT="${1:-/tmp/artisan_m7_pi_report.json}"
TIMEOUT="${2:-900}"
BASE="$(mktemp -d /tmp/artisan_m7_pi.XXXXXX)"
PUBLISH="$BASE/backend.json"
HOST_LOG="$BASE/gui.log"
PROJECT_DIR="$BASE/project"
mkdir -p "$PROJECT_DIR"

cleanup() {
  [ -n "${HOST_PID:-}" ] && kill "$HOST_PID" 2>/dev/null || true
  wait "${HOST_PID:-0}" 2>/dev/null || true
}
trap cleanup EXIT

echo "== starting REAL interactive Blender GUI host =="
ARTISAN_REPO_ROOT="$REPO_ROOT" ARTISAN_PI_GUI_PUBLISH="$PUBLISH" \
ARTISAN_PI_GUI_PROJECT_DIR="$PROJECT_DIR" \
blender --factory-startup \
  --python "$REPO_ROOT/tests/pi_gui_host.py" >"$HOST_LOG" 2>&1 &
HOST_PID=$!

for i in $(seq 1 40); do
  [ -f "$PUBLISH" ] && break
  sleep 1
done
if [ ! -f "$PUBLISH" ]; then
  echo "GUI backend host did not come up; log:" >&2
  tail -25 "$HOST_LOG" >&2
  exit 1
fi
PORT=$(python3 -c "import json;print(json.load(open('$PUBLISH'))['port'])")
echo "GUI backend ready on port $PORT (project: $PROJECT_DIR)"

echo "== running real Pi (RPC mode) with the attached sheet =="
DRIVER_REPORT="$BASE/pi_report.json"
ARTISAN_M7_SHEET="$SHEET" \
python3 "$REPO_ROOT/tests/pi_m7_driver.py" "$PUBLISH" "$DRIVER_REPORT" \
  "$TIMEOUT"
DRIVER_EXIT=$?
echo "driver exit=$DRIVER_EXIT"

echo "== verifying observable state =="
VERIFY_OUT="$BASE/verify.json"
ARTISAN_REPO_ROOT="$REPO_ROOT" python3 "$REPO_ROOT/tests/pi_m7_verify.py" \
  "$PUBLISH" "$DRIVER_REPORT" "$VERIFY_OUT"
VERIFY_EXIT=$?

python3 - "$REPORT" "$PUBLISH" "$DRIVER_REPORT" "$VERIFY_OUT" \
  "$DRIVER_EXIT" "$VERIFY_EXIT" "$PROJECT_DIR" "$HOST_LOG" "$SHEET" <<'PY'
import json, sys
(report, publish, driver_report, verify_out,
 driver_exit, verify_exit, project_dir, host_log, sheet) = sys.argv[1:10]
def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {}
drv = load(driver_report)
ver = load(verify_out)
summary = {
    "sheet": sheet,
    "driver_settled": drv.get("settled"),
    "driver_exit": drv.get("exit_code"),
    "event_count": drv.get("event_count"),
    "verify_exit": verify_exit,
    "verify_all_ok": ver.get("all_ok"),
    "analysis_regions": ver.get("analysis_regions"),
    "vision_observations": ver.get("vision_observations"),
    "vision_view_role_observations":
        ver.get("vision_view_role_observations"),
    "role_labels_valid": ver.get("role_labels_valid"),
    "loft_contour_ops": ver.get("loft_contour_ops"),
    "loft_contour_ok": ver.get("loft_contour_ok"),
    "loft_contour_errors": ver.get("loft_contour_errors"),
    "scene_mesh_objects": ver.get("scene_mesh_objects"),
    "checkpoints": ver.get("checkpoints"),
    "agent_text_tail": ver.get("agent_text_tail"),
    "project_dir": project_dir,
}
with open(report, "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1))
ok = (drv.get("settled") and drv.get("exit_code") == 0
      and int(verify_exit) == 0 and ver.get("all_ok"))
print("M7_LIVE_GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY