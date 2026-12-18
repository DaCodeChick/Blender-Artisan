#!/usr/bin/env bash
# M5 Stage E / Gate 3: real Pi CLI + real Artisan extension + the user's
# configured local model performing a MEASUREMENT-DRIVEN reconstruction of
# the M5 benchmark assembly inside a REAL interactive Blender GUI (isolated
# project — never the user's Blender session). The task brief states the
# workflow requirements and embeds the fixture; the model plans and
# executes (a scripted replay does not satisfy this gate). The ground truth
# stays hidden; the final scene is judged by the independent evaluator.
#
# Time budget note (AGENTS.md §3): the driver timeout below is an explicitly
# identified inference workload (real local-model generation across many
# tool rounds), not a GUI placement test; GUI liveness is proven by the
# host heartbeat and responsive status calls throughout.
#
# Usage: ./tests/run_pi_m5_live.sh [report-json] [timeout-seconds]
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPORT="${1:-/tmp/artisan_m5_pi_report.json}"
TIMEOUT="${2:-600}"
BASE="$(mktemp -d /tmp/artisan_m5_pi.XXXXXX)"
PUBLISH="$BASE/backend.json"
HOST_LOG="$BASE/gui.log"
PROJECT_DIR="$BASE/project"
mkdir -p "$PROJECT_DIR"

cleanup() {
  [ -n "${HOST_PID:-}" ] && kill "$HOST_PID" 2>/dev/null || true
  wait "${HOST_PID:-0}" 2>/dev/null || true
}
trap cleanup EXIT

echo "== M5 benchmark fixture (ground truth hidden from the agent) =="
FIXTURE_LINE=$("$REPO_ROOT/tests/run_m5_fixture.sh" "$BASE/fixture" 2>&1 \
  | grep "M5_FIXTURE_READY" | tail -1)
FIXTURE=$(echo "$FIXTURE_LINE" | sed -E 's/.*dir=([^ ]*).*/\1/')
if [ -z "$FIXTURE" ] || [ ! -f "$FIXTURE/fixture.json" ]; then
  echo "fixture generation failed: $FIXTURE_LINE" >&2
  exit 1
fi
echo "fixture: $FIXTURE"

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

echo "== running real Pi (RPC mode) with the Artisan extension =="
DRIVER_REPORT="$BASE/pi_report.json"
ARTISAN_M5_FIXTURE="$FIXTURE" \
python3 "$REPO_ROOT/tests/pi_m5_driver.py" "$PUBLISH" "$DRIVER_REPORT" \
  "$TIMEOUT"
DRIVER_EXIT=$?
echo "driver exit=$DRIVER_EXIT"

echo "== verifying observable state + independent evaluation =="
VERIFY_OUT="$BASE/verify.json"
ARTISAN_REPO_ROOT="$REPO_ROOT" python3 "$REPO_ROOT/tests/pi_m5_verify.py" \
  "$PUBLISH" "$DRIVER_REPORT" "$FIXTURE" "$VERIFY_OUT"
VERIFY_EXIT=$?

python3 - "$REPORT" "$PUBLISH" "$DRIVER_REPORT" "$VERIFY_OUT" \
  "$DRIVER_EXIT" "$VERIFY_EXIT" "$PROJECT_DIR" "$HOST_LOG" "$FIXTURE" <<'PY'
import json, sys
(report, publish, driver_report, verify_out,
 driver_exit, verify_exit, project_dir, host_log, fixture) = sys.argv[1:10]
def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {"error": f"unreadable: {p}"}
driver = load(driver_report)
verification = load(verify_out)
report_data = {
    "driver_exit": int(driver_exit),
    "verify_exit": int(verify_exit),
    "publish": load(publish),
    "driver": {k: v for k, v in driver.items() if k != "agent_text"}
    if isinstance(driver, dict) else driver,
    "agent_text_chars": sum(len(t) for t in
                            driver.get("agent_text", []))
    if isinstance(driver, dict) else 0,
    "verification": verification,
    "project_dir": project_dir,
    "fixture_dir": fixture,
    "host_log_tail": open(host_log, encoding="utf-8").read()[-1200:],
}
json.dump(report_data, open(report, "w"), indent=1)
checks = verification.get("checks", {}) if isinstance(
    verification, dict) else {}
print(json.dumps({
    "driver_exit": report_data["driver_exit"],
    "verify_exit": report_data["verify_exit"],
    "gui_alive": checks.get("gui_process_alive"),
    "protocol": checks.get("protocol_negotiated"),
    "seven_tools": checks.get("seven_tools"),
    "references_registered": checks.get("references_registered"),
    "components_lofted": checks.get("components_lofted"),
    "union_compare_per_view": checks.get("union_compare_per_view"),
    "landmark_checked": checks.get("landmark_checked"),
    "topology_checked": checks.get("topology_checked"),
    "finish_recorded": checks.get("finish_recorded"),
    "ground_truth_isolated":
        checks.get("ground_truth_never_referenced"),
    "no_fabricated_visual_claims":
        checks.get("no_fabricated_visual_claims"),
    "independent_eval_ok": checks.get("independent_eval_ok"),
    "independent_eval_checks": checks.get("independent_eval_checks"),
}, indent=1))
ok = (report_data["driver_exit"] == 0 and report_data["verify_exit"] == 0
      and verification.get("all_ok"))
print("PI-M5 LIVE RUN", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
PY
RUN_EXIT=$?

cleanup
trap - EXIT
exit "$RUN_EXIT"