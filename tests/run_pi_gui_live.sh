#!/usr/bin/env bash
# M4.3 Gate 2: real Pi CLI + real Artisan extension + the user's configured
# local model driving the Artisan backend inside a REAL interactive Blender
# GUI process (isolated user config, disposable project — never the user's
# Blender session).
#
# The Pi driver (tests/pi_gui_driver.py) runs the real Pi CLI in RPC mode
# with the real extension and answers the extension's ctx.ui.confirm dialogs
# over the RPC extension-UI sub-protocol: the first checkpoint restore is
# APPROVED, the second is DECLINED (explicit-rejection check). Decisions are
# recorded and independently verifiable from the backend's durable records.
# Model prose is never evidence: observable scene/transaction/reference state
# is verified afterwards against the still-alive GUI process.
#
# Usage: ./tests/run_pi_gui_live.sh [report-json] [timeout-seconds]
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPORT="${1:-/tmp/artisan_pi_gui_report.json}"
TIMEOUT="${2:-420}"
PUBLISH="/tmp/artisan_pi_gui_backend_$$.json"
HOST_LOG="$(mktemp /tmp/artisan_pi_gui_host.XXXXXX)"
PROJECT_DIR="$(mktemp -d /tmp/artisan_pi_gui_project.XXXXXX)"
REF_FIXTURE="/tmp/artisan_pi_gui_ref_$$.png"
FIXTURE_PORT=8793
EXPECTED="/tmp/artisan_pi_gui_expected_$$.json"

cleanup() {
  [ -n "${HOST_PID:-}" ] && kill "$HOST_PID" 2>/dev/null || true
  wait "${HOST_PID:-0}" 2>/dev/null || true
  [ -n "${FIXTURE_PID:-}" ] && kill "$FIXTURE_PID" 2>/dev/null || true
}
trap cleanup EXIT

cat >"$EXPECTED" <<'JSON'
{"required_history_ops": ["mesh.primitive_add", "mesh.transform_region",
                          "checkpoint.save", "checkpoint.restore",
                          "finish"]}
JSON

echo "== reference fixture (16x16 PNG, pure stdlib) =="
python3 - "$REF_FIXTURE" <<'PY'
import struct, sys, zlib
w = h = 16
raw = b"".join(b"\x00" + bytes([40, 120, 200, 255] * w) for _ in range(h))
def chunk(tag, data):
    c = tag + data
    return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))
png = (b"\x89PNG\r\n\x1a\n"
       + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(raw))
       + chunk(b"IEND", b""))
open(sys.argv[1], "wb").write(png)
PY

echo "== loopback fixture server (URL acquisition) =="
python3 - "$REF_FIXTURE" "$FIXTURE_PORT" <<'PY' &
import http.server, sys
path, port = sys.argv[1], int(sys.argv[2])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        with open(path, "rb") as fh: body = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
PY
FIXTURE_PID=$!
sleep 1

echo "== starting REAL interactive Blender GUI host =="
ARTISAN_REPO_ROOT="$REPO_ROOT" ARTISAN_PI_GUI_PUBLISH="$PUBLISH" \
ARTISAN_PI_GUI_PROJECT_DIR="$PROJECT_DIR" ARTISAN_ACQUIRE_ALLOW_PRIVATE=1 \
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
TOKEN_PATH=$(python3 -c "import json;print(json.load(open('$PUBLISH'))['token_path'])")
echo "GUI backend ready on port $PORT (project: $PROJECT_DIR)"

echo "== running real Pi (RPC mode) with the Artisan extension =="
DRIVER_REPORT="/tmp/artisan_pi_gui_driver_$$.json"
ARTISAN_PI_GUI_REF="$REF_FIXTURE" ARTISAN_PI_GUI_FIXTURE_PORT="$FIXTURE_PORT" \
python3 "$REPO_ROOT/tests/pi_gui_driver.py" "$PUBLISH" "$DRIVER_REPORT" \
  "$TIMEOUT"
DRIVER_EXIT=$?
echo "driver exit=$DRIVER_EXIT"

echo "== verifying observable backend state (GUI still alive) =="
VERIFY_OUT="/tmp/artisan_pi_gui_verify_$$.json"
ARTISAN_REPO_ROOT="$REPO_ROOT" python3 "$REPO_ROOT/tests/pi_gui_verify.py" \
  "$PUBLISH" "$DRIVER_REPORT" "$EXPECTED" "$VERIFY_OUT"
VERIFY_EXIT=$?

python3 - "$REPORT" "$PUBLISH" "$DRIVER_REPORT" "$VERIFY_OUT" \
  "$DRIVER_EXIT" "$VERIFY_EXIT" "$PROJECT_DIR" "$HOST_LOG" <<'PY'
import json, sys
(report, publish, driver_report, verify_out,
 driver_exit, verify_exit, project_dir, host_log) = sys.argv[1:9]
def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {"error": f"unreadable: {p}"}
driver = load(driver_report)
report_data = {
    "driver_exit": int(driver_exit),
    "verify_exit": int(verify_exit),
    "publish": load(publish),
    "driver": driver,
    "verification": load(verify_out),
    "project_dir": project_dir,
    "host_log_tail": open(host_log, encoding="utf-8").read()[-1200:],
}
json.dump(report_data, open(report, "w"), indent=1)
v = report_data["verification"]
checks = v.get("checks", {}) if isinstance(v, dict) else {}
ui = driver.get("ui_decisions", []) if isinstance(driver, dict) else []
print(json.dumps({
    "driver_exit": report_data["driver_exit"],
    "verify_exit": report_data["verify_exit"],
    "gui_alive": checks.get("gui_process_alive"),
    "protocol": checks.get("protocol_negotiated"),
    "seven_tools": checks.get("seven_tools"),
    "restore_verified": checks.get("restore_transaction_verified"),
    "references": checks.get("reference_count"),
    "roles": checks.get("reference_roles"),
    "hashes": checks.get("references_have_hashes"),
    "no_fabrication": checks.get("no_fabricated_visual_claims"),
    "ui_decisions": [d.get("decision") for d in ui],
}, indent=1))
ok = (report_data["driver_exit"] == 0 and report_data["verify_exit"] == 0
      and v.get("all_ok")
      and any(d.get("decision") == "approve" for d in ui)
      and any(d.get("decision") == "reject" for d in ui))
print("PI-GUI LIVE RUN", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
PY
RUN_EXIT=$?

cleanup
trap - EXIT
exit "$RUN_EXIT"