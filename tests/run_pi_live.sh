#!/usr/bin/env bash
# Live external-agent verification (M4 §17): a real headless Blender hosts the
# Artisan backend on loopback; the REAL Pi CLI with the Artisan extension
# drives it with the user's configured model. Explicitly invoked, never part
# of normal suites. Requires: pi on PATH, a reachable Blender, and the user's
# Pi provider configured. Reports observable backend outcomes, not model prose.
#
# Usage: ./tests/run_pi_live.sh [report-json] [timeout-seconds]
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPORT="${1:-/tmp/artisan_pi_live_report.json}"
TIMEOUT="${2:-300}"
PUBLISH="/tmp/artisan_live_backend_$(date +%s).json"
HOST_LOG="$(mktemp /tmp/artisan_live_host.XXXXXX)"

cleanup() {
  [ -n "${HOST_PID:-}" ] && kill "$HOST_PID" 2>/dev/null || true
  wait "$HOST_PID" 2>/dev/null || true
  [ -n "${FIXTURE_PID:-}" ] && kill "$FIXTURE_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "== starting headless backend host =="
ARTISAN_BACKEND_PUBLISH="$PUBLISH" ARTISAN_REPO_ROOT="$REPO_ROOT" \
  ARTISAN_ACQUIRE_ALLOW_PRIVATE=1 \
  blender --background --factory-startup \
  --python "$REPO_ROOT/tests/live_backend_host.py" >"$HOST_LOG" 2>&1 &
HOST_PID=$!

for i in $(seq 1 30); do
  [ -f "$PUBLISH" ] && break
  sleep 1
done
if [ ! -f "$PUBLISH" ]; then
  echo "backend host did not come up; log:" >&2
  tail -20 "$HOST_LOG" >&2
  exit 1
fi
PORT=$(python3 -c "import json;print(json.load(open('$PUBLISH'))['port'])")
TOKEN_PATH=$(python3 -c "import json;print(json.load(open('$PUBLISH'))['token_path'])")
echo "backend ready on port $PORT"

REF_FIXTURE="/tmp/artisan_pi_ref_$(date +%s).png"
python3 - "$REF_FIXTURE" <<'PY'
import struct, sys, zlib
# minimal valid 16x16 RGBA PNG fixture (pure stdlib)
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
echo "reference fixture: $REF_FIXTURE"

# loopback fixture server so the live run also exercises URL acquisition
# (private destinations are allowed ONLY via explicit configuration here)
FIXTURE_PORT=8791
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

echo "== running Pi with the Artisan extension =="
ARTISAN_BACKEND_URL="http://127.0.0.1:$PORT" ARTISAN_TOKEN_PATH="$TOKEN_PATH" \
timeout "$TIMEOUT" pi -p \
  --no-extensions --no-mcp --no-skills --no-prompt-templates --no-context-files \
  --no-builtin-tools -t 'artisan_*' \
  -e "$REPO_ROOT/integrations/pi/artisan/index.ts" \
  --mode json \
  "You are driving a Blender modeling backend through the artisan_* tools.
1. Call artisan_discover with query 'mesh' to see available operations.
2. Call artisan_execute to create a cube named PiLiveProbe (operation
   mesh.primitive_add, parameters {\"type\": \"cube\", \"name\": \"PiLiveProbe\"}).
3. Call artisan_inspect with target PiLiveProbe.
4. Register a local reference image for a modeling target:
   artisan_execute operation reference.acquire_local with parameters
   {"path": "$REF_FIXTURE", "target_name": "PiBust", "role": "front"}.
5. Call artisan_execute operation reference.get with parameters
   {"target_name": "PiBust"} to find the reference id, then call
   reference.crop on it: crop the left half (x=0, y=0, width=8, height=16)
   with target_name "PiBust" and role "left" — one target, two explicit views.
6. Acquire a remote reference over HTTP from the local fixture server:
   artisan_execute operation reference.acquire_url with parameters
   {"url": "http://127.0.0.1:8791/ref.png", "target_name": "PiBust",
   "role": "back"}. Poll reference.acquire_status with the returned
   acquire_id until status is done, then confirm with reference.get.
7. Call artisan_finish with success=true and an honest summary.
IMPORTANT: you have NO vision capability. In your finish summary, describe
only what the tool responses returned (paths, ids, dimensions, hashes). Never
describe what any image looks like, and never claim you viewed anything.
Use only artisan_* tools. Do not fabricate results." \
  >"$REPORT.pi.json" 2>"$REPORT.pi.err"
PI_EXIT=$?
echo "pi exit=$PI_EXIT"

echo "== verifying observable backend state =="
python3 - "$PUBLISH" "$REPORT" "$PI_EXIT" "$REPORT.pi.json" <<'PY'
import json, os, sys, time
publish, report_path, pi_exit, pi_json = sys.argv[1:5]
info = json.load(open(publish))
sys.path.insert(0, os.environ.get("ARTISAN_REPO_ROOT", "."))
from blender_artisan.backend.client import ArtisanBackendClient
token = open(info["token_path"], encoding="utf-8").read().strip()
c = ArtisanBackendClient(f"http://127.0.0.1:{info['port']}", token)
hello = c.hello()
tools = c.tools_list()
events = c.events(0)
finished = [e for e in events
            if e.get("kind") == "request_finished"]
invoke_events = [{"request_id": (e.get("data") or {}).get("request_id"),
                  "state": (e.get("data") or {}).get("state")}
                 for e in finished]
pi_out = ""
try:
    pi_out = open(pi_json, encoding="utf-8").read()
except OSError:
    pass
# observable project state after the external-agent run
project_checks = {}
try:
    from blender_artisan.core.project import ProjectState
    proj = ProjectState.load(info["project_dir"])
    ops = [(h.operation, h.ok) for h in proj.history]
    project_checks = {
        "history_operations": ops,
        "primitive_add_succeeded": any(op == "mesh.primitive_add" and ok
                                       for op, ok in ops),
        "finish_recorded": any(op == "finish" for op, _ in ops),
    }
    try:
        refs = [d for d in proj.references if d.get("target_name") == "PiBust"]
        roles = sorted(r.get("role") for r in refs)
        project_checks["pi_bust_references"] = {
            "count": len(refs),
            "roles": roles,
            "three_views": roles == ["back", "front", "left"],
            "acquired": all(r.get("acquisition", {}).get("source_kind")
                            in ("local_file", "crop", "url", "url_pending", "artifact_transfer")
                            for r in refs),
            "hashes_present": all(r.get("acquisition", {}).get("sha256")
                                  for r in refs),
        }
    except Exception as exc:  # noqa: BLE001
        project_checks["pi_bust_references"] = {"error": str(exc)}
except Exception as exc:  # noqa: BLE001
    project_checks = {"error": str(exc)}

report = {
    "pi_exit": int(pi_exit),
    "project_checks": project_checks,
    "protocol": hello.get("protocol"),
    "server_version": hello.get("server_version"),
    "tool_count": len(tools),
    "tool_names": [t.get("name") for t in tools],
    "backend_op_events": invoke_events,
    "pi_output_chars": len(pi_out),
    "pi_output_tail": pi_out[-1500:],
}
json.dump(report, open(report_path, "w"), indent=1)
print(json.dumps({k: report[k] for k in
                  ("pi_exit", "protocol", "server_version", "tool_count",
                   "backend_op_events", "project_checks")}, indent=1))
PY

cleanup
trap - EXIT
[ "$PI_EXIT" -eq 0 ] || exit "$PI_EXIT"
echo "PI LIVE RUN COMPLETE (report: $REPORT)"