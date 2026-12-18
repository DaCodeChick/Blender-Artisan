#!/usr/bin/env bash
# GUI responsiveness verification for the Milestone 4 backend (M4 §16).
# Launches an isolated real Blender GUI, starts the loopback transport, and
# verifies from an external client thread that:
#   1. the backend connects and executes a real modeling operation;
#   2. the Blender main thread stays responsive during backend activity
#      (UI heartbeat timer keeps firing while requests are in flight);
#   3. a destructive operation reaches awaiting_approval and is resolved via
#      the protocol (auth.decide), with the decision recorded;
#   4. cancellation of queued work behaves honestly;
#   5. shutdown is clean and the process exits without hanging.
# Usage: ./tests/run_backend_gui_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
PROBE_DIR="$(mktemp -d /tmp/artisan_backend_gui.XXXXXX)"
export ARTISAN_BACKEND_GUI_PROBE="$PROBE_DIR"

cleanup() {
  [ -n "${BLENDER_PID:-}" ] && kill "$BLENDER_PID" 2>/dev/null || true
  wait "$BLENDER_PID" 2>/dev/null || true
  rm -rf "$PROBE_DIR"
}
trap cleanup EXIT

"$BLENDER" --factory-startup --python-exit-code 1 \
  --python "$REPO_ROOT/tests/blender/test_backend_gui.py" &
BLENDER_PID=$!

DEADLINE=$((SECONDS + 90))
while [ ! -f "$PROBE_DIR/result.json" ]; do
  if [ "$SECONDS" -ge "$DEADLINE" ]; then
    echo "GUI BACKEND TESTS TIMED OUT (90s ceiling)" >&2
    exit 1
  fi
  if ! kill -0 "$BLENDER_PID" 2>/dev/null; then
    echo "Blender exited before writing result.json" >&2
    exit 1
  fi
  sleep 1
done

python3 - "$PROBE_DIR/result.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
print(json.dumps(data, indent=1)[:2000])
failed = [c["name"] for c in data["checks"] if not c["ok"]]
if failed or not data.get("all_ok"):
    print("FAILED:", failed)
    sys.exit(1)
print(f"GUI BACKEND TESTS PASSED ({len(data['checks'])} checks)")
PY