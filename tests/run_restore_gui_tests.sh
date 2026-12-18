#!/usr/bin/env bash
# M4.2 Gate 1: safe checkpoint restore inside a REAL isolated Blender GUI.
# Launches an isolated GUI Blender (factory startup, temp user config owned
# by the OS profile — never the user's live session), drives an approved
# restore over the protocol from an external client thread, and verifies:
# exact scene rollback, durable transaction record, main-thread liveness
# across the transition, no duplicate timers/listeners, rejection safety,
# and clean shutdown.
#
# Usage: ./tests/run_restore_gui_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
PROBE_DIR="$(mktemp -d /tmp/artisan_restore_gui.XXXXXX)"
export ARTISAN_RESTORE_GUI_PROBE="$PROBE_DIR"

cleanup() {
  [ -n "${BLENDER_PID:-}" ] && kill "$BLENDER_PID" 2>/dev/null || true
  wait "$BLENDER_PID" 2>/dev/null || true
  rm -rf "$PROBE_DIR"
}
trap cleanup EXIT

"$BLENDER" --factory-startup --python-exit-code 1 \
  --python "$REPO_ROOT/tests/blender/test_restore_gui.py" &
BLENDER_PID=$!

DEADLINE=$((SECONDS + 120))
while [ ! -f "$PROBE_DIR/result.json" ]; do
  if [ "$SECONDS" -ge "$DEADLINE" ]; then
    echo "GUI RESTORE TESTS TIMED OUT (120s ceiling)" >&2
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
print(json.dumps(data, indent=1)[:3000])
failed = [c["name"] for c in data["checks"] if not c["ok"]]
if failed or not data.get("all_ok"):
    print("FAILED:", failed)
    sys.exit(1)
print(f"GUI RESTORE TESTS PASSED ({len(data['checks'])} checks)")
PY