#!/usr/bin/env bash
# GUI verification for the Artisan configuration UI.
# Launches a real Blender GUI window with an ISOLATED user config
# (BLENDER_USER_CONFIG), runs tests/blender/test_gui_ui.py, scans stderr
# for UI/draw exceptions, and keeps the screenshots.
#
# Usage: ./tests/run_gui_tests.sh [path-to-blender]
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"

USERCFG="$(mktemp -d /tmp/artisan_gui_cfg.XXXXXX)"
SHOTS="$(mktemp -d /tmp/artisan_gui_shots.XXXXXX)"
REPORT="$(mktemp /tmp/artisan_gui_report.XXXXXX)"
LOG="$(mktemp /tmp/artisan_gui_log.XXXXXX)"

echo "user config : $USERCFG"
echo "screenshots : $SHOTS"
echo "report      : $REPORT"

BLENDER_USER_CONFIG="$USERCFG" \
ARTISAN_GUI_REPORT="$REPORT" \
ARTISAN_GUI_SHOTS="$SHOTS" \
timeout -k 5 120 "$BLENDER" --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_gui_ui.py" \
    > "$LOG" 2>&1
RUN_EXIT=$?

echo "--- stderr scan (draw/operator exceptions) ---"
if grep -nE "Traceback|Error: |Exception|Python script error" "$LOG" | grep -v "gui-test\|INFO\|Warning: Cannot open" ; then
    echo "!! exceptions found in Blender output"
    EXIT=1
else
    echo "clean"
fi

echo "--- report ---"
cat "$REPORT" 2>/dev/null || { echo "!! no report written (Blender crashed?)"; tail -30 "$LOG"; exit 1; }

FAILURES=$(python3 - "$REPORT" <<'EOF'
import json, sys
report = json.load(open(sys.argv[1]))
bad = [s["step"] for s in report["steps"] if not s["ok"]]
print(len(bad))
for s in report["steps"]:
    if not s["ok"]:
        print(s["step"]); print(s["error"])
EOF
)
COUNT=$(echo "$FAILURES" | head -1)

echo
if [ "$COUNT" != "0" ] || [ $RUN_EXIT -ne 0 ] || [ "${EXIT:-0}" != "0" ]; then
    echo "GUI TESTS FAILED (blender exit=$RUN_EXIT, failed steps=$COUNT, stderr_exit=${EXIT:-0})"
    echo "$FAILURES" | tail -n +2
    exit 1
fi
echo "GUI TESTS PASSED — screenshots in $SHOTS (full log: $LOG)"