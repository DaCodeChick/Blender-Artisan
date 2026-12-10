#!/usr/bin/env bash
# GUI verification for Artisan Chat placement (left/right/bottom of the
# 3D viewport, reuse, reload, reopen). Same isolated-config pattern as
# run_gui_tests.sh.
#
# Usage: ./tests/run_gui_placement_tests.sh [path-to-blender]
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"

USERCFG="$(mktemp -d /tmp/artisan_place_cfg.XXXXXX)"
SHOTS="$(mktemp -d /tmp/artisan_place_shots.XXXXXX)"
REPORT="$(mktemp /tmp/artisan_place_report.XXXXXX)"
LOG="$(mktemp /tmp/artisan_place_log.XXXXXX)"

echo "user config : $USERCFG"
echo "screenshots : $SHOTS"
echo "report      : $REPORT"

BLENDER_USER_CONFIG="$USERCFG" \
ARTISAN_GUI_REPORT="$REPORT" \
ARTISAN_GUI_SHOTS="$SHOTS" \
timeout -k 5 180 "$BLENDER" --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_gui_placement.py" \
    > "$LOG" 2>&1
RUN_EXIT=$?

echo "--- stderr scan (draw/operator exceptions) ---"
if grep -nE "Traceback|Error: |Exception|Python script error" "$LOG" | grep -v "gui-place\|INFO\|Warning: Cannot open" ; then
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
if [ "$COUNT" != "0" ] || [ $RUN_EXIT -ne 0 ]; then
    echo "GUI PLACEMENT TESTS FAILED (blender exit=$RUN_EXIT, failed steps=$COUNT)"
    echo "$FAILURES" | tail -n +2
    exit 1
fi
echo
echo "--- phase 2: reopen the saved project in a FRESH Blender process ---"
REOPEN_BLEND="$SHOTS/reopen_test.blend"
REPORT2="$(mktemp /tmp/artisan_place_report2.XXXXXX)"
LOG2="$(mktemp /tmp/artisan_place_log2.XXXXXX)"
if [ ! -f "$REOPEN_BLEND" ]; then
    echo "!! no saved project to reopen ($REOPEN_BLEND missing)"
    exit 1
fi
BLENDER_USER_CONFIG="$USERCFG" \
ARTISAN_GUI_REPORT="$REPORT2" \
ARTISAN_GUI_SHOTS="$SHOTS" \
ARTISAN_REOPEN_BLEND=1 \
timeout -k 5 90 "$BLENDER" "$REOPEN_BLEND" \
    --python "$REPO_ROOT/tests/blender/test_gui_placement.py" \
    >> "$LOG2" 2>&1
RUN_EXIT2=$?
echo "phase 2 report: $REPORT2 (log: $LOG2)"
cat "$REPORT2" 2>/dev/null || echo "!! no phase-2 report"
FAILURES2=$(python3 - "$REPORT2" <<'EOF'
import json, sys
try:
    report = json.load(open(sys.argv[1]))
except Exception:
    print(1); sys.exit()
bad = [s["step"] for s in report["steps"] if not s["ok"]]
print(len(bad))
for s in report["steps"]:
    if not s["ok"]:
        print(s["step"]); print(s["error"])
EOF
)
COUNT2=$(echo "$FAILURES2" | head -1)

if [ "$COUNT2" != "0" ] || [ $RUN_EXIT2 -ne 0 ]; then
    echo "GUI PLACEMENT REOPEN PHASE FAILED (exit=$RUN_EXIT2, failed=$COUNT2)"
    echo "$FAILURES2" | tail -n +2
    exit 1
fi

echo "GUI PLACEMENT TESTS PASSED — screenshots in $SHOTS (full log: $LOG)"