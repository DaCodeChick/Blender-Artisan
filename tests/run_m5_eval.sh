#!/usr/bin/env bash
# M5 Stage D — independent GT evaluation with repeatability check (D2).
# Runs the reconstruction twice from the same fixture, evaluates each
# final scene independently, and requires identical acceptance plus
# metric agreement between the two runs.
# Usage: ./tests/run_m5_eval.sh [fixture-dir]
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FIXTURE="${1:-/tmp/artisan_m5_fixture}"
BASE="/tmp/artisan_m5_eval_$(date +%s)"
mkdir -p "$BASE"
RC=0

for RUN in 1 2; do
  OUT="$BASE/run$RUN"
  echo "=== run $RUN: reconstruct ==="
  blender --background --factory-startup \
      --python "$REPO_ROOT/tests/m5_reconstruct.py" -- "$FIXTURE" "$OUT" \
      > "$OUT.log" 2>&1
  if [ $? -ne 0 ]; then
    echo "reconstruction FAILED in run $RUN"; tail -20 "$OUT.log"; RC=1
    continue
  fi
  echo "=== run $RUN: independent eval ==="
  blender --background --factory-startup \
      --python "$REPO_ROOT/tests/m5_independent_eval.py" -- \
      "$FIXTURE" "$OUT" "$OUT/independent_eval" > "$BASE/eval$RUN.log" 2>&1
  if [ $? -ne 0 ]; then
    echo "independent eval FAILED in run $RUN"; tail -25 "$BASE/eval$RUN.log"
    RC=1
  fi
done

# repeatability (D2): acceptance and metrics must agree across runs
if [ $RC -eq 0 ]; then
  python3 - "$BASE" <<'PYEOF'
import json, sys
base = sys.argv[1]
r1 = json.load(open(f"{base}/run1/independent_eval/eval_report.json"))
r2 = json.load(open(f"{base}/run2/independent_eval/eval_report.json"))
ok = r1["ok"] and r2["ok"]
problems = []
if r1["ok"] != r2["ok"]:
    problems.append("acceptance differs between runs")
for role in r1["views"]:
    d = abs(r1["views"][role]["iou"] - r2["views"][role]["iou"])
    if d > 1e-9:
        problems.append(f"view {role} IoU differs by {d}")
for lm1, lm2 in zip(r1["landmarks"], r2["landmarks"]):
    if abs(lm1["displacement"] - lm2["displacement"]) > 1e-9:
        problems.append(f"landmark {lm1['name']} displacement differs")
for d1, d2 in zip(r1["dimensions"], r2["dimensions"]):
    if abs(d1["error"] - d2["error"]) > 1e-9:
        problems.append(f"dimension {d1['dimension']} differs")
if problems:
    print("REPEATABILITY FAILED:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("REPEATABILITY: identical acceptance and metrics across 2 runs")
PYEOF
  [ $? -ne 0 ] && RC=1
fi

echo "report dir: $BASE"
if [ $RC -eq 0 ]; then echo "M5 EVALUATION PASSED"; else echo "M5 EVALUATION FAILED"; fi
exit $RC