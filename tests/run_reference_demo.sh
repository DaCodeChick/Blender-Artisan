#!/usr/bin/env bash
# Run the reproducible Milestone-3 reference-driven modeling demonstration.
# Usage: ./tests/run_reference_demo.sh [path-to-blender] [output-dir]
#
# Defaults to a fresh timestamped output directory under /tmp so repeated
# runs never inherit stale project state. The demo exits nonzero if any
# invariant fails: measured silhouette improvement, landmark constraints,
# topology preservation, rollback restoration, and detection of the
# deliberately mis-scaled reference. Likeness is never claimed.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
OUT_DIR="${2:-/tmp/artisan_ref_demo.$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"
echo "reference demo output: $OUT_DIR"
exec timeout -k 5 120 "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/demos/reference_target.py" -- "$OUT_DIR"