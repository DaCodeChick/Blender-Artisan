#!/usr/bin/env bash
# Run the reproducible Milestone-2 head-base modeling demonstration.
# Usage: ./tests/run_head_demo.sh [path-to-blender] [output-dir]
#
# Defaults to a fresh timestamped output directory under /tmp so repeated
# runs never inherit stale project state. The demo exits nonzero if any
# geometry/topology invariant fails; diagnostic renders are written for
# human/vision review (visual quality is never claimed from metrics).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
OUT_DIR="${2:-/tmp/artisan_head_demo.$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"
echo "head-base demo output: $OUT_DIR"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/demos/head_base.py" -- "$OUT_DIR"