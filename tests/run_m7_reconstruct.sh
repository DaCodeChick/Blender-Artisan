#!/usr/bin/env bash
# M7 contour-driven reconstruction driver: component-specific contour
# geometry + multi-metric evaluation + bounded refinement + acceptance
# against pre-registered thresholds. Headless.
# Usage: ./tests/run_m7_reconstruct.sh <analysis.json> <out_dir> <sheet.png>
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ANALYSIS="${1:?usage: run_m7_reconstruct.sh <analysis.json> <out_dir> <sheet.png>}"
OUT="${2:?need out_dir}"
SHEET="${3:?need sheet path}"
exec blender --background --factory-startup \
    --python "$REPO_ROOT/tests/m7_reconstruct.py" -- \
    "$ANALYSIS" "$OUT" "$SHEET"
