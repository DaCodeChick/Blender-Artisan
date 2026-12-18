#!/usr/bin/env bash
# Run the M7 contour-driven construction op regression suite headlessly.
# Usage: ./tests/run_m7_ops_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_contour_ops.py"
