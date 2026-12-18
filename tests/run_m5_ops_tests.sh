#!/usr/bin/env bash
# Run the M5 production-change regression suite headlessly.
# Usage: ./tests/run_m5_ops_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_m5_ops.py"