#!/usr/bin/env bash
# Run the M6 sheet-analysis op regression suite headlessly.
# Usage: ./tests/run_m6_ops_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_sheet_ops.py"