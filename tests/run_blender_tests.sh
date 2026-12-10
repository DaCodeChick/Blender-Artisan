#!/usr/bin/env bash
# Run the Blender integration test suite headlessly.
# Usage: ./tests/run_blender_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_ops_blender.py"