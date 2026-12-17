#!/usr/bin/env bash
# Run the Milestone-2 construction integration suite headlessly.
# Usage: ./tests/run_construct_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_construct_ops.py"