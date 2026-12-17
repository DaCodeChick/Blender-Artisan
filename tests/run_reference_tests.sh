#!/usr/bin/env bash
# Run the Milestone-3 reference integration suite headlessly.
# Usage: ./tests/run_reference_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_reference_ops.py"
