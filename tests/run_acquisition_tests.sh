#!/usr/bin/env bash
# Run the Milestone 4 reference-acquisition integration tests headlessly.
# Usage: ./tests/run_acquisition_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_acquisition.py"