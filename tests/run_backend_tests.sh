#!/usr/bin/env bash
# Run the Milestone 4 backend transport integration tests headlessly.
# Usage: ./tests/run_backend_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_backend_transport.py"