#!/usr/bin/env bash
# Run the diagnostic-render visual rig integration suite headlessly.
# Usage: ./tests/run_render_visual_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_render_visual.py"