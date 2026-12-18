#!/usr/bin/env bash
# Headless Blender tests for the M4.2 safe-restore architecture.
# Usage: ./tests/run_restore_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_restore_headless.py"