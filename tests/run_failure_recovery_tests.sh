#!/usr/bin/env bash
# M4.3 B6: bounded failure/recovery scenarios (scripted fault injection).
# Usage: ./tests/run_failure_recovery_tests.sh [path-to-blender]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${1:-blender}"
exec "$BLENDER" --background --factory-startup \
    --python "$REPO_ROOT/tests/blender/test_failure_recovery.py"