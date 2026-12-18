#!/usr/bin/env bash
# M5 benchmark fixture generator (headless, isolated).
# Usage: ./tests/run_m5_fixture.sh [fixture-dir] [resolution]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FIXTURE="${1:-/tmp/artisan_m5_fixture_$(date +%s)}"
RES="${2:-256}"
exec blender --background --factory-startup \
    --python "$REPO_ROOT/tests/m5_fixture.py" -- "$FIXTURE" "$RES"