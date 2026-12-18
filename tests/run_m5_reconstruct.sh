#!/usr/bin/env bash
# M5 deterministic reconstruction benchmark (Gate 1 baseline + Gate 2).
# Usage: ./tests/run_m5_reconstruct.sh [fixture-dir] [out-dir]
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FIXTURE="${1:-/tmp/artisan_m5_fixture}"
OUT="${2:-/tmp/artisan_m5_recon_$(date +%s)}"
exec blender --background --factory-startup \
    --python "$REPO_ROOT/tests/m5_reconstruct.py" -- "$FIXTURE" "$OUT"