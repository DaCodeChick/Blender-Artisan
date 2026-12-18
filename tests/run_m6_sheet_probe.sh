#!/usr/bin/env bash
# M6 Stage-A probe: sheet.analyze on a character sheet, headless.
# Usage: ./tests/run_m6_sheet_probe.sh <sheet.png> [output_dir]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHEET="${1:?usage: run_m6_sheet_probe.sh <sheet.png> [output_dir]}"
OUT="${2:-/tmp/artisan_m6_probe}"
exec blender --background --factory-startup \
    --python "$REPO_ROOT/tests/m6_sheet_probe.py" -- "$SHEET" "$OUT"