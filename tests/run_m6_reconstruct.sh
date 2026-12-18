#!/usr/bin/env bash
# M6 reconstruction driver: component inference + lofted geometry +
# measured evaluation against the sheet. Headless.
# Usage: ./tests/run_m6_reconstruct.sh <analysis.json> <out_dir> <sheet.png> [label_filter]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ANALYSIS="${1:?usage: run_m6_reconstruct.sh <analysis.json> <out_dir> <sheet.png> [label_filter]}"
OUT="${2:?need out_dir}"
SHEET="${3:?need sheet path}"
ONLY="${4:-}"
exec blender --background --factory-startup \
    --python "$REPO_ROOT/tests/m6_reconstruct.py" -- \
    "$ANALYSIS" "$OUT" "$SHEET" "$ONLY"