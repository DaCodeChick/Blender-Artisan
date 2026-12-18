#!/usr/bin/env bash
# M7 Gate 1: validate silhouette/edge metrics against controlled fixtures.
# Pure python (no Blender). Usage: ./tests/run_m7_metric_fixtures.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec python3 "$REPO_ROOT/tests/m7_metric_fixtures.py"
