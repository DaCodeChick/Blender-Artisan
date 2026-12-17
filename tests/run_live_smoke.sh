#!/usr/bin/env bash
# Explicitly-invoked live inference smoke test (Milestone 3, §10).
# NOT part of any normal suite: when the local inference server is down
# this reports SKIPPED and exits 0; normal suites are unaffected.
# Usage: ./tests/run_live_smoke.sh [report-json-path]
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPORT_PATH="${1:-/tmp/artisan_live_smoke.$(date +%Y%m%d_%H%M%S).json}"
export ARTISAN_LIVE_REPORT="$REPORT_PATH"
echo "live smoke report: $REPORT_PATH"
exec timeout -k 5 180 uv run python "$REPO_ROOT/tests/live_smoke.py"