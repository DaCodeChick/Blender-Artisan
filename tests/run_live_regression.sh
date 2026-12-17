#!/usr/bin/env bash
# Milestone 3.1 live oMLX regression scenario — EXPLICITLY INVOKED ONLY.
# Never part of any normal suite. Unavailable server => SKIPPED, exit 0.
# Usage: tests/run_live_regression.sh [report-json-path]
set -u
cd "$(dirname "$0")/.."
REPORT="${1:-/tmp/artisan_live_regression.$(date +%Y%m%d_%H%M%S).json}"
export ARTISAN_LIVE_REGRESSION_REPORT="$REPORT"
echo "live regression report -> $REPORT"
uv run python tests/live_regression.py
code=$?
echo "exit=$code (0 = RUN+passed or SKIPPED; 1 = reachable but failed)"
exit $code