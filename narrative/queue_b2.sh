#!/usr/bin/env bash
# Light runs after queue B (written by Claude): waits for Q7, then the per method check.
set -u
cd "$(dirname "$0")/.."
until [ -f results/narrative/q7_gated.csv ]; do sleep 30; done
t0=$(date +%s); python narrative/ou_by_method.py > narrative/logs/ou_by_method.log 2>&1; rc=$?
echo "| $(date -d @$t0 '+%Y-%m-%d %H:%M') | \`python narrative/ou_by_method.py\` | $(( $(date +%s) - t0 )) s | exit $rc |" >> narrative/RUNS.md
