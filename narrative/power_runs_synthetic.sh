#!/usr/bin/env bash
# Phase 3 synthetic power curves (written by Claude); appends to narrative/RUNS.md.
set -u
cd "$(dirname "$0")/.."
for args in "--trend local --d2 a" "--trend local --d2 b"; do
  t0=$(date +%s)
  python narrative/power_check.py synthetic $args --sims 30 --levels 0,0.02,0.05,0.1,0.2,0.4 --workers 3 \
    > "narrative/logs/power_synthetic_$(echo $args | tr -c 'A-Za-z0-9' '_').log" 2>&1
  echo "| $(date -d @$t0 '+%Y-%m-%d %H:%M') | \`python narrative/power_check.py synthetic $args --sims 30 --levels 0,0.02,0.05,0.1,0.2,0.4 --workers 3\` | $(( $(date +%s) - t0 )) s | exit $? |" >> narrative/RUNS.md
done
