#!/usr/bin/env bash
# Phase 3 power check runs (written by Claude); appends to narrative/RUNS.md like reruns.sh.
set -u
cd "$(dirname "$0")/.."
LOG=narrative/RUNS.md
run() {
  local t0=$(date +%s)
  "$@" > "narrative/logs/$(echo "$*" | tr -c 'A-Za-z0-9_' '_' | cut -c1-110).log" 2>&1
  local rc=$?
  echo "| $(date -d @$t0 '+%Y-%m-%d %H:%M') | \`$*\` | $(( $(date +%s) - t0 )) s | exit $rc |" >> $LOG
}
mode=${1:-crsp}
if [ "$mode" = crsp ]; then
  for d2 in a b; do
    run python narrative/power_check.py crsp --trend local --d2 $d2
    run python narrative/power_check.py crsp --trend local --d2 $d2 --w 252 --h 21 --L 252
  done
  run python narrative/power_check.py crsp --trend none
else
  W=${WORKERS:-4}
  for d2 in a b; do
    run python narrative/power_check.py synthetic --trend local --d2 $d2 --sims 40 --workers $W
  done
  run python narrative/power_check.py synthetic --trend none --sims 40 --workers $W
fi
