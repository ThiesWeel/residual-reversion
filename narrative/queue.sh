#!/usr/bin/env bash
# The remaining runs, one after another (written by Claude). Appends to narrative/RUNS.md.
# Queue A waits for the detrended CRSP heterogeneity passes, then runs the rest in order, the HMM last.
set -u
cd "$(dirname "$0")/.."
LOG=narrative/RUNS.md
run() {
  local t0=$(date +%s)
  "$@" > "narrative/logs/$(echo "$*" | tr -c 'A-Za-z0-9_' '_' | cut -c1-110).log" 2>&1
  local rc=$?
  echo "| $(date -d @$t0 '+%Y-%m-%d %H:%M') | \`$*\` | $(( $(date +%s) - t0 )) s | exit $rc |" >> $LOG
}
if [ "${1:-A}" = A ]; then
  until [ -f outputs/narrative/heterogeneity/crsp_pass19.json ]; do sleep 30; done
  run python narrative/heterogeneity/run_het.py crsp --passes 20 --fit none
  run python narrative/heterogeneity/run_het.py pairs --passes 20
  run python narrative/heterogeneity/run_het.py synthetic --workers 3
  run python narrative/heterogeneity/run_het.py summarize
  run python narrative/route/run_hmm_step2.py --workers 10
  run python narrative/route/hmm_summary.py
else
  until [ -f results/narrative/q6_null_grid.csv ]; do sleep 30; done
  run python narrative/ou_gated.py
fi
