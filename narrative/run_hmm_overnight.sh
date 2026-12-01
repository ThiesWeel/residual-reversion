#!/usr/bin/env bash
# The HMM rerun with 3 workers, then its summary (written by Claude, overnight). Appends to RUNS.md.
cd "$(dirname "$0")/.."
t0=$(date +%s); python narrative/route/run_hmm_step2.py --workers 3 > narrative/logs/hmm_step2_3w.log 2>&1; rc=$?
echo "| $(date -d @$t0 '+%Y-%m-%d %H:%M') | \`python narrative/route/run_hmm_step2.py --workers 3\` (restart with 3 workers; 36 finished tasks reused) | $(( $(date +%s) - t0 )) s | exit $rc |" >> narrative/RUNS.md
[ $rc -eq 0 ] || exit $rc
t0=$(date +%s); python narrative/route/hmm_summary.py > narrative/logs/hmm_summary.log 2>&1; rc=$?
echo "| $(date -d @$t0 '+%Y-%m-%d %H:%M') | \`python narrative/route/hmm_summary.py\` | $(( $(date +%s) - t0 )) s | exit $rc |" >> narrative/RUNS.md
