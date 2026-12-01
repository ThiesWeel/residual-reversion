#!/usr/bin/env bash
# Phase 2 reruns for the narrative (written by Claude). Appends each command and its run time to
# narrative/RUNS.md. Run from residual-reversion/:  bash narrative/reruns.sh
set -u
cd "$(dirname "$0")/.."
LOG=narrative/RUNS.md
ENV=outputs/crsp/environment
BAK=$ENV/_backup_20261129
run() {
  local t0=$(date +%s)
  echo "running: $*"
  "$@" > "narrative/logs/$(echo "$*" | tr -c 'A-Za-z0-9_' '_' | cut -c1-90).log" 2>&1
  local rc=$? t1=$(date +%s)
  echo "| $(date -d @$t0 '+%Y-%m-%d %H:%M') | \`$*\` | $((t1 - t0)) s | exit $rc |" >> $LOG
}
check() {  # identical to the backup?
  if cmp -s "$1" "$BAK/$(basename "$1")"; then r=identical; else r=DIFFERENT; fi
  echo "| $(date '+%Y-%m-%d %H:%M') | check default unchanged: \`$(basename "$1")\` | | $r |" >> $LOG
}
mkdir -p narrative/logs
PY=python
# 1. defaults must reproduce the existing outputs
run $PY environment/e8_skill_diagnostics.py pca18
check $ENV/skill_diagnostics_pca18.csv
run $PY environment/e2_episodes.py --method pca18
run $PY environment/e2_episodes.py --method pca18 --null
run $PY environment/e6_models.py
for f in meta_pca18.csv meta_pca18_null.csv models_pca18.csv models_pca18_null.csv univariate_pca18.csv univariate_pca18_null.csv; do check $ENV/$f; done
# 2. detrended, D1 (c), both D2 variants, real and null
for d2 in a b; do
  run $PY environment/e2_episodes.py --method pca18 --detrend local --d2 $d2
  run $PY environment/e2_episodes.py --method pca18 --null --detrend local --d2 $d2
  run $PY environment/e6_models.py --detrend local --d2 $d2
  run $PY environment/e8_skill_diagnostics.py pca18 --detrend local --d2 $d2
done
# 3. D1 (a) as a check, skill diagnostics only
run $PY environment/e8_skill_diagnostics.py pca18 --detrend joint --d2 a
# 4. the residualization dependence comparison, detrended
run $PY narrative/run_dependence_detrended.py
echo done
