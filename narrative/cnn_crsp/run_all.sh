#!/usr/bin/env bash
# The CNN on residual spreads, every step in order (DESIGN.md). Claude, 30 November 2026.
# Waits until the regime power check has ended (no other heavy job at the same time), then runs one step at a
# time, logs each in narrative/RUNS.md, and stops at the first failure. The demo goes first: it is small and
# checks the code path before the CRSP runs.
cd "$(dirname "$0")/../.."
# ON HOLD (30 Nov 2026, Thies): no CNN training, demo or CRSP, until the window inspection notebook
# (make_windows_notebook.py) has been seen and the detrending option chosen; the settings will change after it.
# Note: the wait line below matched the row that logged the PCA arm's memory stop, which is how this chain ran
# its demo steps at 22:35; it needs a different trigger before any reuse.
echo "run_all.sh is on hold: see the comment at the top" >&2; exit 2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONIOENCODING=utf-8
LOG=narrative/logs/cnn_crsp.log
until grep -q 'run_power_regime.py --arm pca --sims 12' narrative/RUNS.md; do sleep 30; done   # the power check's last arm has ended
sleep 20
step() {
  local what="$1"; shift
  local t0=$(date +%s)
  echo "== $what: $*" >> $LOG
  python "$@" >> $LOG 2>&1
  local rc=$?
  echo "| $(date -d @$t0 '+%Y-%m-%d %H:%M') | \`python $*\` ($what) | $(( $(date +%s) - t0 )) s | exit $rc |" >> narrative/RUNS.md
  [ $rc -eq 0 ] || { echo "stopped at $what (exit $rc)" >> $LOG; exit $rc; }
}
B=narrative/cnn_crsp/build.py; T=narrative/cnn_crsp/train.py; R=narrative/cnn_crsp/report.py
step "demo windows, real" $B demo real
step "demo windows, sign flip" $B demo sign_flip
for v in v1 v3; do for s in real sign_flip; do step "demo training" $T demo $v $s; done; done
step "demo report" $R demo
step "CRSP windows, real" $B crsp real
step "CRSP windows, sign flip" $B crsp sign_flip
step "CRSP training" $T crsp v1 real
step "CRSP training" $T crsp v1 sign_flip
step "CRSP report (V1, sign flip)" $R crsp
step "CRSP training" $T crsp v3 real
step "CRSP training" $T crsp v3 sign_flip
step "CRSP report (V1, V3)" $R crsp
step "CRSP windows, drift preserving null" $B crsp drift
step "CRSP training" $T crsp v1 drift
step "CRSP windows, block sign flip" $B crsp block
step "CRSP training" $T crsp v1 block
step "CRSP report (all nulls)" $R crsp
echo "all steps done" >> $LOG
