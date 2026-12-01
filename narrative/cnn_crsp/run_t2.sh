#!/usr/bin/env bash
# Target 2, step 2 (DESIGN.md "Target 2"): build, train and report, one job at a time. Claude, 1 December 2026.
# Each step is retried after 120 s when it pauses for low memory (exit 3), up to 30 times; every step is logged in RUNS.md.
cd "$(dirname "$0")/../.."
step () {
  local desc="$1"; shift
  local st t0 e pauses=0
  st=$(date +%H:%M); t0=$(date +%s)
  while true; do
    "$@" > "narrative/logs/t2_$(echo "$*" | tr ' /.' '___' | tail -c 40).log" 2>&1
    e=$?
    [ $e -ne 3 ] && break
    pauses=$((pauses + 1)); [ $pauses -ge 30 ] && break
    sleep 120
  done
  local last; last=$(tail -1 "narrative/logs/t2_$(echo "$*" | tr ' /.' '___' | tail -c 40).log" | tr '|' '/' | cut -c1-220)
  printf '| 2026-12-01 %s | `%s` (%s) | %s s | exit %s; %s low memory pauses; %s |\n' "$st" "$*" "$desc" "$(( $(date +%s) - t0 ))" "$e" "$pauses" "$last" >> narrative/RUNS.md
  return $e
}
step "CNN target 2 windows, real; private outputs" python narrative/cnn_crsp/build_t2.py real || exit 1
step "CNN target 2 windows, sign flip; private outputs" python narrative/cnn_crsp/build_t2.py sign_flip || exit 1
step "CNN target 2 training, real" python narrative/cnn_crsp/train_t2.py real || exit 1
step "CNN target 2 training, sign flip" python narrative/cnn_crsp/train_t2.py sign_flip || exit 1
step "CNN target 2 evaluation; aggregates and figure" python narrative/cnn_crsp/report_t2.py || exit 1
echo ALL DONE
