"""Reproduce the main results end to end: python scripts/reproduce.py [--all] [--notebooks]

Needs the CRSP database (see scripts/wrds_download.py and RR_CRSP_DB). Steps, in order:
  run_choose_residualization  score k out of sample; k = 18 is then fixed in outputs/crsp/k_choice.csv
  run_residualization_dependence  eleven residualizations: how much the OU fits and signals depend on them
  run_reversion_replication   variance ratios against the date-shuffle null; residuals for k = 6, 18, 50
  run_reversal_test           Cartea, Cucuringu and Jin style reversal portfolio, with costs
  run_ceiling                 fit-free monthly labels and the predictability ceiling
  run_baselines               ridge and LightGBM prediction of next month's reversal strength
  run_placebo                 the same models on month-shuffled labels: the placebo test R^2
  --all adds run_tcn and run_reliability; --notebooks regenerates notebooks/methods/.
Finally make_results.py writes results/. The full run takes a few hours, most of it the
eight shuffle-null repetitions in run_reversion_replication.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = ["run_choose_residualization", "run_residualization_dependence", "run_reversion_replication", "run_reversal_test", "run_ceiling", "run_baselines",
        "run_placebo"]
EXTRA = ["run_tcn", "run_reliability"]

steps = MAIN + (EXTRA if "--all" in sys.argv else [])
if "--notebooks" in sys.argv:
    steps.append("make_method_notebooks")
steps.append("make_results")

t0 = time.time()
for step in steps:
    print(f"[{time.time() - t0:7.0f}s] {step}", flush=True)
    subprocess.run([sys.executable, str(HERE / f"{step}.py")], check=True)
print(f"[{time.time() - t0:7.0f}s] done")
