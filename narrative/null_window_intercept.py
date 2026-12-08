"""Null check without the rolling intercept (audit item I1; synthetic markets only, no CRSP).

In markets with no reversion, OU looks worse on our PCA residuals than on their sign flips, more so for longer fit
windows (narrative/null_window_check.py, results/narrative/null_window_z.csv). Every residual subtracts the stock's
mean excess return over the 252 day PCA window, a slowly moving intercept. This script reruns the same check on the
same 10 markets (seeds 7000 to 7009), with OU fit on 60, 116 and 160 days and 10 day forecasts against 19 sign flips,
on the PCA residual built three ways (factor_residuals.two_stage_residuals, intercept=...):
  trailing   the published residual (mean over the window t-252 .. t-1),
  none       no intercept,
  expanding  the stock's mean over all days before t.

Decision rule, fixed before the run: the intercept counts as the main cause if, with intercept="none", the mean z
over the 10 markets lies within 2 / sqrt(10) = 0.63 of the true residual's mean z at every window length. The
"trailing" rows must reproduce null_window_z.csv, which checks the rebuild.

  python narrative/null_window_intercept.py [--budget 150]
Resumable. Residuals are cached in .cache/null_window_intercept/ (not in git).
Writes results/narrative/null_window_intercept.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
import power_pca as pp  # noqa: E402
from power_check import flip_test  # noqa: E402

SEEDS = range(7000, 7010)
WINDOWS = (60, 116, 160)
VARIANTS = ("trailing", "none", "expanding")
H = 10
FLIPS = 19
OUT = ROOT / "results" / "narrative" / "null_window_intercept.csv"
CACHE = ROOT / ".cache" / "null_window_intercept"


def residual(seed, variant):
    f = CACHE / f"market_{seed}_{variant}.npy"
    if f.exists():
        return np.load(f)
    from residual_reversion import synthetic
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.universe import Panel
    B = synthetic.simulate_market(ou_share=0.0, T=pp.T, N=pp.N, n_industries=pp.N_IND, n_style=pp.N_STYLE, b=0.9, seed=seed)
    panel = Panel(B.panel.ret, B.panel.eligible, B.panel.industry, B.panel.rf, B.panel.market, B.panel.cap)
    est = two_stage_residuals(panel, 1 + pp.N_IND + pp.N_STYLE, intercept=variant)[0].values.astype(np.float64)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, est)
    return est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=150.0)
    args = ap.parse_args()
    t0 = time.time()
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["seed", "window", "variant"])
    have = set(zip(done.seed, done.window, done.variant))
    for seed in SEEDS:
        for variant in VARIANTS:
            for w in WINDOWS:
                if (seed, w, variant) in have:
                    continue
                if time.time() - t0 > args.budget:
                    print(f"budget reached, {len(have)} of {len(SEEDS) * len(WINDOWS) * len(VARIANTS)} done")
                    return
                e = residual(seed, variant)
                r = flip_test(e, None, FLIPS, seed + 17, **dict(pp.KW, w=w, h=H))
                row = {"seed": seed, "window": w, "horizon": H, "variant": variant,
                       "pooled_z": r["pooled_z"], "pooled_p": r["pooled_p"], "pooled_excess": r["pooled_excess"]}
                done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                done.sort_values(["variant", "window", "seed"]).to_csv(OUT, index=False)
                have.add((seed, w, variant))
                print(f"seed {seed} {variant} w {w}: z {row['pooled_z']:+.2f} ({time.time() - t0:.0f}s)", flush=True)
    print("all done")


if __name__ == "__main__":
    main()
