"""Null check at three fit window lengths (synthetic markets only, no CRSP).

The 10 markets with no reversion of power_pca.py (pi = 0, seeds 7000 to 7009, 10 years, 300 stocks,
13 factors) are rebuilt with the same seeds. For each market, OU's pooled forecast skill against
19 sign flips is tested on the true residual and on the residual after the two stage PCA, with
OU fit windows of 60, 116 and 160 days and a 10 day forecast horizon. Without reversion z should be
about 0 at every window length.

  python narrative/null_window_check.py [--budget 150]
Resumable: every (market, window) pair is saved as soon as it is done, and a run stops starting new
pairs after --budget seconds. The PCA residual of each market is cached in .cache/ (not in git).
Writes results/narrative/null_window_z.csv.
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
H = 10
FLIPS = 19
OUT = ROOT / "results" / "narrative" / "null_window_z.csv"
CACHE = ROOT / ".cache" / "null_window"


def residuals(seed):
    """True and PCA residual (T, N) of the market with no reversion of power_pca.py, on the same days."""
    f = CACHE / f"market_{seed}.npz"
    if f.exists():
        z = np.load(f)
        return z["true"], z["pca"]
    from residual_reversion import synthetic
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.universe import Panel
    B = synthetic.simulate_market(ou_share=0.0, T=pp.T, N=pp.N, n_industries=pp.N_IND, n_style=pp.N_STYLE, b=0.9, seed=seed)
    panel = Panel(B.panel.ret, B.panel.eligible, B.panel.industry, B.panel.rf, B.panel.market, B.panel.cap)
    est = two_stage_residuals(panel, 1 + pp.N_IND + pp.N_STYLE)[0].values.astype(np.float64)
    true = np.where(np.isfinite(est), B.idio.values, np.nan)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, true=true, pca=est)
    return true, est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=150.0)
    args = ap.parse_args()
    t0 = time.time()
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["seed", "window"])
    have = set(zip(done.seed, done.window))
    for seed in SEEDS:
        for w in WINDOWS:
            if (seed, w) in have:
                continue
            if time.time() - t0 > args.budget:
                print(f"budget reached, {len(have)} of {len(SEEDS) * len(WINDOWS)} pairs done")
                return
            true, est = residuals(seed)
            rows = []
            for kind, e in (("true", true), ("pca", est)):
                kw = dict(pp.KW, w=w, h=H)
                r = flip_test(e, None, FLIPS, seed + 17, **kw)
                rows.append({"seed": seed, "window": w, "horizon": H, "residual": kind,
                             "pooled_z": r["pooled_z"], "pooled_p": r["pooled_p"], "pooled_excess": r["pooled_excess"]})
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.sort_values(["window", "seed", "residual"]).to_csv(OUT, index=False)
            have.add((seed, w))
            print(f"seed {seed} w {w}: true z {rows[0]['pooled_z']:+.2f}, pca z {rows[1]['pooled_z']:+.2f} ({time.time() - t0:.0f}s)", flush=True)
    print("all pairs done")


if __name__ == "__main__":
    main()
