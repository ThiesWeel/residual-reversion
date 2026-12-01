"""Q4: the power check through the two stage PCA pipeline, and with skill in episodes.

Written by Claude, on your request. Same design as narrative/power_check.py (planted OU, phi = 0.9,
in 20% of the stocks; the e8 statistics; a sign flip test with 19 flips), but on a full synthetic
market (13 factors) at a smaller size (10 years, 300 stocks), and each simulation is tested twice:
  true   on the true residual (the upper bound of power_check.py, at this size)
  pca    on the residual the pipeline estimates: two_stage_residuals with k = the true factor count
Two kinds of planted skill:
  constant   the planted stocks have OU of share pi all the time
  episodes   the planted stocks switch between OU of share pi and no OU, in episodes (a two state
             Markov chain per stock, mean duration 126 days in each state)
Built from two simulate_market draws with the same seed (identical factors and noise), so a stock's
return differs between them only by its OU part.

  python narrative/power_pca.py [--sims 20 --workers 3]
Writes outputs/crsp/narrative/power_pca_sims.csv and results/narrative/power_pca.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from power_check import flip_test

T, N, N_IND, N_STYLE = 2520, 300, 10, 3
LEVELS = (0.0, 0.2, 0.4, 0.6)            # reduced from 5 levels for run time (2026-11-29)
KW = dict(w=60, h=5, L=126, trend="local", carry=False, chunk=400)


def episodes_mask(T: int, n: int, mean_len: int, rng) -> np.ndarray:
    p = 1.0 / mean_len
    state = rng.random(n) < 0.5
    out = np.zeros((T, n), bool)
    for t in range(T):
        out[t] = state
        state = np.where(rng.random(n) < p, ~state, state)
    return out


def one_sim(args):
    pi, kind, seed, flips = args
    from residual_reversion import synthetic
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.universe import Panel
    kw = dict(T=T, N=N, n_industries=N_IND, n_style=N_STYLE, b=0.9, seed=seed)
    B = synthetic.simulate_market(ou_share=0.0, **kw)
    planted = np.arange(N) < int(0.2 * N)
    on = np.zeros((T, N), bool)
    if pi > 0:
        A = synthetic.simulate_market(ou_share=pi, **kw)
        on[:, planted] = True if kind == "constant" else episodes_mask(T, planted.sum(), 126, np.random.default_rng(seed + 3))
        idio = np.where(on, A.idio.values, B.idio.values)
    else:
        idio = B.idio.values
    x = B.panel.ret.values - B.idio.values + idio
    panel = Panel(pd.DataFrame(x, B.panel.ret.index, B.panel.ret.columns), B.panel.eligible, B.panel.industry,
                  B.panel.rf, B.panel.market, B.panel.cap)
    K = 1 + N_IND + N_STYLE
    est = two_stage_residuals(panel, K)[0].values.astype(np.float64)
    true = np.where(np.isfinite(est), idio, np.nan)               # same days as the estimate
    out = []
    for resid_kind, e in (("true", true), ("pca", est)):
        r = flip_test(e, None, flips, seed + 17, **KW)
        out.append({"pi": pi, "kind": kind, "seed": seed, "residual": resid_kind, **r})
    return out


def summarize(s: pd.DataFrame, alpha=0.05) -> pd.DataFrame:
    rows = []
    for (kind, resid, pi), g in s.groupby(["kind", "residual", "pi"]):
        r = {"kind": kind, "residual": resid, "pi": pi, "sims": len(g)}
        for stat in ("pooled", "persistence"):
            det = g[f"{stat}_p"] <= alpha
            r[f"{stat}_detect_rate"] = det.mean()
            r[f"{stat}_z_mean"] = g[f"{stat}_z"].mean()
            r[f"{stat}_excess_mean"] = g[f"{stat}_excess"].mean()
            r[f"{stat}_null_sd_mean"] = g[f"{stat}_null_sd"].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--flips", type=int, default=19)
    args = ap.parse_args()
    from residual_reversion.config import OUT_DIR
    priv = OUT_DIR / "narrative" / "power_pca_sims.csv"
    done = pd.read_csv(priv) if priv.exists() else pd.DataFrame(columns=["pi", "kind", "seed"])
    jobs = [(pi, kind, 7000 + 100 * i + s, args.flips) for kind in ("constant", "episodes") for i, pi in enumerate(LEVELS)
            for s in range(args.sims) if not (kind == "episodes" and pi == 0)]
    have = set(zip(done.pi, done.kind, done.seed))
    jobs = [j for j in jobs if (j[0], j[1], j[2]) not in have]
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        for rows in pool.imap_unordered(one_sim, jobs):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(priv, index=False)                       # saved after every simulation, to resume
            print(f"{rows[0]['kind']} pi={rows[0]['pi']} seed={rows[0]['seed']} ({time.time() - t0:.0f}s)", flush=True)
    zero = done[(done.pi == 0)]
    full = pd.concat([done, zero.assign(kind="episodes")], ignore_index=True)   # the same no-skill reference
    s = summarize(full)
    s.to_csv(HERE.parent / "results" / "narrative" / "power_pca.csv", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
