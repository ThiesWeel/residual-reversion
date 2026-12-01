"""Q6: why is OU's pooled skill on CRSP worse than under the sign flip null?

Written by Claude. Uses the e8 statistics (power_check.diagnostics) on the e8 subsample of 1,600
stocks, the pipeline's residuals (PCA k = 18), eligible stock days only, 1999 to 2025.

  (a) autocorrelation of daily residual returns at lags 1 to 5, pooled over stock days and by
      period: sum e_t e_{t-k} / sum e_t^2 over eligible pairs; interval from a bootstrap over months
  (b) OU against nulls on a grid: W = 30, 60, 126, 252; H = 1, 5, 21; with and without detrending
      (D1 (c), D2 (a)). Pooled skill, real against:
        sign_flip      every day an independent sign (the original null): no autocorrelation at all
        block_flip5    one sign per block of 5 days: keeps the volatility timing and every
                       dependence inside 5 day blocks (short term continuation), removes the rest
        block_flip21   the same with 21 day blocks: keeps drift and continuation up to a month
        block_boot10   circular block bootstrap of each stock's residual series, 10 day blocks
                       (as you suggested): keeps short dependence, moves the volatility timing
      Two draws per null; the report gives their mean and the real minus null gap.
  Reading: if real is worse than sign_flip but equal to block_flip5, short term continuation
  explains it; if it is still worse than block_flip5 but equal to block_flip21, dependence between
  one week and one month (drift); if the gap appears only with detrending, the fit itself.

  python narrative/ou_null_diagnosis.py
Writes results/narrative/q6_autocorrelation.csv and q6_null_grid.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from power_check import diagnostics

OUT = HERE.parent / "results" / "narrative"
PERIODS = [("1999-2006", "2006-12-31"), ("2007-2014", "2014-12-31"), ("2015-2018", "2018-12-31"), ("2019-2025", "2099-12-31")]


def block_flip(dY: np.ndarray, b: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(dY) / b))
    s = np.where(rng.random((nb, dY.shape[1])) < 0.5, -1.0, 1.0)
    return dY * np.repeat(s, b, axis=0)[:len(dY)]


def block_bootstrap(dY: np.ndarray, b: int, seed: int) -> np.ndarray:
    """Circular block bootstrap of each column over its own finite days; the NaN pattern is kept."""
    rng = np.random.default_rng(seed)
    out = np.full_like(dY, np.nan)
    for j in range(dY.shape[1]):
        idx = np.flatnonzero(np.isfinite(dY[:, j]))
        n = len(idx)
        if n < 2 * b:
            continue
        x = dY[idx, j]
        starts = rng.integers(0, n, int(np.ceil(n / b)))
        pos = (starts[:, None] + np.arange(b)[None, :]).ravel()[:n] % n
        out[idx, j] = x[pos]
    return out


def autocorr(dY: np.ndarray, elig: np.ndarray, dates, lags=(1, 2, 3, 4, 5), n_boot: int = 300) -> pd.DataFrame:
    e = np.where(np.isfinite(dY) & elig, dY, np.nan)
    month = pd.DatetimeIndex(dates).to_period("M").astype(str).values
    per = np.select([dates <= pd.Timestamp(x) for _, x in PERIODS], [p for p, _ in PERIODS], "")
    rows = []
    rng = np.random.default_rng(0)
    for k in lags:
        prod = e[k:] * e[:-k]
        sq = e[k:] ** 2
        ok = np.isfinite(prod)
        num = pd.Series(np.where(ok, prod, 0).sum(1)).groupby(month[k:]).sum()
        den = pd.Series(np.where(ok, sq, 0).sum(1)).groupby(month[k:]).sum()
        for p_name in ["all"] + [p for p, _ in PERIODS]:
            m = np.ones(len(num), bool) if p_name == "all" else np.isin(num.index, np.unique(month[k:][per[k:] == p_name]))
            nm, dm = num.values[m], den.values[m]
            boot = []
            for _ in range(n_boot):
                i = rng.integers(0, len(nm), len(nm))
                boot.append(nm[i].sum() / dm[i].sum())
            rows.append({"lag": k, "period": p_name, "autocorr": nm.sum() / dm.sum(),
                         "lo90": np.percentile(boot, 5), "hi90": np.percentile(boot, 95), "months": int(m.sum())})
    return pd.DataFrame(rows)


def grid(dY: np.ndarray, elig: np.ndarray, draws: int = 2) -> pd.DataFrame:
    nulls = {"sign_flip": lambda s: np.where(np.random.default_rng(s).random(dY.shape) < 0.5, -1.0, 1.0) * dY,
             "block_flip5": lambda s: block_flip(dY, 5, s), "block_flip21": lambda s: block_flip(dY, 21, s),
             "block_boot10": lambda s: block_bootstrap(dY, 10, s)}
    null_data = {name: [f(1000 * i + 17) for i in range(draws)] for name, f in nulls.items()}
    rows = []
    t0 = time.time()
    for W in (30, 60, 126, 252):
        L = 252 if W == 252 else 126
        for H in (1, 5, 21):
            for trend in ("none", "local"):
                kw = dict(w=W, h=H, L=L, trend=trend, carry=False, chunk=400)
                real = diagnostics(dY, elig, **kw)
                r = {"W": W, "H": H, "fit": "no detrending" if trend == "none" else "detrended (D1 c, D2 a)",
                     "real_pooled": real["pooled"], "real_persistence": real["persistence"]}
                for name, data in null_data.items():
                    vals = [diagnostics(x, elig, **kw) for x in data]
                    r[f"{name}_pooled"] = np.mean([v["pooled"] for v in vals])
                    r[f"{name}_pooled_spread"] = np.ptp([v["pooled"] for v in vals])
                    r[f"gap_vs_{name}"] = real["pooled"] - r[f"{name}_pooled"]
                rows.append(r)
                print(W, H, trend, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, f"{time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def main():
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    dates = p["ret"].index
    cols = np.random.default_rng(1).choice(p["ret"].shape[1], 1600, replace=False)   # e8's subsample
    elig = p["eligible"].values[:, cols]
    del p
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"].values[:, cols].astype(np.float64)
    a = autocorr(dY, elig, dates)
    a.to_csv(OUT / "q6_autocorrelation.csv", index=False)
    print(a.round(4).to_string(index=False), flush=True)
    g = grid(dY, elig)
    g.to_csv(OUT / "q6_null_grid.csv", index=False)


if __name__ == "__main__":
    main()
