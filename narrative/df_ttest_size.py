"""Size of the Dickey-Fuller t-test used by the window filter, on simulated random walks of 60 days.

The filter in narrative/ou_gated.py tests each 60 day window with the t-statistic form of the Dickey-Fuller test
(constant, no lags) and MacKinnon's asymptotic p-values. On the null's residuals it passes 6.9% of windows at the 5%
level. Two causes could explain the excess: asymptotic p-values on only 59 pairs, and noise with fat tails and
volatility clusters. This script measures the pass rate on random walks whose daily moves are
  gaussian   independent N(0, 1),
  t4         independent Student t with 4 degrees of freedom (fat tails),
  garch_t4   GARCH(1,1) with t(4) shocks, omega 0.05, alpha 0.08, beta 0.90 (fat tails and volatility clusters),
with the same statistic and the same p-value function as the filter.

Decision rule, fixed before the run: the share of the excess 6.9% - 5% that the Gaussian rate explains,
(gaussian - 5%) / (6.9% - 5%), is attributed to asymptotic p-values on short windows, the rest to the noise.

  python narrative/df_ttest_size.py [--n 100000]
Writes results/narrative/df_ttest_size.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.adfvalues import mackinnonp

OUT = Path(__file__).resolve().parent.parent / "results" / "narrative" / "df_ttest_size.csv"
W = 60
NULL_RATE = 0.069   # the null's pass rate in results/narrative/q7_gated.csv (all periods)


def tstat(dY: np.ndarray) -> np.ndarray:
    """Dickey-Fuller t-statistic (constant, no lags) of each column's cumulated moves, as in ou_gated.rolling_adf_p."""
    Y = np.cumsum(dY, axis=0)
    y0, y1 = Y[:-1], Y[1:]
    n = len(y0)
    V00 = ((y0 - y0.mean(0)) ** 2).sum(0)
    C01 = ((y0 - y0.mean(0)) * (y1 - y1.mean(0))).sum(0)
    V11 = ((y1 - y1.mean(0)) ** 2).sum(0)
    phi = C01 / V00
    sse = np.maximum(V11 - phi * C01, 1e-300)
    return (phi - 1) / np.sqrt(sse / (n - 2) / V00)


def pvalue(t: np.ndarray) -> np.ndarray:
    grid = np.linspace(-12, 4, 3201)
    pg = np.array([mackinnonp(x, regression="c", N=1) for x in grid])
    return np.interp(t, grid, pg)


def moves(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "gaussian":
        return rng.standard_normal((W, n))
    z = rng.standard_t(4, (W + 250, n)) / np.sqrt(2.0)       # unit variance
    if kind == "t4":
        return z[:W]
    om, al, be = 0.05, 0.08, 0.90
    h = np.full(n, om / (1 - al - be))
    out = np.empty_like(z)
    for t in range(len(z)):                                   # 250 burn-in days
        out[t] = np.sqrt(h) * z[t]
        h = om + al * out[t] ** 2 + be * h
    return out[-W:]


def main(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for kind in ("gaussian", "t4", "garch_t4"):
        p = pvalue(tstat(moves(kind, n, rng)))
        rate = float((p < 0.05).mean())
        rows.append({"moves": kind, "windows": n, "pass_rate_5pct": rate,
                     "se": np.sqrt(rate * (1 - rate) / n),
                     "share_of_null_excess": (rate - 0.05) / (NULL_RATE - 0.05)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    df = main(ap.parse_args().n)
    df.to_csv(OUT, index=False, float_format="%.4f")
    print(df.to_string(index=False))
