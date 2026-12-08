"""Power of the Dickey-Fuller test on short windows (simulation only, no CRSP).

For each OU fit window W (60, 116, 160 days) and true AR(1) coefficient phi, simulate N windows of a
stationary AR(1) with Gaussian noise, fit phi with the package's own OU fit (dependence.window_ou,
least squares with an intercept on the W - 1 pairs of the window), and test for a unit root with the
coefficient form of the Dickey-Fuller test, T (phi_hat - 1) with T = W - 1. The 5% bar is the 5%
quantile of that statistic on N simulated random walks of the same length, so the test has size 5%
by construction. phi = 1 is the random walk itself (its reject rate is the size).

Columns: window, phi, half_life_days (ln 2 / -ln phi), mean_T_bias (mean of T (phi_hat - 1)),
mean_phi_hat, bar_5pct (critical value of T (phi_hat - 1)), phi_hat_bar (1 + bar / T, the largest
phi_hat that rejects), reject_rate (power; the size for phi = 1).

  python narrative/df_power.py [--n 100000]
Writes results/narrative/df_power.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT)]
from residual_reversion.dependence import window_ou  # noqa: E402

WINDOWS = (60, 116, 160)
PHIS = (0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 1.0)
OUT = ROOT / "results" / "narrative" / "df_power.csv"


def increments(phi: float, W: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Daily moves (W, n) of n windows of an AR(1) with coefficient phi, started from its stationary law
    (a random walk started at 0 for phi = 1)."""
    e = rng.standard_normal((W, n))
    if phi >= 1.0:
        return e
    Y = np.empty((W, n))
    Y[0] = e[0] / np.sqrt(1.0 - phi ** 2)
    for t in range(1, W):
        Y[t] = phi * Y[t - 1] + e[t]
    return np.diff(Y, axis=0, prepend=0.0)


def main(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for W in WINDOWS:
        T = W - 1
        stat_rw = T * (window_ou(increments(1.0, W, n, rng))["b"] - 1.0)
        bar = float(np.quantile(stat_rw, 0.05))
        for phi in PHIS:
            b = window_ou(increments(phi, W, n, rng))["b"]
            stat = T * (b - 1.0)
            rows.append({"window": W, "phi": phi,
                         "half_life_days": np.log(2) / -np.log(phi) if phi < 1 else np.inf,
                         "mean_T_bias": stat.mean(), "mean_phi_hat": b.mean(),
                         "bar_5pct": bar, "phi_hat_bar": 1 + bar / T, "reject_rate": (stat < bar).mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    df = main(ap.parse_args().n)
    df.to_csv(OUT, index=False, float_format="%.4f")
    print(df.to_string(index=False))
