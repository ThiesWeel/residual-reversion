"""Does the shape of the noise change the bias of the OU fit? (Simulation only, no CRSP.)

On random walks of 60 days, fitted with the package's OU fit (least squares with an intercept), this script reports
the mean of phi_hat, the mean of T (phi_hat - 1) with T = 59, and the share that passes Avellaneda and Lee's rule
(0 < phi_hat < 1 and a mean reversion time -1 / ln phi_hat under half the window), for daily moves that are
  gaussian   independent N(0, 1),
  t4         independent Student t with 4 degrees of freedom, scaled to unit variance (fat tails),
  garch_t4   GARCH(1,1) with t(4) shocks, omega 0.05, alpha 0.08, beta 0.90, after 250 burn-in days
             (fat tails and volatility clusters; illustrative parameters, not fitted),
the same three cases as narrative/df_ttest_size.py. phi_hat does not depend on the scale of the moves.

  python narrative/bias_noise_shape.py [--n 100000]
Writes results/narrative/bias_noise_shape.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]
from residual_reversion.dependence import window_ou  # noqa: E402

W = 60
OUT = ROOT / "results" / "narrative" / "bias_noise_shape.csv"


def moves(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Daily moves (W, n)."""
    if kind == "gaussian":
        return rng.standard_normal((W, n))
    z = rng.standard_t(4, (W + 250, n)) / np.sqrt(2.0)
    if kind == "t4":
        return z[:W]
    om, al, be = 0.05, 0.08, 0.90
    h = np.full(n, om / (1 - al - be))
    out = np.empty_like(z)
    for t in range(len(z)):
        out[t] = np.sqrt(h) * z[t]
        h = om + al * out[t] ** 2 + be * h
    return out[-W:]


def main(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for kind in ("gaussian", "t4", "garch_t4"):
        f = window_ou(moves(kind, n, rng))
        b = f["b"]
        rows.append({"moves": kind, "windows": n, "mean_phi_hat": b.mean(), "mean_T_bias": (W - 1) * (b.mean() - 1),
                     "share_admissible": f["admissible"].mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    df = main(ap.parse_args().n)
    df.to_csv(OUT, index=False, float_format="%.4f")
    print(df.to_string(index=False))
