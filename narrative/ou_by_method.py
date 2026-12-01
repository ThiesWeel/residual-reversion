"""Is "OU worse than the null" a property of one residualization? Pooled OU skill, real against the
sign flip null, for every residualization with a cached panel.

Written by Claude. e8 subsample (1,600 stocks), eligible stock days, W = 60, H = 5, with and without
detrending, 3 sign flip draws. Methods: PCA with k = 6, 18 (chosen), 50 (the pipeline's cached
residuals) and the 60 day market beta residual (as in environment/e2_episodes.py). A sector
residualization has no cached panel and is not included.

  python narrative/ou_by_method.py
Writes results/narrative/ou_by_method.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from power_check import diagnostics
from residualization_consistency import market_residuals


def main():
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    cols = np.random.default_rng(1).choice(p["ret"].shape[1], 1600, replace=False)
    elig = p["eligible"].values[:, cols]
    x = p["ret"].values[:, cols] - p["rf"].values[:, None]
    mkt = (p["market"] - p["rf"]).values
    del p
    methods = {f"pca{k}": pd.read_pickle(OUT_DIR / f"residuals_daily_k{k}.pkl")["dY"].values[:, cols].astype(np.float64)
               for k in (6, 18, 50)}
    methods["market_beta_60d"] = np.where(elig, market_residuals(x, mkt), np.nan)
    rows = []
    for name, e in methods.items():
        for trend in ("none", "local"):
            kw = dict(w=60, h=5, L=126, trend=trend, carry=False, chunk=400)
            real = diagnostics(e, elig, **kw)["pooled"]
            nulls = [diagnostics(e * np.where(np.random.default_rng(50 + i).random(e.shape) < 0.5, -1.0, 1.0), elig, **kw)["pooled"]
                     for i in range(3)]
            rows.append({"method": name, "fit": "no detrending" if trend == "none" else "detrended (D1 c, D2 a)",
                         "real_pooled": real, "null_mean": np.mean(nulls), "null_min": np.min(nulls), "null_max": np.max(nulls),
                         "gap": real - np.mean(nulls)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE.parent / "results" / "narrative" / "ou_by_method.csv", index=False)


if __name__ == "__main__":
    main()
