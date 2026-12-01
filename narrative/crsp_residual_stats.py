"""Aggregate statistics of the CRSP residuals, so public notebooks can show synthetic series that look
like them (written by Claude). Only cross sectional quantiles are written, no per stock values.
  python narrative/crsp_residual_stats.py   ->  results/narrative/crsp_residual_stats.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

ROOT = Path(__file__).resolve().parents[1]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from residual_reversion.config import OUT_DIR
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    cols = np.random.default_rng(1).choice(dY.shape[1], 1600, replace=False)
    x = dY.iloc[:, cols]
    x = x.loc[:, x.notna().sum() > 500]
    sd = x.std()
    ku = x.apply(lambda c: kurtosis(c.dropna()))
    ac = x.apply(lambda c: c.dropna().autocorr(1))
    rows = []
    for name, v in (("daily_sd", sd), ("excess_kurtosis", ku), ("lag1_autocorr", ac)):
        rows.append({"stat": name, "stocks": int(v.notna().sum()), **{f"q{q}": float(v.quantile(q / 100)) for q in (10, 25, 50, 75, 90)}})
    out = ROOT / "results" / "narrative" / "crsp_residual_stats.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
