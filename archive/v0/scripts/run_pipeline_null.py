"""Null for the variance ratios that includes the residual construction itself.

Shuffle the dates of the raw return panel (all stocks together: cross-sectional
correlation kept, time dependence destroyed), rebuild the rolling PCA residuals
with the same settings, and compute the pooled VR curve. Any VR below 1 here is
created by the pipeline, not by the market. Writes outputs/reversion_pipeline_null.csv.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ou_judge.config import CFG, OUT_DIR
from ou_judge.data import load_prices, load_rf, simple_returns
from ou_judge.residuals import rolling_pca_residuals
from ou_judge.reversion import variance_ratios, vol_standardize

QS = np.r_[1, 2, 3, 5, 10, 15, 20, 30, 40, 60]
N_REP = 20
t0 = time.time()
ret = simple_returns(load_prices(CFG))
rf = load_rf(ret.index)
rng = np.random.default_rng(0)
rows = []
for rep in range(N_REP):
    perm = rng.permutation(len(ret))
    r = pd.DataFrame(ret.values[perm], ret.index, ret.columns)
    f = pd.Series(rf.values[perm], rf.index)
    dY = rolling_pca_residuals(r, f, CFG.pca_window, CFG.k).dY.dropna(how="all").values
    for name, R in (("vol-standardized", vol_standardize(dY)[60:]), ("raw", dY[60:])):
        for q, v in zip(QS, variance_ratios(R, QS)):
            rows.append({"rep": rep, "returns": name, "q": q, "VR": v})
    print(f"rep {rep + 1}/{N_REP} {time.time() - t0:.0f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "reversion_pipeline_null.csv", index=False)
s = df.groupby(["returns", "q"])["VR"].agg(mean="mean", lo=lambda x: x.quantile(0.025), hi=lambda x: x.quantile(0.975))
pd.set_option("display.width", 200)
print(s.round(4).to_string())
