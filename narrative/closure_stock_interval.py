"""Interval for the closure gap on the test period that also resamples stocks (audit item C1).

The published interval for OU's closure ranking, real minus null on the test period (+0.059, 90% interval +0.021 to
+0.094), resamples test months only, so it is conditional on the 110 test stocks. This script recomputes the gap from
the stored test windows (outputs/narrative/cnn_crsp/v2/explore/N126_H10_al_*.npz, part == "test") with three
bootstraps of 2,000 draws each:
  months            test months drawn with replacement (reproduces the published interval),
  stocks            stock ids drawn with replacement, the same draw for real and null windows,
  stocks and months both at once, each window weighted by how often its stock and its month were drawn.
The statistic is the Spearman correlation of OU's predicted closure with the realised closure, real minus null.

Decision rule, fixed before the run: if the stock interval or the two-way interval includes 0, the README says the
test-period gap is not distinguishable from 0 once the choice of stocks is allowed for.

  python narrative/closure_stock_interval.py
Writes results/narrative/closure_stock_interval.csv (aggregates only).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "outputs" / "narrative" / "cnn_crsp" / "v2" / "explore"
OUT = ROOT / "results" / "narrative" / "closure_stock_interval.csv"
B = 2000


def load(kind):
    d = np.load(SRC / f"N126_H10_al_{kind}.npz", allow_pickle=True)
    m = d["part"] == "test"
    month = pd.to_datetime(d["dscore"][m]).to_period("M").astype(str).to_numpy()
    return {"x": d["closure"][m], "y": d["y"][m], "sid": d["sid"][m], "month": month}


def wspearman(x, y, w):
    keep = w > 0
    x, y, w = x[keep], y[keep], w[keep].astype(float)
    rx, ry = rankdata(np.repeat(x, w.astype(int))), rankdata(np.repeat(y, w.astype(int)))
    return np.corrcoef(rx, ry)[0, 1]


def main(seed=0):
    rng = np.random.default_rng(seed)
    R, N = load("real"), load("sign_flip")
    point = wspearman(R["x"], R["y"], np.ones(len(R["x"]))) - wspearman(N["x"], N["y"], np.ones(len(N["x"])))
    stocks = np.union1d(R["sid"], N["sid"])
    months = np.union1d(R["month"], N["month"])
    res = {"months": [], "stocks": [], "stocks and months": []}
    for _ in range(B):
        ds = pd.Series(rng.choice(stocks, len(stocks))).value_counts()
        dm = pd.Series(rng.choice(months, len(months))).value_counts()
        for name in res:
            g = []
            for D in (R, N):
                ws = ds.reindex(D["sid"]).fillna(0).to_numpy() if "stocks" in name else np.ones(len(D["x"]))
                wm = dm.reindex(D["month"]).fillna(0).to_numpy() if "months" in name else np.ones(len(D["x"]))
                g.append(wspearman(D["x"], D["y"], ws * wm))
            res[name].append(g[0] - g[1])
    rows = [{"bootstrap": k, "gap": point, "lo90": np.nanpercentile(v, 5), "hi90": np.nanpercentile(v, 95),
             "share_below_0": float(np.mean(np.array(v) <= 0)), "draws": B,
             "test_stocks_real": len(np.unique(R["sid"])), "windows_real": len(R["x"]), "windows_null": len(N["x"])}
            for k, v in res.items()]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = main()
    df.to_csv(OUT, index=False, float_format="%.4f")
    print(df.to_string(index=False))
