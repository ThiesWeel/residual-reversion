"""Step 5: within-group 5-day reversal (Cartea, Cucuringu and Jin 2023), with and without costs.

Paper settings: w = 5, hold 3 days, p = 0, stop-win 5%, 2000 to 2022, top 25% by market cap.
Groupings: one group (no clusters), FF12 industries, RMT correlation clusters (monthly).
Signals: raw returns as in the paper, and the PCA residuals of step 4.
Reproduction target from the paper's Table 1: FF12 10.13% a year, Sharpe 1.08, Sortino 1.90 (no costs).
Writes outputs/crsp/reversal_summary.csv and outputs/crsp/reversal_daily.parquet.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from residual_reversion.clusters import monthly_clusters
from residual_reversion.config import OUT_DIR
from residual_reversion.decorrelation import chosen_k
from residual_reversion.reversal import backtest, summarize
from residual_reversion.universe import load_panel

PERIODS = {"2000-2022": ("2000-01-01", "2022-12-31"), "2000-2007": ("2000-01-01", "2007-12-31"),
           "2008-2012": ("2008-01-01", "2012-12-31"), "2013-2019": ("2013-01-01", "2019-12-31"),
           "2020-2025": ("2020-01-01", "2025-12-31")}
t0 = time.time()
panel = load_panel()
K = chosen_k()
dY = pd.read_pickle(OUT_DIR / f"residuals_daily_k{K}.pkl")["dY"].values.astype(float)
R = panel.ret.values
elig = panel.eligible.values
dates = panel.ret.index
groups = {"one group": np.zeros(R.shape, dtype=np.int16), "FF12": panel.industry.astype(np.int16),
          "RMT clusters": monthly_clusters(panel)}
print(f"clusters done {time.time() - t0:.0f}s", flush=True)

runs = []
for gname, G in groups.items():
    for signal, S in (("raw", R), (f"PCA residual k={K}", dY)):
        for stop in (0.05, None):
            if signal != "raw" and stop is None:
                continue
            runs.append((gname, signal, stop, G, S))

rows, daily = [], {}
for gname, signal, stop, G, S in runs:
    bt = backtest(S, R, elig, G, dates, w=5, hold=3, p=0.0, stop_win=stop, cost_bp=5.0,
                  start="2000-01-01", end="2025-12-31")
    name = f"{gname} | {signal} | stop-win {'5%' if stop else 'off'}"
    daily[name] = bt
    for period, (a, b) in PERIODS.items():
        d = bt.loc[a:b]
        for costs, col in (("0 bp", "gross"), ("5 bp", "net")):
            rows.append({"grouping": gname, "signal": signal, "stop_win": stop is not None, "period": period,
                         "costs": costs, **summarize(d[col]), "turnover_per_year": 252 * d.turnover.mean(),
                         "positions": d.positions.mean()})
    print(f"{name}: {time.time() - t0:.0f}s", flush=True)

summary = pd.DataFrame(rows)
summary.to_csv(OUT_DIR / "reversal_summary.csv", index=False)
pd.concat({k: v for k, v in daily.items()}, names=["run"]).to_parquet(OUT_DIR / "reversal_daily.parquet")
pd.set_option("display.width", 250)
print(summary[summary.period == "2000-2022"].round(3).to_string(index=False))
