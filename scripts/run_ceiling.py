"""Step 7: how much of each label is predictable at all? (docs/label_definitions.md)

Primary label, three levels (market, cluster, stock):
  R2_max = 1 - mean noise variance / Var(label), noise from the label's own daily spread and,
  as a check, from labels on residuals whose dates are shuffled within each year.
  Persistence: correlation of a label with the same group's label one month and twelve months earlier.
Secondary label, cohesion loss of clusters, on the balanced 659-stock panel, against the same
quantity with dates shuffled over the whole sample (a fixed structure, so all change is mechanical).
Intervals: 2000 bootstrap draws of 12-month blocks.
Writes outputs/crsp/labels_*.parquet and outputs/crsp/ceiling.csv.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from residual_reversion.clusters import monthly_clusters
from residual_reversion.config import CFG, OUT_DIR
from residual_reversion.decorrelation import chosen_k
from residual_reversion.data import load_prices, simple_returns
from residual_reversion.labels import (cohesion_loss, monthly_group_labels, monthly_stock_labels,
                             r2_max, stock_reversal_terms)
from residual_reversion.universe import balanced_panel, load_panel

N_NULL = 20
t0 = time.time()
rng = np.random.default_rng(0)
panel = load_panel()
K = chosen_k()
dY = pd.read_pickle(OUT_DIR / f"residuals_daily_k{K}.pkl")["dY"]
dates, cols = dY.index, dY.columns
D, E = dY.values.astype(float), panel.eligible.values
first = dates.searchsorted(pd.Timestamp("2000-01-01"))
D, E, dates_s = D[first:], E[first:], dates[first:]
clusters = monthly_clusters(panel)[first:]
one = np.zeros(D.shape, dtype=np.int16)
print(f"inputs {time.time() - t0:.0f}s", flush=True)


def all_labels(D, E, dates):
    t_mkt = stock_reversal_terms(D, E, one)
    t_cl = stock_reversal_terms(D, E, clusters)
    return {"market": monthly_group_labels(t_mkt, one, dates),
            "cluster": monthly_group_labels(t_cl, clusters, dates),
            "stock": monthly_stock_labels(t_mkt, dates, cols)}


labels = all_labels(D, E, dates_s)
for level, df in labels.items():
    df.to_parquet(OUT_DIR / f"labels_{level}.parquet")
print(f"labels {time.time() - t0:.0f}s", flush=True)

years = dates_s.year.values
null_var = {lvl: [] for lvl in labels}
for rep in range(N_NULL):
    perm = np.concatenate([rng.permutation(np.flatnonzero(years == y)) for y in np.unique(years)])
    lab = all_labels(D[perm], E[perm], dates_s)          # clusters stay on the calendar: membership is monthly
    for lvl, df in lab.items():
        null_var[lvl].append(df["label"].var())
    print(f"null {rep + 1}/{N_NULL} {time.time() - t0:.0f}s", flush=True)


def block_boot(df, stat, n=2000, block=12):
    months = np.sort(df["month"].unique())
    by = {m: g for m, g in df.groupby("month")}
    starts = np.arange(len(months) - block + 1)
    vals = []
    for _ in range(n):
        pick = np.concatenate([months[s:s + block] for s in rng.choice(starts, len(months) // block)])
        vals.append(stat(pd.concat([by[m] for m in pick])))
    return np.percentile(vals, [2.5, 97.5])


def ceiling(df):
    return r2_max(df["label"], df["noise_var"])


def persistence(df, lag):
    key = "permno" if "permno" in df else "group"
    w = df.pivot_table(index="month", columns=key, values="label")
    a, b = w.values[lag:].ravel(), w.values[:-lag].ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


rows = []
for lvl, df in labels.items():
    lo, hi = block_boot(df, ceiling, n=500 if lvl == "stock" else 2000)
    rows.append({"label": "reversal strength", "level": lvl, "n": len(df), "mean": df.label.mean(),
                 "sd": df.label.std(), "R2_max": ceiling(df), "R2_max_lo": lo, "R2_max_hi": hi,
                 "R2_max_shuffle": 1.0 - np.mean(null_var[lvl]) / df.label.var(),
                 "persist_1m": persistence(df, 1), "persist_12m": persistence(df, 12)})
    print(rows[-1], flush=True)

# cohesion loss on the balanced panel, real and with a full date shuffle (fixed structure)
ret = simple_returns(load_prices(CFG))
bal = balanced_panel(ret, panel.rf.reindex(ret.index), panel.market.reindex(ret.index))
x = ret.values - bal.rf.values[:, None]
mk = bal.market.values - bal.rf.values
coh = cohesion_loss(x, mk, monthly_clusters(bal), ret.index)
coh.to_parquet(OUT_DIR / "labels_cohesion.parquet")
null_delta = []
for rep in range(5):
    perm = rng.permutation(len(ret))
    shuffled = balanced_panel(pd.DataFrame(ret.values[perm], ret.index, ret.columns), bal.rf, bal.market)
    shuffled.market = pd.Series(bal.market.values[perm], ret.index)
    xs, ms = shuffled.ret.values - bal.rf.values[:, None], shuffled.market.values - bal.rf.values
    null_delta.append(cohesion_loss(xs, ms, monthly_clusters(shuffled), ret.index)["delta"])
nd = pd.concat(null_delta)
coh["excess_delta"] = coh["delta"] - nd.mean()
by_month = coh.groupby("month")["excess_delta"].mean()
rows.append({"label": "cohesion loss", "level": "cluster", "n": len(coh), "mean": coh.delta.mean(),
             "sd": coh.delta.std(), "null_mean": nd.mean(), "null_sd": nd.std(),
             "R2_max": 1.0 - nd.var() / coh.delta.var(),
             "persist_1m": by_month.autocorr(1), "persist_12m": by_month.autocorr(12)})
print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT_DIR / "ceiling.csv", index=False)
print(f"done {time.time() - t0:.0f}s")
