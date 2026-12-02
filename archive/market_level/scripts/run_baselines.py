"""Step 8: predict next month's reversal strength from information at the month end, out of sample.

Runs only for levels whose ceiling interval (outputs/crsp/ceiling.csv) lies above zero.
Predictors, all known at the month end:
  market   last month's label and its 3- and 12-month means, market return and volatility over the
           last 21 days, VIX, residual dispersion, the top eigenvalue's share, the gap at k, k_rmt
  cluster  the same market predictors, plus the members' average stock label last month (clusters
           are refitted monthly, so a cluster has no label history of its own), size and cohesion
Models: training mean, persistence (last label, slope fitted on training), ridge, LightGBM.
Split by the month the label covers: train to 2014, validation 2015 to 2018, test from 2019.
Score: out-of-sample R^2 against the training mean, with 12-month block bootstrap intervals.
Writes outputs/crsp/baselines.csv and outputs/crsp/baseline_preds.parquet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from residual_reversion.clusters import monthly_clusters
from residual_reversion.config import OUT_DIR
from residual_reversion.data import load_vix
from residual_reversion.decorrelation import chosen_k
from residual_reversion.labels import mean_pairwise_corr
from residual_reversion.universe import load_panel

rng = np.random.default_rng(0)
ceiling = pd.read_csv(OUT_DIR / "ceiling.csv")
go = ceiling[(ceiling.label == "reversal strength") & (ceiling.R2_max_lo > 0)].level.tolist()
print("levels with a ceiling above zero:", go or "none", flush=True)
if not go:
    sys.exit("No level passed the ceiling test, so no model is fitted (docs/label_definitions.md).")

panel = load_panel()
K = chosen_k()
res = pd.read_pickle(OUT_DIR / f"residuals_daily_k{K}.pkl")
dY, spec = res["dY"], res["spectrum"]
dates = dY.index
month = dates.to_period("M")
mk = panel.market
vix = load_vix(dates).where(lambda s: s.index <= pd.Timestamp("2025-10-09"))

# month-end market state, indexed by the month the label covers (the next month)
last = pd.Series(np.arange(len(dates)), dates).groupby(month).max()
state = pd.DataFrame(index=last.index + 1)
state["mkt_ret21"] = [mk.iloc[max(0, i - 20):i + 1].add(1).prod() - 1 for i in last]
state["mkt_vol21"] = [mk.iloc[max(0, i - 20):i + 1].std() for i in last]
state["vix"] = vix.iloc[last.values].values
disp = dY.std(axis=1)
state["disp21"] = [disp.iloc[max(0, i - 20):i + 1].mean() for i in last]
state["lam1_share"] = (spec["lam1"] / spec["n_core"]).iloc[last.values].values
state["gap_k"] = (spec[f"lam{K}"] / spec[f"lam{K + 1}"]).iloc[last.values].values
state["k_rmt"] = spec["k_rmt"].iloc[last.values].values

market = pd.read_parquet(OUT_DIR / "labels_market.parquet").set_index("month")["label"]
stock = pd.read_parquet(OUT_DIR / "labels_stock.parquet")
for lag, name in ((1, "lab_last"), (3, "lab_mean3"), (12, "lab_mean12")):
    state[name] = market.shift(1).rolling(lag, min_periods=1).mean().reindex(state.index)


def split(m):
    return np.where(m <= pd.Period("2014-12", "M"), "train", np.where(m <= pd.Period("2018-12", "M"), "val", "test"))


def build(level):
    if level == "market":
        df = state.join(market.rename("label"), how="inner").reset_index(names="month")
        return df, list(state.columns)
    clusters = pd.read_parquet(OUT_DIR / "labels_cluster.parquet")
    lab = monthly_clusters(panel)
    x = panel.ret.values - panel.rf.values[:, None]
    first_day = pd.Series(np.arange(len(dates)), dates).groupby(month).min()
    prev = stock.assign(month=stock.month + 1).set_index(["month", "permno"])["label"]
    rows = []
    for m, t in first_day.items():
        if t < 252:
            continue
        for g in np.unique(lab[t][lab[t] >= 0]):
            cols = np.flatnonzero(lab[t] == g)
            permnos = dY.columns[cols]
            p = prev.reindex(pd.MultiIndex.from_product([[m], permnos])).dropna()
            rows.append({"month": m, "group": int(g), "members_lab_last": p.mean() if len(p) else np.nan,
                         "size": len(cols), "cohesion": mean_pairwise_corr(x[t - 252:t, cols])})
    feats = pd.DataFrame(rows).merge(clusters[["month", "group", "label"]], on=["month", "group"])
    df = feats.merge(state, left_on="month", right_index=True)
    return df, ["members_lab_last", "size", "cohesion"] + list(state.columns)


def r2(y, p, base):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - base) ** 2)


def boot_r2(df, col, base, n=2000):
    months = np.sort(df.month.unique())
    starts = np.arange(max(1, len(months) - 11))
    by = {m: g for m, g in df.groupby("month")}
    vals = []
    for _ in range(n):
        pick = np.concatenate([months[s:s + 12] for s in rng.choice(starts, max(1, len(months) // 12))])
        d = pd.concat([by[m] for m in pick])
        vals.append(r2(d.label.values, d[col].values, base))
    return np.percentile(vals, [2.5, 97.5])


rows, preds = [], []
for level in go:
    if level == "stock":
        print("stock level: skipped here; it needs per-stock predictors, see the notebook", flush=True)
        continue
    df, X = build(level)
    df["split"] = split(df.month)
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    tr = df.split == "train"
    base = df.loc[tr, "label"].mean()
    df["pred_mean"] = base
    lagcol = "lab_last" if level == "market" else "members_lab_last"
    ok = tr & df[lagcol].notna()
    slope = np.polyfit(df.loc[ok, lagcol], df.loc[ok, "label"], 1)
    df["pred_persistence"] = np.polyval(slope, df[lagcol].fillna(df.loc[tr, lagcol].mean()))
    Xf = df[X].fillna(df.loc[tr, X].median())
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30))).fit(Xf[tr], df.loc[tr, "label"])
    df["pred_ridge"] = ridge.predict(Xf)
    va = df.split == "val"
    gbm = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.01, num_leaves=4, min_child_samples=20,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
    gbm.fit(df.loc[tr, X], df.loc[tr, "label"], eval_set=[(df.loc[va, X], df.loc[va, "label"])],
            callbacks=[lgb.early_stopping(100, verbose=False)])
    df["pred_lgbm"] = gbm.predict(df[X])
    for sp in ("val", "test"):
        d = df[df.split == sp]
        for model in ("mean", "persistence", "ridge", "lgbm"):
            lo, hi = boot_r2(d, f"pred_{model}", base)
            rows.append({"level": level, "split": sp, "model": model, "n": len(d),
                         "r2": r2(d.label.values, d[f"pred_{model}"].values, base), "r2_lo": lo, "r2_hi": hi,
                         "corr": np.corrcoef(d.label, d[f"pred_{model}"])[0, 1] if model != "mean" else np.nan})
    preds.append(df.assign(level=level))
    print(pd.DataFrame(rows)[lambda r: r.level == level].round(4).to_string(index=False), flush=True)

pd.DataFrame(rows).to_csv(OUT_DIR / "baselines.csv", index=False)
if preds:
    pd.concat(preds).to_parquet(OUT_DIR / "baseline_preds.parquet")
