"""Walk-forward test of trade selection: yearly retrained LightGBM ensemble vs simple rules.

For each test year Y (2010..2024):
  train  trades that closed before Y-1
  val    trades entered in Y-1 and closed before Y (early stopping, and the keep cutoff)
  test   trades entered in Y
All thresholds come from train/val data only: the large-loss quantile from train, the
rule feature quantiles from train, the "keep best two thirds" cutoff from val scores.

Selectors (higher score = better trade):
  lgbm_bigloss / lgbm_ret / lgbm_win   bagged LightGBM per target
  ensemble                             mean of the three, each as a percentile of its val scores
  rule_hl, rule_hurst, rule_creep      drop the worst third on one feature (train quantile)
  rule_points                          sum of four train-percentile points (fast half-life,
                                       low Hurst, sharp divergence, moderate |s|)
Writes outputs/walkforward_trades.parquet and prints pooled and per-year results.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd

from ou_judge.config import OUT_DIR
from ou_judge.trade_features import GROUPS
from ou_judge.trade_pipeline import trade_table
from ou_judge.trades import month_block_bootstrap

N_BAGS = 15
PARAMS = dict(n_estimators=2000, learning_rate=0.02, num_leaves=7, min_child_samples=40,
              colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=-1)
FEATURE_SETS = {"main": GROUPS["S1"] + GROUPS["S2"] + GROUPS["S5"],
                "main+S3": GROUPS["S1"] + GROUPS["S2"] + GROUPS["S5"] + GROUPS["S3"]}
# rule features: sign = +1 if higher is better for the trade, -1 if lower is better
RULES = {"rule_hl": ("hl_over_W", -1), "rule_hurst": ("hurst", -1), "rule_creep": ("rev_mom3", -1)}
POINTS = [("hl_over_W", -1), ("hurst", -1), ("rev_mom3", -1), ("abs_s", -1)]

t0 = time.time()
tr, F = trade_table()
print(f"{len(tr):,} trades, {time.time() - t0:.0f}s", flush=True)
entry_year = tr["date"].dt.year
exit_dt = tr["exit_date_frozen"]


def ecdf(train_vals, x):
    v = np.sort(train_vals[np.isfinite(train_vals)])
    return np.searchsorted(v, x, side="right") / max(len(v), 1)


def bagged(cols, task, Xtr, ytr, Xva, yva, Xte, seed):
    rng = np.random.default_rng(seed)
    pv, pt = [], []
    for b in range(N_BAGS):
        idx = rng.integers(0, len(Xtr), len(Xtr))
        if task == "ret":
            m = lgb.LGBMRegressor(objective="huber", alpha=1.0, random_state=seed + b, **PARAMS)
        else:
            m = lgb.LGBMClassifier(objective="binary", random_state=seed + b, **PARAMS)
        m.fit(Xtr.iloc[idx], ytr[idx], eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
        f = (lambda X: m.predict(X)) if task == "ret" else (lambda X: m.predict_proba(X)[:, 1])
        pv.append(f(Xva)); pt.append(f(Xte))
    s = -1 if task == "bigloss" else 1
    return s * np.mean(pv, 0), s * np.mean(pt, 0)


out = []
for Y in range(2010, 2025):
    start, prev = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y - 1}-01-01")
    TR = (exit_dt < prev).values
    VA = ((tr["date"] >= prev) & (exit_dt < start)).values
    TE = (entry_year == Y).values
    d = tr[TR | VA | TE].copy()
    thr = tr.loc[TR, "ret"].quantile(0.2)
    y_big = (tr["ret"] < thr).astype(int).values
    test = tr.loc[TE, ["ticker", "date", "side", "ret_frozen", "ret", "win"]].copy()
    test["year"] = Y
    test["bigloss"] = y_big[TE]
    keep = {}
    for fs, cols in FEATURE_SETS.items():
        ranks_va, ranks_te = [], []
        for task in ("bigloss", "ret", "win"):
            ytr = {"bigloss": y_big[TR], "ret": tr.loc[TR, "ret"].values, "win": tr.loc[TR, "win"].values}[task]
            yva = {"bigloss": y_big[VA], "ret": tr.loc[VA, "ret"].values, "win": tr.loc[VA, "win"].values}[task]
            sv, st = bagged(cols, task, F.loc[TR, cols], ytr, F.loc[VA, cols], yva, F.loc[TE, cols], seed=Y)
            name = f"lgbm_{task}[{fs}]"
            test[name] = st
            keep[name] = st > np.quantile(sv, 1 / 3)
            ranks_va.append(ecdf(sv, sv)); ranks_te.append(ecdf(sv, st))
        ev, et = np.mean(ranks_va, 0), np.mean(ranks_te, 0)
        test[f"ensemble[{fs}]"] = et
        keep[f"ensemble[{fs}]"] = et > np.quantile(ev, 1 / 3)
    for name, (c, sgn) in RULES.items():
        p = ecdf(F.loc[TR, c].values, F.loc[TE, c].values)
        sc = p if sgn > 0 else 1 - p
        test[name] = sc
        keep[name] = sc > 1 / 3
    pts_tr = sum((ecdf(F.loc[TR, c].values, F.loc[TR, c].values) if s > 0 else 1 - ecdf(F.loc[TR, c].values, F.loc[TR, c].values)) for c, s in POINTS)
    pts_te = sum((ecdf(F.loc[TR, c].values, F.loc[TE, c].values) if s > 0 else 1 - ecdf(F.loc[TR, c].values, F.loc[TE, c].values)) for c, s in POINTS)
    test["rule_points"] = pts_te
    keep["rule_points"] = pts_te > np.quantile(pts_tr, 1 / 3)
    for k, v in keep.items():
        test[f"keep::{k}"] = v
    out.append(test)
    print(f"{Y}: train {TR.sum()}, val {VA.sum()}, test {TE.sum()}  ({time.time() - t0:.0f}s)", flush=True)

R = pd.concat(out, ignore_index=True)
R.to_parquet(OUT_DIR / "walkforward_trades.parquet", index=False)

selectors = [c.split("::")[1] for c in R.columns if c.startswith("keep::")]
rows = []
for s in selectors:
    k = R[f"keep::{s}"]
    diff = lambda x, s=s: 1e4 * (x.loc[x[f"keep::{s}"], "ret_frozen"].mean() - x["ret_frozen"].mean())
    lo, hi = month_block_bootstrap(R, diff, n_boot=500)
    yearly = R.groupby("year").apply(lambda x: 1e4 * (x.loc[x[f"keep::{s}"], "ret_frozen"].mean() - x["ret_frozen"].mean()), include_groups=False)
    rows.append({"selector": s, "kept share": k.mean(), "bp all": 1e4 * R["ret_frozen"].mean(),
                 "bp kept": 1e4 * R.loc[k, "ret_frozen"].mean(), "bp dropped": 1e4 * R.loc[~k, "ret_frozen"].mean(),
                 "kept - all": 1e4 * (R.loc[k, "ret_frozen"].mean() - R["ret_frozen"].mean()),
                 "ci_lo": lo, "ci_hi": hi, "years better": (yearly > 0).mean(), "hit kept": R.loc[k, "win"].mean()})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(3).to_string(index=False))
per_year = R.groupby("year").apply(lambda x: pd.Series(
    {"n": len(x), "bp all": 1e4 * x["ret_frozen"].mean(),
     **{f"{s} kept": 1e4 * x.loc[x[f"keep::{s}"], "ret_frozen"].mean() for s in ["ensemble[main]", "ensemble[main+S3]", "rule_points", "rule_hl"]}}),
    include_groups=False)
print(per_year.round(1).to_string())
