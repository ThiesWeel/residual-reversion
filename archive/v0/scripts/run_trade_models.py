"""Bagged LightGBM on A&L trade events (entry |s| > 1.5, frozen exit |s| < 0.5, cap 60 days).

Residual index: Jensen-corrected (no volatility drag). Targets on the frozen exit:
  bigloss  trade return (vol units) below the training 20% quantile   (classifier, score = -p)
  ret      trade return in units of daily residual vol                 (Huber regression)
  win      trade return > 0                                            (classifier)
Evaluation keeps the best two thirds of test trades by score and compares their mean
return with the dropped third, with month-block bootstrap intervals.
Writes outputs/trade_models.csv and outputs/trade_preds.parquet.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ou_judge.config import CFG, OUT_DIR
from ou_judge.data import load_ohlcv, load_vix
from ou_judge.dataset import build_residuals
from ou_judge.trade_features import GROUPS, entry_features
from ou_judge.trades import assign_split, build_trades, jensen_corrected, month_block_bootstrap

W, ENTRY, EXIT, CAP = 60, 1.5, 0.5, 60
N_BAGS = 25
PARAMS = dict(n_estimators=2000, learning_rate=0.02, num_leaves=7, min_child_samples=40,
              colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=-1)
t0 = time.time()

res = build_residuals(CFG)
Yc = jensen_corrected(res)
tr = build_trades(Yc, W=W, entry=ENTRY, exit=EXIT, cap=CAP)
tr["split"] = assign_split(tr, CFG.train_end, CFG.val_end)
tr = tr[tr["split"] != "embargo"].reset_index(drop=True)
ohlcv = load_ohlcv(list(Yc.columns), Yc.index)
vix = load_vix(Yc.index)
F = entry_features(tr, Yc, res, ohlcv, vix, W, CFG)
print(f"{len(tr):,} trades, features {F.shape[1]}, built in {time.time() - t0:.0f}s", flush=True)

thr = tr.loc[tr["split"] == "train", "ret_vol_frozen"].quantile(0.2)
tr["bigloss"] = (tr["ret_vol_frozen"] < thr).astype(int)
tr["win"] = tr["win_frozen"]
tr["ret"] = tr["ret_vol_frozen"]
TRAIN, VAL, TEST = (tr["split"] == s for s in ("train", "val", "test"))

# base rates per split
for sp in ("train", "val", "test"):
    d = tr[tr["split"] == sp]
    print(f"{sp}: n={len(d)} hit={d.win.mean():.3f} mean bp={1e4 * d.ret_frozen.mean():.1f} "
          f"bigloss={d.bigloss.mean():.3f} long bp={1e4 * d[d.side > 0].ret_frozen.mean():.1f} "
          f"short bp={1e4 * d[d.side < 0].ret_frozen.mean():.1f}", flush=True)


def fit_bagged(cols, task, seed=0):
    rng = np.random.default_rng(seed)
    Xtr, Xva = F.loc[TRAIN, cols], F.loc[VAL, cols]
    ytr, yva = tr.loc[TRAIN, task].values, tr.loc[VAL, task].values
    preds_va, preds_te = [], []
    for b in range(N_BAGS):
        idx = rng.integers(0, len(Xtr), len(Xtr))
        if task == "ret":
            m = lgb.LGBMRegressor(objective="huber", alpha=1.0, random_state=seed + b, **PARAMS)
        else:
            m = lgb.LGBMClassifier(objective="binary", random_state=seed + b, **PARAMS)
        m.fit(Xtr.iloc[idx], ytr[idx], eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
        pv = m.predict(Xva) if task == "ret" else m.predict_proba(Xva)[:, 1]
        pt = m.predict(F.loc[TEST, cols]) if task == "ret" else m.predict_proba(F.loc[TEST, cols])[:, 1]
        preds_va.append(pv); preds_te.append(pt)
    sign = -1 if task == "bigloss" else 1        # higher score = better trade
    return sign * np.mean(preds_va, 0), sign * np.mean(preds_te, 0)


def evaluate(d, score):
    d = d.assign(score=score)
    q = d["score"].rank(pct=True, method="first")
    keep, drop = d[q > 1 / 3], d[q <= 1 / 3]
    diff = lambda x: 1e4 * (x.loc[x["score"].rank(pct=True, method="first") > 1 / 3, "ret_frozen"].mean()
                            - x["ret_frozen"].mean())
    lo, hi = month_block_bootstrap(d, diff, n_boot=500)
    return {"auc_win": roc_auc_score(d["win"], d["score"]), "auc_bigloss": roc_auc_score(d["bigloss"], -d["score"]),
            "ic_ret": d["score"].rank().corr(d["ret"].rank()),
            "bp_all": 1e4 * d["ret_frozen"].mean(), "bp_keep": 1e4 * keep["ret_frozen"].mean(),
            "bp_drop": 1e4 * drop["ret_frozen"].mean(), "keep_minus_all": 1e4 * (keep["ret_frozen"].mean() - d["ret_frozen"].mean()),
            "ci_lo": lo, "ci_hi": hi, "hit_keep": keep["win"].mean(), "hit_drop": drop["win"].mean()}


sets = {"main (S1+S2+S5)": GROUPS["S1"] + GROUPS["S2"] + GROUPS["S5"],
        "only S1": GROUPS["S1"], "only S2": GROUPS["S2"], "only S5": GROUPS["S5"],
        "main + S3": GROUPS["S1"] + GROUPS["S2"] + GROUPS["S5"] + GROUPS["S3"],
        "main + S3 + S4": sum(GROUPS.values(), [])}
rows, preds = [], tr.loc[TEST, ["ticker", "date", "side", "ret_frozen", "ret", "win", "bigloss"]].copy()
for task in ("bigloss", "ret", "win"):
    for name, cols in sets.items():
        sv, st = fit_bagged(cols, task)
        for split, mask, sc in (("val", VAL, sv), ("test", TEST, st)):
            rows.append({"task": task, "features": name, "split": split, **evaluate(tr[mask], sc)})
        if name == "main (S1+S2+S5)":
            preds[f"score_{task}"] = st
        print(f"{task:8s} {name:18s} done {time.time() - t0:.0f}s", flush=True)

out = pd.DataFrame(rows)
out.to_csv(OUT_DIR / "trade_models.csv", index=False)
preds.to_parquet(OUT_DIR / "trade_preds.parquet", index=False)
F.assign(**tr[["ticker", "date", "split", "ret_frozen", "ret", "win", "bigloss"]]).to_parquet(OUT_DIR / "trade_features.parquet")
pd.set_option("display.width", 250)
print(out[out.split == "test"].round(3).to_string(index=False))
print(out[out.split == "val"].round(3).to_string(index=False))
