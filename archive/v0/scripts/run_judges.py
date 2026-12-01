"""Fit the judge ladder, ablations and significance checks for every (W, h).

Writes to outputs/:
  results_v0.csv         metrics per (W, h, model, features, task, split)
  significance_v0.csv    Newey-West t of daily IC, block-bootstrap model comparisons
  preds_W{W}_h{h}.parquet  test-set scores of the main models (for the notebook)
  models/lgbm_{task}_W{W}_h{h}.pkl  main LightGBM judges
"""
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from ou_judge.config import CFG, OUT_DIR
from ou_judge.dataset import load_table
from ou_judge.features import feature_groups
from ou_judge.judges import (TASKS, add_labels, block_bootstrap_diff, daily_ic, evaluate,
                             fit_lgb, fit_linear, newey_west_t, predict)

G = feature_groups(CFG)
MAIN = ["G1", "G2", "G4", "G5"]
(OUT_DIR / "models").mkdir(parents=True, exist_ok=True)


def cols(groups):
    return [c for g in groups for c in G[g]]


rows, sig = [], []
for W in CFG.windows:
    for h in CFG.horizons:
        t0 = time.time()
        df = load_table(W, h)
        # b_hat outside (0, 1): no OU exists and J = 0 by the RW fallback. That is not a
        # judgement, so these rows are excluded; their share is reported separately.
        print(f"W={W} h={h} invalid share {df['J_invalid'].mean():.3f}", flush=True)
        df = df[(df["J_invalid"] == 0) & (df["split"] != "embargo")]
        df = add_labels(df, df[df["split"] == "train"])
        tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
        tag = dict(W=W, h=h)
        preds = te[["date", "ticker", "J_per_day", "y_bin", "y_tail"]].copy()

        def record(model_name, feats_name, task, val_score, test_score):
            for split, d, sc in (("val", va, val_score), ("test", te, test_score)):
                rows.append({**tag, "model": model_name, "features": feats_name, "task": task,
                             "split": split, **evaluate(d, sc)})

        # rule baselines (higher = better for OU)
        for name, col in (("persistence", "J_last"), ("in_window_admissibility", "rel_dmae"),
                          ("delta_bic", "delta_bic")):
            record(name, col, "-", va[col].values, te[col].values)
            preds[name] = te[col].values

        feats = cols(MAIN)
        for task in TASKS:
            m = fit_linear(tr, feats, task)
            record("linear", "main", task, predict(m, va, feats, task), predict(m, te, feats, task))
            preds[f"linear_{task}"] = predict(m, te, feats, task)
            m = fit_lgb(tr, va, feats, task)
            record("lgbm", "main", task, predict(m, va, feats, task), predict(m, te, feats, task))
            preds[f"lgbm_{task}"] = predict(m, te, feats, task)
            with open(OUT_DIR / "models" / f"lgbm_{task}_W{W}_h{h}.pkl", "wb") as f:
                pickle.dump({"model": m, "features": feats}, f)

        # information-landscape ablations (LightGBM classifiers)
        variants = {f"drop_{g}": [x for x in MAIN if x != g] for g in MAIN}
        variants.update({f"only_{g}": [g] for g in MAIN})
        variants["main_plus_G3"] = MAIN + ["G3"]
        for name, groups in variants.items():
            f = cols(groups)
            for task in ("clf", "tail"):
                m = fit_lgb(tr, va, f, task)
                record("lgbm", name, task, predict(m, va, f, task), predict(m, te, f, task))
        preds.to_parquet(OUT_DIR / f"preds_W{W}_h{h}.parquet", index=False)

        # significance: overlapping windows make neighbouring dates dependent, so the
        # daily IC uses Newey-West with lag W and comparisons use date-block bootstraps.
        for model in ("lgbm_clf", "lgbm_tail", "lgbm_huber", "linear_clf", "persistence"):
            ic = daily_ic(te, preds[model].values)
            sig.append({**tag, "test": "daily_ic", "model": model, "value": ic.mean(),
                        "nw_t_lag_h": newey_west_t(ic, h), "nw_t_lag_W": newey_west_t(ic, W)})
        for a, b, metric in (("lgbm_clf", "linear_clf", "auc"), ("lgbm_clf", "persistence", "auc"),
                             ("lgbm_tail", "linear_tail", "auc_tail"),
                             ("lgbm_tail", "persistence", "auc_tail"),
                             ("lgbm_clf", "persistence", "ic")):
            res = block_bootstrap_diff(te, preds[a].values, preds[b].values, metric, block=W,
                                       n_boot=200 if metric == "ic" else 300)
            sig.append({**tag, "test": f"boot_{metric}", "model": f"{a} - {b}", **res})
        print(f"W={W} h={h} done in {time.time() - t0:.0f}s", flush=True)

res = pd.DataFrame(rows)
res.to_csv(OUT_DIR / "results_v0.csv", index=False)
pd.DataFrame(sig).to_csv(OUT_DIR / "significance_v0.csv", index=False)
pd.set_option("display.width", 250)
show = ["W", "h", "model", "features", "task", "ic_daily", "auc", "auc_tail", "J_top10", "J_bot10"]
print(res[(res["split"] == "test") & (res["features"] != "main") | (res["features"] == "main") & (res["split"] == "test")][show].round(4).to_string())
print(pd.DataFrame(sig).round(4).to_string())
