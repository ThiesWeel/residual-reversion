"""Placebo check for the prediction step: refit the models on labels with the months shuffled.

Uses the features and labels saved by run_baselines.py (outputs/crsp/baseline_preds.parquet), so
it needs no CRSP access. Each repetition permutes the label column across months (at cluster
level, whole months are permuted so the groups of a month stay together), then refits ridge and
LightGBM exactly as run_baselines.py does and scores them on the test split against the training
mean. If the pipeline does not leak, the placebo test R^2 is at or below zero, and the real R^2
sits in the upper tail of the placebo distribution.
Writes outputs/crsp/placebo.csv: one row per level and model, with the real test R^2, the placebo
mean, 5% and 95% quantiles, and the share of placebo runs at or above the real value.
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

from residual_reversion.config import OUT_DIR

REPS = {"market": 200, "cluster": 40}
STATE = ["mkt_ret21", "mkt_vol21", "vix", "disp21", "lam1_share", "gap_k", "k_rmt",
         "lab_last", "lab_mean3", "lab_mean12"]
FEATURES = {"market": STATE, "cluster": ["members_lab_last", "size", "cohesion"] + STATE}
rng = np.random.default_rng(0)


def r2(y, p, base):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - base) ** 2)


def fit_score(df, X):
    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    base = df.loc[tr, "label"].mean()
    Xf = df[X].fillna(df.loc[tr, X].median())
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30))).fit(Xf[tr], df.loc[tr, "label"])
    gbm = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.01, num_leaves=4, min_child_samples=20,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
    gbm.fit(df.loc[tr, X], df.loc[tr, "label"], eval_set=[(df.loc[va, X], df.loc[va, "label"])],
            callbacks=[lgb.early_stopping(100, verbose=False)])
    y = df.loc[te, "label"].values
    return {"ridge": r2(y, ridge.predict(Xf[te]), base), "lgbm": r2(y, gbm.predict(df.loc[te, X]), base)}


def shuffle_months(df):
    """Give each month the labels of another month (same number of groups at market level)."""
    if df.groupby("month").size().max() == 1:
        return df.assign(label=rng.permutation(df.label.values))
    months = df.month.unique()
    mapping = dict(zip(months, rng.permutation(months)))
    by_month = {m: g.label.values for m, g in df.groupby("month")}
    lab = [rng.choice(by_month[mapping[m]], size=len(g), replace=len(by_month[mapping[m]]) < len(g))
           for m, g in df.groupby("month", sort=False)]
    out = pd.concat([g for _, g in df.groupby("month", sort=False)])
    return out.assign(label=np.concatenate(lab))


preds = pd.read_parquet(OUT_DIR / "baseline_preds.parquet")
rows = []
for level, X in FEATURES.items():
    df = preds[preds.level == level].reset_index(drop=True)
    if df.empty:
        continue
    real = fit_score(df, X)
    null = pd.DataFrame([fit_score(shuffle_months(df), X) for _ in range(REPS[level])])
    for model in ("ridge", "lgbm"):
        z = null[model]
        rows.append({"level": level, "model": model, "reps": len(z), "r2_real": real[model],
                     "placebo_mean": z.mean(), "placebo_q05": z.quantile(0.05), "placebo_q95": z.quantile(0.95),
                     "share_at_or_above_real": float((z >= real[model]).mean())})
    print(pd.DataFrame(rows)[lambda r: r.level == level].round(4).to_string(index=False), flush=True)

pd.DataFrame(rows).to_csv(OUT_DIR / "placebo.csv", index=False)
