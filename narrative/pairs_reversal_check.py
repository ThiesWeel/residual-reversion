"""Did the pairs ML layer learn more than a one day reversal?

Written by Claude. The layer it checks is yours: Cointegration-Algorithm/scripts/run_models_all_pairs.py
(April 2026), walk-forward LightGBM and logistic regression on the direction of the next day's
spread return, 16 pairs, training windows of 252 and 504 days, 21 day test folds.

This script rebuilds the layer's target on exactly its test folds (the fold dates are read from its
own per fold result files, results/wf_<pair>_<window>d_20260410_2113.csv) and scores two one line
baselines that need no training:
  reversal_1d   tomorrow's spread move is the opposite of today's: score = -spread_ret_t
  zscore_60     the classic OU signal: score = -(spread_t - mean_60) / sd_60
The spread is the layer's own: log_a - beta_t log_b with beta_t the 252 day rolling OLS hedge ratio
(rolling_ols_beta, copied from run_models_all_pairs.py), from the same local DuckDB pair tables.
Prices stay local; only AUCs per pair are written.

What the check found, and therefore also computed: the layer's target is spread.diff() with the
hedge ratio of each day, so it contains the daily change of the rolling hedge ratio times the log
price, -(beta_t - beta_{t-1}) log_b_t. That term is smooth, so the target is strongly autocorrelated at
lag one. The script therefore also reports
  momentum_1d   the opposite baseline on the layer's own target: score = +spread_ret_t (AUC = 1 - reversal)
  hedged        the tradable return with the hedge ratio fixed over the day,
                hedged_ret_{t+1} = (log_a_{t+1} - log_a_t) - beta_t (log_b_{t+1} - log_b_t),
                with the reversal baseline on its direction (the one day reversal in closing prices
                that the check was meant to test)
  fixed1        the spread log_a - log_b (hedge ratio 1), as in your q_t and meta-gate experiment
                (scripts/qt_feature_set_experiment.py), with the reversal baseline on its direction
  beta_share    the share of the variance of the layer's target that the hedge ratio change explains

Note on the layer: its LightGBM models use the test fold as the early stopping set
(eval_set=[(X_te, y_te)]), which can only raise their test AUC. The logistic regression does not.

  python narrative/pairs_reversal_check.py
Writes results/narrative/pairs_reversal_check.csv (per pair and window) and prints the totals.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
COINT = HERE.parents[1] / "Cointegration-Algorithm"
DB = COINT / "duckdb_database" / "market_data.ddb"
RESULTS = COINT / "results"
RUN_TAG = "20260410_2113"
OUT = HERE.parent / "results" / "narrative"
EPS = 1e-8
PAIRS = ["EQR_ESS", "CPT_MAA", "AVB_ESS", "ESS_MAA", "EQR_MAA", "KO_PEP", "CL_KMB", "HSY_MDLZ",
         "GIS_K", "DUK_SO", "AEP_NEE", "NEE_SO", "FRT_KIM", "KIM_REG", "MCD_YUM", "COP_DVN"]


def rolling_ols_beta(log_a, log_b, w=252):          # as in run_models_all_pairs.py
    cov = log_a.rolling(w, min_periods=100).cov(log_b)
    var = log_b.rolling(w, min_periods=100).var()
    return cov / (var + EPS)


def pair_frame(con, pair: str) -> pd.DataFrame:
    ta, tb = pair.split("_")
    df = con.execute(f"SELECT Date, Close_{ta}, Close_{tb} FROM pp_cointegrated_{pair}_2006_2024 ORDER BY Date").fetchdf()
    df = df.set_index(pd.to_datetime(df.Date)).drop(columns="Date")
    la, lb = df[f"Close_{ta}"], df[f"Close_{tb}"]            # already log prices
    beta = rolling_ols_beta(la, lb)
    spread = la - beta * lb
    f = pd.DataFrame({"spread_ret": spread.diff()})
    f["hedged_ret"] = la.diff() - beta.shift(1) * lb.diff()            # return of yesterday's hedge
    f["beta_term"] = f.spread_ret - f.hedged_ret                        # -(beta_t - beta_{t-1}) log_b_t
    f["fixed1_ret"] = (la - lb).diff()
    f["z60"] = (spread - spread.rolling(60).mean()) / (spread.rolling(60).std() + EPS)
    f["target_ret"] = f.spread_ret.shift(-1)
    f["target_dir"] = (f.target_ret > 0).astype(float)
    f["hedged_next"] = f.hedged_ret.shift(-1)
    f["hedged_dir"] = (f.hedged_next > 0).astype(float)
    f["beta_next"] = f.beta_term.shift(-1)
    f["fixed1_dir"] = (f.fixed1_ret.shift(-1) > 0).astype(float)
    return f.dropna()


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def check_pair(f: pd.DataFrame, folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, days = [], []
    for r in folds.itertuples():
        te = f.loc[str(r.test_start):str(r.test_end)]
        if te.target_dir.nunique() < 2:
            continue
        rows.append({"fold": r.fold, "n_days": len(te), "lgb_all_auc": r.lgb_all_auc, "lr_all_auc": r.lr_all_auc,
                     "lgb_endo_auc": r.lgb_endo_auc,
                     "reversal_1d_auc": auc(te.target_dir, -te.spread_ret), "zscore_60_auc": auc(te.target_dir, -te.z60),
                     "momentum_1d_auc": auc(te.target_dir, te.spread_ret),
                     "hedged_reversal_1d_auc": auc(te.hedged_dir, -te.hedged_ret),
                     "fixed1_reversal_1d_auc": auc(te.fixed1_dir, -te.fixed1_ret)})
        days.append(te.assign(fold=r.fold))
    return pd.DataFrame(rows), pd.concat(days)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)
    out = []
    for pair in PAIRS:
        f = pair_frame(con, pair)
        for w in (252, 504):
            folds = pd.read_csv(RESULTS / f"wf_{pair}_{w}d_{RUN_TAG}.csv")
            fd, days = check_pair(f, folds)
            out.append({"pair": pair, "train_size": w, "n_folds": len(fd),
                        "share_folds_21_days": float((fd.n_days == 21).mean()),
                        **{k: fd[k].mean() for k in ("lgb_all_auc", "lgb_endo_auc", "lr_all_auc",
                                                      "reversal_1d_auc", "momentum_1d_auc", "zscore_60_auc",
                                                      "hedged_reversal_1d_auc", "fixed1_reversal_1d_auc")},
                        "share_folds_momentum_ge_lgb": float((fd.momentum_1d_auc >= fd.lgb_all_auc).mean()),
                        "share_folds_reversal_ge_lgb": float((fd.reversal_1d_auc >= fd.lgb_all_auc).mean()),
                        "corr_fold_auc_reversal_lgb": float(fd[["reversal_1d_auc", "lgb_all_auc"]].corr().iloc[0, 1]),
                        "pooled_reversal_1d_auc": auc(days.target_dir, -days.spread_ret),
                        "pooled_zscore_60_auc": auc(days.target_dir, -days.z60),
                        "pooled_hedged_reversal_1d_auc": auc(days.hedged_dir, -days.hedged_ret),
                        "lag1_autocorr_spread_ret": float(np.corrcoef(days.spread_ret, days.target_ret)[0, 1]),
                        "lag1_autocorr_hedged_ret": float(np.corrcoef(days.hedged_ret, days.hedged_next)[0, 1]),
                        "beta_share": float(1 - np.var(days.target_ret - days.beta_next) / np.var(days.target_ret))})
    con.close()
    res = pd.DataFrame(out)
    res.to_csv(OUT / "pairs_reversal_check.csv", index=False)
    cols = ["lgb_all_auc", "lgb_endo_auc", "lr_all_auc", "reversal_1d_auc", "momentum_1d_auc", "zscore_60_auc",
            "hedged_reversal_1d_auc", "fixed1_reversal_1d_auc", "pooled_reversal_1d_auc", "pooled_hedged_reversal_1d_auc",
            "lag1_autocorr_spread_ret", "lag1_autocorr_hedged_ret", "beta_share"]
    print(res.groupby("train_size")[cols + ["share_folds_21_days", "share_folds_reversal_ge_lgb",
                                            "share_folds_momentum_ge_lgb"]].mean().round(4).T)
    print(res[res.train_size == 504][["pair", "lgb_all_auc", "momentum_1d_auc", "hedged_reversal_1d_auc", "beta_share"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
