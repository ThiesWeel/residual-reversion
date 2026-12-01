"""E6: does the environment warn of OU failure? Train and validation only (the test split stays closed).

  python environment/e6_models.py pca18 [pca18_null ...] [--detrend local|joint --d2 a|b]

--detrend and --d2 (added by Claude for the narrative reruns) add the tag suffix of the detrended
run of e2_episodes.py, e.g. pca18_d1c_d2a. Default: no suffix, as before.

For each rows_<tag>.parquet: univariate AUC of each |z| on train, then nested logistic models
(a) duration, (b) + OU internal skill, (c) + environment z of groups A and B, (c+C) + residual features,
and a depth 2 boosting check of (c). Scored on validation. Writes outputs/crsp/environment/models_<tag>.csv
and univariate_<tag>.csv (aggregates).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from residual_reversion.config import OUT_DIR

warnings.filterwarnings("ignore")
ENV = OUT_DIR / "environment"
A = ["rv5", "rv21", "range5", "dvol5", "turn5", "spread5", "amihud21", "overnight21", "jump21", "corr21"]
B = ["mkt_rv21", "vix", "disp21", "lam1"]
C = ["resvol21", "idio21", "ou_b"]
dates = pd.read_csv(ENV / "market.csv", index_col=0, parse_dates=True).index
I_TRAIN = dates.searchsorted(pd.Timestamp("2014-12-31"), "right") - 1
I_VAL = dates.searchsorted(pd.Timestamp("2018-12-31"), "right") - 1


def design(r: pd.DataFrame, names, base) -> np.ndarray:
    cols = [np.log(r.duration.values)]
    if base in ("b", "c"):
        cols += [r.s126.values, r.s21.values]
    for n in names:
        z = np.nan_to_num(r["z_" + n].values.astype(float))
        cols += [z, np.abs(z)]
    return np.column_stack(cols)


def split(r: pd.DataFrame):
    tr = r[r.t + 10 <= I_TRAIN]
    va = r[(r.start > "2014-12-31") & (r.start <= "2018-12-31") & (r.t + 10 <= I_VAL)]
    return tr, va


def boot_gain(y, p_b, p_c, month, n=500, seed=0):
    """Log loss gain of c over b with a bootstrap over calendar months."""
    rng = np.random.default_rng(seed)
    ll = lambda y, p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = pd.DataFrame({"m": month, "g": ll(y, p_b) - ll(y, p_c)}).groupby("m").g.agg(["sum", "size"])
    s, c = d["sum"].values, d["size"].values
    out = []
    for _ in range(n):
        i = rng.integers(0, len(d), len(d))
        out.append(s[i].sum() / c[i].sum())
    return np.percentile(out, [5, 95])


def run(tag: str) -> pd.DataFrame:
    r = pd.read_parquet(ENV / f"rows_{tag}.parquet")
    tr, va = split(r)
    print(f"\n=== {tag}: rows train {len(tr)} (rate {tr.y.mean():.3f}), validation {len(va)} (rate {va.y.mean():.3f})")
    uni = []
    for n in A + B + C:
        z = np.abs(np.nan_to_num(tr["z_" + n].values.astype(float)))
        zv = np.abs(np.nan_to_num(va["z_" + n].values.astype(float)))
        uni.append({"feature": n, "auc_train": roc_auc_score(tr.y, z), "auc_val": roc_auc_score(va.y, zv),
                    "mean_absz_fail": z[tr.y.values == 1].mean(), "mean_absz_ok": z[tr.y.values == 0].mean()})
    uni = pd.DataFrame(uni).set_index("feature")
    uni.to_csv(ENV / f"univariate_{tag}.csv")
    print(uni.round(3).to_string())

    res, preds = [], {}
    specs = {"a": ([], "a"), "b": ([], "b"), "c": (A + B, "c"), "c+C": (A + B + C, "c"), "env_only": (A + B, "a")}
    for name, (feats, base) in specs.items():
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        m.fit(design(tr, feats, base), tr.y)
        p = np.clip(m.predict_proba(design(va, feats, base))[:, 1], 1e-6, 1 - 1e-6)
        preds[name] = p
        res.append({"model": name, "auc": roc_auc_score(va.y, p), "logloss": log_loss(va.y, p)})
    g = HistGradientBoostingClassifier(max_depth=2, max_iter=300, learning_rate=0.05, min_samples_leaf=500)
    g.fit(design(tr, A + B, "c"), tr.y)
    p = np.clip(g.predict_proba(design(va, A + B, "c"))[:, 1], 1e-6, 1 - 1e-6)
    preds["gbdt_c"] = p
    res.append({"model": "gbdt_c", "auc": roc_auc_score(va.y, p), "logloss": log_loss(va.y, p)})
    res = pd.DataFrame(res).set_index("model")
    base_ll = res.loc["b", "logloss"]
    res["gain_vs_b_pct"] = 100 * (base_ll - res.logloss) / base_ll
    month = va.date.dt.to_period("M").astype(str).values
    for name in ("c", "gbdt_c"):
        lo, hi = boot_gain(va.y.values, preds["b"], preds[name], month)
        res.loc[name, "gain_lo_pct"], res.loc[name, "gain_hi_pct"] = 100 * lo / base_ll, 100 * hi / base_ll
    res["tag"] = tag
    res.to_csv(ENV / f"models_{tag}.csv")
    print(res.round(4).to_string())
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="*", default=["pca18", "pca18_null"])
    ap.add_argument("--detrend", choices=["none", "local", "joint"], default="none")
    ap.add_argument("--d2", choices=["a", "b"], default="a")
    args = ap.parse_args()
    suffix = ""
    if args.detrend != "none":
        sys.path.insert(0, str(HERE.parent / "narrative"))
        import detrend
        suffix = detrend.tag_suffix(args.detrend, args.d2 == "b")
    for t in args.tags:
        run(t + suffix)
