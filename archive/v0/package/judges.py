"""Judge models and evaluation.

Ladder: rule baselines (persistence of J, in-window admissibility), then linear
models, then LightGBM. Tasks:

    l2     regression on J per day, squared error (reference; dominated by the left tail)
    huber  regression on J per day with a Huber loss
    clf    classification of J > 0 (OU beats the random walk)
    tail   classification of a large loss, J per day below its training 10% quantile

Every score is oriented so that higher means "better for OU": tail
probabilities are negated before evaluation.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TASKS = ("l2", "huber", "clf", "tail")
TAIL_Q = 0.10


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its training quantiles; heavy tails (kurtosis, t-stats) otherwise dominate."""

    def __init__(self, q=0.01):
        self.q = q

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_ = np.nanquantile(X, self.q, axis=0)
        self.hi_ = np.nanquantile(X, 1 - self.q, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


def add_labels(df: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Large-loss label with the threshold taken from the training split only."""
    thr = float(np.nanquantile(train["J_per_day"], TAIL_Q))
    df = df.copy()
    df["y_tail"] = (df["J_per_day"] < thr).astype(int)
    df.attrs["tail_threshold"] = thr
    return df


def _target(df, task, train=None):
    if task in ("l2", "huber"):
        y = df["J_per_day"].values
        if task == "l2":
            lo, hi = np.nanquantile(train["J_per_day"], [0.01, 0.99])
            y = np.clip(y, lo, hi)
        return y
    return df["y_bin" if task == "clf" else "y_tail"].values


LGB_COMMON = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                  subsample=0.5, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  n_jobs=-1, verbose=-1)


def _prep():
    return [SimpleImputer(strategy="median"), Winsorizer(), StandardScaler()]


def fit_linear(train, features, task):
    X, y = train[features].values, _target(train, task, train)
    if task == "l2":
        model = make_pipeline(*_prep(), Ridge(alpha=1.0))
    elif task == "huber":
        model = make_pipeline(*_prep(), HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=500))
    else:
        model = make_pipeline(*_prep(), LogisticRegression(C=1.0, max_iter=2000))
    model.fit(X, y)
    return model


def fit_lgb(train, val, features, task, seed=0):
    ytr, yva = _target(train, task, train), _target(val, task, train)
    if task == "l2":
        model = lgb.LGBMRegressor(objective="l2", random_state=seed, **LGB_COMMON)
    elif task == "huber":
        q25, q75 = np.nanquantile(train["J_per_day"], [0.25, 0.75])
        model = lgb.LGBMRegressor(objective="huber", alpha=float(q75 - q25), random_state=seed, **LGB_COMMON)
    else:
        model = lgb.LGBMClassifier(objective="binary", random_state=seed, **LGB_COMMON)
    model.fit(train[features], ytr, eval_set=[(val[features], yva)],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def predict(model, df, features, task):
    """Score oriented so that higher means better for OU."""
    is_lgb = isinstance(model, (lgb.LGBMRegressor, lgb.LGBMClassifier))
    X = df[features] if is_lgb else df[features].values
    if task in ("clf", "tail"):
        p = model.predict_proba(X)[:, 1]
        return -p if task == "tail" else p
    return model.predict(X)


def daily_ic(df: pd.DataFrame, score) -> pd.Series:
    """Cross-sectional Spearman correlation of score and J per day, one value per date."""
    tmp = pd.DataFrame({"date": df["date"].values,
                        "s": np.asarray(score, float), "j": df["J_per_day"].values}).dropna()
    tmp["rs"] = tmp.groupby("date")["s"].rank()
    tmp["rj"] = tmp.groupby("date")["j"].rank()
    return tmp.groupby("date")[["rs", "rj"]].corr().xs("rs", level=1)["rj"].dropna()


def newey_west_t(x, lag: int) -> float:
    """t-statistic of the mean with Bartlett-weighted autocovariances up to `lag`."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n, u = len(x), x - x.mean()
    s = u @ u / n
    for j in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - j / (lag + 1)) * (u[j:] @ u[:-j]) / n
    return float(x.mean() / np.sqrt(max(s, 1e-300) / n))


def evaluate(df: pd.DataFrame, score) -> dict:
    """Rank, classification and decile metrics of a score against the realised judgement."""
    s = pd.Series(np.asarray(score, float), index=df.index)
    ok = s.notna() & df["J_per_day"].notna()
    d, s = df[ok], s[ok]
    J = d["J_per_day"]
    out = {"n": int(ok.sum()), "base_rate": float(d["y_bin"].mean()), "mean_J": float(J.mean())}
    out["ic_pooled"] = float(spearmanr(s, J).statistic)
    ic = daily_ic(d, s)
    out["ic_daily"] = float(ic.mean())
    out["ic_daily_pos"] = float((ic > 0).mean())
    out["auc"] = float(roc_auc_score(d["y_bin"], s))
    if "y_tail" in d:
        out["auc_tail"] = float(roc_auc_score(d["y_tail"], -s))
        out["tail_rate"] = float(d["y_tail"].mean())
    q = s.rank(pct=True, method="first")
    out["J_top10"] = float(J[q > 0.9].mean())
    out["J_bot10"] = float(J[q <= 0.1].mean())
    out["P_top10"] = float(d["y_bin"][q > 0.9].mean())
    return out


def block_bootstrap_diff(df: pd.DataFrame, score_a, score_b, metric: str, block: int,
                         n_boot: int = 300, seed: int = 0) -> dict:
    """Moving-block bootstrap over dates of metric(a) - metric(b).

    Rows on the same date and on nearby dates share information (overlapping
    windows and targets), so whole blocks of consecutive dates are resampled.
    metric: 'auc' (J > 0), 'auc_tail' (large loss) or 'ic' (mean daily IC).
    """
    rng = np.random.default_rng(seed)
    dates = np.sort(df["date"].unique())
    pos = pd.Series(np.arange(len(df))).groupby(df["date"].values).apply(np.asarray)
    sa, sb = np.asarray(score_a, float), np.asarray(score_b, float)
    y_bin, y_tail = df["y_bin"].values, df.get("y_tail", df["y_bin"]).values

    def stat(idx):
        if metric == "auc":
            return roc_auc_score(y_bin[idx], sa[idx]) - roc_auc_score(y_bin[idx], sb[idx])
        if metric == "auc_tail":
            return roc_auc_score(y_tail[idx], -sa[idx]) - roc_auc_score(y_tail[idx], -sb[idx])
        sub = df.iloc[idx]
        return daily_ic(sub, sa[idx]).mean() - daily_ic(sub, sb[idx]).mean()

    point = stat(np.arange(len(df)))
    n_blocks = int(np.ceil(len(dates) / block))
    draws = []
    for _ in range(n_boot):
        starts = rng.integers(0, len(dates) - block + 1, n_blocks)
        chosen = np.concatenate([dates[s:s + block] for s in starts])
        idx = np.concatenate([pos[d] for d in chosen])
        draws.append(stat(idx))
    draws = np.asarray(draws)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"diff": float(point), "ci_lo": float(lo), "ci_hi": float(hi), "p_le_0": float((draws <= 0).mean())}
