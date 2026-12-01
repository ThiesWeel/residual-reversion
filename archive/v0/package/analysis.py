"""Analyses used by the notebook: spectrum, estimator bias, stake/direction decomposition."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .ou import ar1_fit
from .residuals import mp_edge


def spectrum_by_month(returns: pd.DataFrame, rf: pd.Series, window: int = 252, step: int = 21,
                      n_rank: int = 20) -> pd.DataFrame:
    """Top eigenvalues of the trailing correlation matrix of excess returns, every `step` days."""
    x = returns.values - rf.values[:, None]
    rows, dates = [], []
    for end in range(window, len(x), step):
        X = x[end - window:end]
        Z = (X - X.mean(0)) / X.std(0)
        lam = np.sort(np.linalg.eigvalsh(Z.T @ Z / window))[::-1]
        rows.append(lam[:n_rank])
        dates.append(returns.index[end - 1])
    return pd.DataFrame(rows, index=dates, columns=range(1, n_rank + 1))


def edges(n: int, window: int, lam1: float) -> dict:
    """Marchenko-Pastur edge, and the Laloux version with the market mode's variance removed."""
    e = mp_edge(n, window)
    return {"mp": e, "laloux": (1 - lam1 / n) * e}


def b_hat_under_random_walk(W: int, n_sims: int = 20000, seed: int = 0, variant: str = "plain") -> np.ndarray:
    """OLS AR(1) slope (with intercept) on pure random-walk windows of length W.

    variant mimics each OU fit's construction on the same random walk:
    plain      the walk itself;
    al         increments demeaned within the window, then cumulated from 0
               (the in-window regression intercept; the factor projection is ignored);
    detrended  the walk minus its OLS line.
    """
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n_sims, W))
    if variant == "al":
        e = e - e.mean(1, keepdims=True)
    w = np.cumsum(e, axis=1)
    if variant == "detrended":
        tau = np.arange(W) - (W - 1) / 2
        slope = ((w - w.mean(1, keepdims=True)) * tau).sum(1) / (tau ** 2).sum()
        w = w - w.mean(1, keepdims=True) - slope[:, None] * tau
    return ar1_fit(w)["b"]


def half_life_under_random_walk(W: int, variant: str = "plain", **kw) -> float:
    """Median fitted half-life (days) that a pure random walk produces for this estimator."""
    b = b_hat_under_random_walk(W, variant=variant, **kw)
    b = b[(b > 0) & (b < 1)]
    return float(np.median(np.log(2) / -np.log(b)))


def stake(df: pd.DataFrame) -> pd.Series:
    """Size of OU's one-step forecast departure from the random walk, in innovation units.

    |a + bY - Y| / sigma = (1 - b)|Y - mu| / sigma = |s| sqrt((1 - b)/(1 + b)),
    using s = (Y - mu)/sigma_eq and sigma_eq = sigma / sqrt(1 - b^2).
    """
    b = df["b_hat"].clip(1e-6, 1 - 1e-6)
    return df["s_score"].abs() * np.sqrt((1 - b) / (1 + b))


def decile_table(df: pd.DataFrame, col: str, n: int = 10) -> pd.DataFrame:
    q = pd.qcut(df[col].rank(method="first"), n, labels=False)
    return df.groupby(q).agg(x=(col, "median"), mean_J=("J_per_day", "mean"),
                             median_J=("J_per_day", "median"), P_win=("y_bin", "mean"))


def by_stake(df: pd.DataFrame, preds: pd.DataFrame, score_cols, n: int = 5) -> pd.DataFrame:
    """Within stake quantiles: win rate, mean J, and each score's AUC for the sign of J."""
    st = stake(df).values
    q = pd.qcut(pd.Series(st).rank(method="first"), n, labels=False).values
    rows = []
    for k in range(n):
        m = q == k
        y = (preds["J_per_day"].values[m] > 0).astype(int)
        row = {"quantile": k + 1, "median_stake": float(np.median(st[m])),
               "mean_J": float(preds["J_per_day"].values[m].mean()), "P_win": float(y.mean())}
        for c in score_cols:
            row[f"auc_{c}"] = float(roc_auc_score(y, preds[c].values[m]))
        rows.append(row)
    return pd.DataFrame(rows)
