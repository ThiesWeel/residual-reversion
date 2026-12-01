"""Which residualization leaves the most idiosyncratic residuals, out of sample?

Every candidate is fitted on days t-L .. t-1 and applied to day t, then scored on blocks of
later days, so a method cannot score well by fitting noise. Candidates:

  raw            excess returns, nothing removed (the scale of the problem)
  market         x - alpha - beta * market, beta from the window
  market+FF12    market residual minus the leave-one-out mean of its FF12 industry
  market+RMT     market residual minus the leave-one-out mean of its correlation cluster; clusters
                 from k-means on the group eigenvectors 2 .. k_rmt, refitted at each month start
  pca k          x - alpha - (projection on the top k eigenvectors), for each k in ks

Scores per block, over the core stocks that have every candidate's residual on every day:
  excess_corr2   mean squared off-diagonal correlation minus its pure-noise value 1 / (n - 1)
  resid_share    mean over stocks of Var(residual) / Var(excess return)
The same on 5-day sums over yearly blocks, because daily correlations miss slow co-movement.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .factor_residuals import fit_window
from .residuals import mp_edge
from .universe import Panel


def excess_corr2(R: np.ndarray) -> float:
    C = np.corrcoef(R, rowvar=False)
    n = C.shape[0]
    return float((np.sum(C ** 2) - n) / (n * (n - 1)) - 1.0 / (len(R) - 1))


def loo_group_demean(e: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """e minus the mean of the other members of its group; NaN for groups of one or missing labels."""
    out = np.full_like(e, np.nan)
    ok = np.isfinite(e) & (groups >= 0)
    g = groups[ok]
    sums = np.bincount(g, weights=e[ok])
    cnt = np.bincount(g).astype(float)
    others = cnt[g] - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        out[ok] = np.where(others > 0, e[ok] - (sums[g] - e[ok]) / others, np.nan)
    return out


def score_residualizations(panel: Panel, ks, window: int = 252, block: int = 63, seed: int = 0) -> pd.DataFrame:
    r = panel.ret.values
    x = r - panel.rf.values[:, None]
    mk = panel.market.values - panel.rf.values
    elig = panel.eligible.values
    T, N = x.shape
    finite = np.isfinite(x)
    counts = np.vstack([np.zeros(N, dtype=int), np.cumsum(finite, axis=0)])
    names = ["raw", "market", "market+FF12", "market+RMT"] + [f"pca{k}" for k in ks]
    k_max = max(ks)
    dates = panel.ret.index
    buf = {m: np.full((T, N), np.nan, dtype=np.float32) for m in names}
    cluster = np.full(N, -1)
    month = None
    rows = []
    for t in range(window, T):
        in_window = counts[t] - counts[t - window]
        core = np.flatnonzero(elig[t] & (in_window == window) & finite[t])
        if len(core) <= k_max + 2:
            continue
        fit = fit_window(x[t - window:t], core, k_max)
        zt = (x[t, core] - fit.m) / fit.s
        c = fit.V.T @ zt
        buf["raw"][t, core] = x[t, core]
        for k in ks:
            buf[f"pca{k}"][t, core] = fit.s * (zt - fit.V[:, :k] @ c[:k])

        Xw, mw = x[t - window:t, core], mk[t - window:t]
        beta = ((Xw - Xw.mean(0)) * (mw - mw.mean())[:, None]).mean(0) / mw.var()
        e = x[t, core] - (Xw.mean(0) - beta * mw.mean()) - beta * mk[t]
        buf["market"][t, core] = e
        buf["market+FF12"][t, core] = loo_group_demean(e, panel.industry[t, core].astype(int))

        if dates[t].month != month:                     # recluster at each month start
            month = dates[t].month
            edge = (1.0 - fit.lam[0] / len(core)) * mp_edge(len(core), window)
            n_groups = max(2, int(np.sum(fit.lam > edge)) - 1)
            emb = fit.V[:, 1:n_groups + 1] if fit.V.shape[1] > n_groups else fit.Z.T @ np.eye(window)[:, :n_groups]
            emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
            cluster[:] = -1
            cluster[core] = KMeans(n_groups, n_init=4, random_state=seed).fit_predict(emb)
        buf["market+RMT"][t, core] = loo_group_demean(e, cluster[core])

        end = (t - window + 1) % block == 0
        if end:
            rows += _score(buf, names, slice(t - block + 1, t + 1), x, dates[t], "daily")
            if (t - window + 1) % (4 * block) == 0:
                rows += _score(buf, names, slice(t - 4 * block + 1, t + 1), x, dates[t], "5-day", step=5)
    return pd.DataFrame(rows)


def _score(buf, names, rows, x, date, horizon, step=1):
    keep = np.all([np.isfinite(buf[m][rows]).all(axis=0) for m in names], axis=0)
    if keep.sum() < 50:
        return []
    def agg(A):
        A = A[:, keep].astype(float)
        if step > 1:
            n = len(A) // step * step
            A = A[:n].reshape(-1, step, A.shape[1]).sum(axis=1)
        return A
    X = agg(x[rows])
    out = []
    for m in names:
        R = agg(buf[m][rows])
        out.append({"date": date, "horizon": horizon, "method": m, "n": int(keep.sum()),
                    "excess_corr2": excess_corr2(R), "resid_share": float(np.mean(R.var(0) / X.var(0)))})
    return out


def chosen_k() -> int:
    """The number of PCA factors fixed in step 3 (outputs/crsp/k_choice.csv)."""
    from .config import OUT_DIR
    return int(pd.read_csv(OUT_DIR / "k_choice.csv").query("rule == 'chosen'")["k"].iloc[0])


def one_se_choice(scores: pd.DataFrame, ks, metric: str = "excess_corr2", n_boot: int = 2000, seed: int = 0) -> dict:
    """Smallest k whose mean score is within one bootstrap standard error of the best k.

    The difference to the best k is computed block by block, and the blocks are resampled
    together, so a common market regime does not count as evidence for either k.
    """
    wide = scores.pivot(index="date", columns="method", values=metric)[[f"pca{k}" for k in ks]]
    best = wide.mean().idxmin()
    rng = np.random.default_rng(seed)
    out = {"best": int(best[3:]), "choice": None, "table": []}
    for k in ks:
        d = (wide[f"pca{k}"] - wide[best]).values
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
        out["table"].append({"k": k, "mean": wide[f"pca{k}"].mean(), "diff_to_best": d.mean(), "se": boot.std()})
        if out["choice"] is None and d.mean() <= boot.std():
            out["choice"] = k
    out["table"] = pd.DataFrame(out["table"])
    return out
