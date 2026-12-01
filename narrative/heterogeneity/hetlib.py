"""Heterogeneity or no signal: the pieces (design: narrative/heterogeneity/DESIGN.md, approved 2026-11-29).

Written by Claude, on your idea (research problem 3: "the scenarios were too varied to train on").
Your Bayesian GMM (Cointegration-Algorithm/models/break_detection.py, BayesianGMMRegimeDetector) is
taken straight from the file with its defaults; nothing there is changed.

  outcome          forward OU skill over the 21 forecast origins after the window end (detrend.py, D1 (c), D2 (a))
  window shape     phi, half life, z_gamma, residual vol, ADF and KPSS p-values (closed form, checked
                   against statsmodels in test_hetlib.py)
  endpoints        the primary statistics P1 to P9 of the design, for one data pass (real or a null draw)
"""
import ast
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
NARR = HERE.parent
sys.path[:0] = [str(NARR), str(NARR.parent), str(NARR.parent / "environment")]
import detrend
import envlib

COINT = NARR.parents[1] / "Cointegration-Algorithm"
W, H, FWD = 60, 5, 21
KPSS_CRIT = np.array([0.347, 0.463, 0.574, 0.739])       # level stationarity; p = 0.10, 0.05, 0.025, 0.01
KPSS_P = np.array([0.10, 0.05, 0.025, 0.01])


# ── your GMM, from its file ───────────────────────────────────────────────────

def load_gmm_class():
    path = COINT / "models" / "break_detection.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BayesianGMMRegimeDetector")
    from typing import Tuple, Optional
    import os
    from sklearn.decomposition import PCA
    from sklearn.mixture import BayesianGaussianMixture
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    log = logging.getLogger("gmm")
    ns = {"np": np, "pd": pd, "PCA": PCA, "BayesianGaussianMixture": BayesianGaussianMixture,
          "NearestNeighbors": NearestNeighbors, "StandardScaler": StandardScaler, "Tuple": Tuple,
          "Optional": Optional, "os": os, "log_error": log.error, "log_message": log.info}
    exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), ns)
    return ns["BayesianGMMRegimeDetector"]


def gmm_fit_predict(X_fit: np.ndarray, X_all: np.ndarray, seed: int = 42) -> np.ndarray:
    """Fit your detector (defaults) on X_fit, label X_all. Its progress printing is silenced."""
    import contextlib
    import io
    cls = load_gmm_class()
    g = cls(random_state=seed)
    cols = [f"f{i}" for i in range(X_fit.shape[1])]
    with contextlib.redirect_stdout(io.StringIO()):
        g.fit(pd.DataFrame(X_fit, columns=cols))
        return g.predict(pd.DataFrame(X_all, columns=cols))


# ── window shape features ─────────────────────────────────────────────────────

def adf_t(Y: np.ndarray) -> np.ndarray:
    """Dickey Fuller t statistic with a constant and no lagged differences, per column of Y (n, m)."""
    dy, y0 = np.diff(Y, axis=0), Y[:-1]
    n = len(dy)
    y0c = y0 - y0.mean(0)
    b = (y0c * (dy - dy.mean(0))).sum(0) / np.maximum((y0c ** 2).sum(0), 1e-300)
    a = dy.mean(0) - b * y0.mean(0)
    e = dy - a - b * y0
    s2 = (e ** 2).sum(0) / (n - 2)
    return b / np.sqrt(s2 / np.maximum((y0c ** 2).sum(0), 1e-300))


def adf_p(t: np.ndarray) -> np.ndarray:
    from statsmodels.tsa.adfvalues import mackinnonp
    return np.array([mackinnonp(x, regression="c", N=1) for x in np.ravel(t)]).reshape(np.shape(t))


def kpss_stat(Y: np.ndarray) -> np.ndarray:
    """KPSS level stationarity statistic per column, Newey West with the legacy lag int(12 (n/100)^(1/4))."""
    n = len(Y)
    e = Y - Y.mean(0)
    S = np.cumsum(e, axis=0)
    lag = int(12 * (n / 100) ** 0.25)
    s2 = (e ** 2).sum(0) / n
    for k in range(1, lag + 1):
        s2 += 2 * (1 - k / (lag + 1)) * (e[k:] * e[:-k]).sum(0) / n
    return (S ** 2).sum(0) / (n ** 2 * s2)


def kpss_p(stat: np.ndarray) -> np.ndarray:
    """As statsmodels: interpolate in its table, clipped to [0.01, 0.10]."""
    return np.interp(stat, KPSS_CRIT, KPSS_P)


def shape_features(dY_window: np.ndarray, trend: str = "local") -> pd.DataFrame:
    """Window shape features of complete windows (W, m). phi from the given fit; z_gamma is always the
    local trend slope (a description of the window, whichever fit is used)."""
    loc = detrend.window_ou_detrended(dY_window, trend="local")
    fit = loc if trend == "local" else detrend.window_ou_detrended(dY_window, trend=trend)
    Y = np.cumsum(dY_window, axis=0)
    sd = dY_window.std(0, ddof=1)
    phi = fit["phi"]
    ok = (phi > 0) & (phi < 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.where(ok, np.log(2) / -np.log(np.where(ok, phi, 0.5)), np.nan)
    return pd.DataFrame({"phi": phi, "half_life": np.clip(hl, 0, 252), "z_gamma": loc["trend"] / sd,
                         "resid_vol_w": sd, "adf_p": adf_p(adf_t(Y)), "kpss_p": kpss_p(kpss_stat(Y))})


def forward_skill(dY: np.ndarray, rows: np.ndarray, trend: str = "local") -> np.ndarray:
    """y at each window end in rows: 1 - sum e_ou / sum e_rw over the 21 origins after it, (len(rows), N)."""
    f = detrend.fit_rolling(dY, W, H, trend, carry=False)
    eo, er = f["err_ou"], f["err_rw"]
    T = len(dY)
    out = np.full((len(rows), dY.shape[1]), np.nan)
    co = np.vstack([np.zeros((1, dY.shape[1])), np.cumsum(np.nan_to_num(eo), 0)])
    cr = np.vstack([np.zeros((1, dY.shape[1])), np.cumsum(np.nan_to_num(er), 0)])
    cn = np.vstack([np.zeros((1, dY.shape[1])), np.cumsum(np.isfinite(eo), 0)])
    for i, t in enumerate(rows):
        if t + FWD + 1 > T:
            continue
        so, sr = co[t + FWD + 1] - co[t + 1], cr[t + FWD + 1] - cr[t + 1]
        full = (cn[t + FWD + 1] - cn[t + 1]) == FWD
        with np.errstate(invalid="ignore", divide="ignore"):
            out[i] = np.where(full & (sr > 0), 1 - so / sr, np.nan)
    return out


def zscore_past(F: np.ndarray, rows: np.ndarray, ref: int = 126) -> np.ndarray:
    """z of F at each row against the same column's previous `ref` days (at least 80% present)."""
    out = np.full((len(rows), F.shape[1]), np.nan)
    for i, t in enumerate(rows):
        if t - ref < 0:
            continue
        R = F[t - ref:t]
        cnt = np.isfinite(R).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu, sd = np.nanmean(R, 0), np.nanstd(R, 0)
            z = (F[t] - mu) / np.maximum(sd, 0.01 * np.abs(mu) + 1e-8)
        out[i] = np.where(cnt >= 0.8 * ref, np.clip(z, -10, 10), np.nan)
    return out


# ── statistics ────────────────────────────────────────────────────────────────

def r2_oos(y, pred, base):
    return 1 - np.mean((y - pred) ** 2) / np.mean((y - base) ** 2)


def group_slopes(df: pd.DataFrame, feats: list, group: str, min_n: int = 20) -> pd.DataFrame:
    """Per group and feature: OLS slope of y on the feature (with intercept) and its HC1 standard error."""
    rows = []
    for g, d in df.groupby(group):
        if len(d) < min_n:
            continue
        y = d.y.values
        for f in feats:
            x = d[f].values
            ok = np.isfinite(x) & np.isfinite(y)
            n = ok.sum()
            if n < min_n:
                continue
            xc, yc = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
            sxx = (xc ** 2).sum()
            if sxx <= 1e-12:
                continue
            b = (xc * yc).sum() / sxx
            e = yc - b * xc
            se = np.sqrt(n / (n - 2) * (xc ** 2 * e ** 2).sum()) / sxx
            rows.append({"group": g, "feature": f, "n": n, "slope": b, "se": se})
    out = pd.DataFrame(rows)
    if len(out):
        out["p"] = 2 * norm.sf(np.abs(out.slope / out.se))
    return out


def bh(p: np.ndarray, q: float = 0.10) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, n + 1) / n
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    r = np.zeros(n, bool)
    r[o[:k]] = True
    return r


def dersimonian_laird(b: np.ndarray, se: np.ndarray):
    """tau^2 (between group variance of the true effect) and I^2."""
    w = 1 / se ** 2
    bbar = (w * b).sum() / w.sum()
    Q = (w * (b - bbar) ** 2).sum()
    k = len(b)
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return tau2, I2


def ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return adjusted_rand_score(a, b)


# ── the endpoints of one pass ─────────────────────────────────────────────────

def endpoints(df: pd.DataFrame, feats: list, groups: dict, train_end: str, val_end: str,
              split_mid: str, seed: int = 0, knn_k=(50, 200, 1000), first_test_year: int = 2005,
              ridge_until: str | None = None, extras: bool = False) -> dict:
    """P1 to P9 for one pass. df has columns date (window end), y, the features, and the group columns
    named in `groups` (keys: stock, sector, year). Features are standardized with train moments."""
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    df = df.dropna(subset=["y"]).copy()
    tr = df.date <= train_end
    va = (df.date > train_end) & (df.date <= val_end)
    mu, sd = df.loc[tr, feats].mean(), df.loc[tr, feats].std().replace(0, 1)
    Z = ((df[feats] - mu) / sd).fillna(0.0).clip(-10, 10)
    df[feats] = Z.values
    out = {}
    # H1: your GMM on all features, fit on the two halves of train for stability, on train for usefulness
    Xtr = Z[tr].values
    first = (df.date <= split_mid).values & tr.values
    second = tr.values & ~first
    sub = lambda m: np.flatnonzero(m)[rng.permutation(m.sum())[:20000]]
    lab1 = gmm_fit_predict(Z.values[sub(first)], Xtr, seed)
    lab2 = gmm_fit_predict(Z.values[sub(second)], Xtr, seed)
    out["P1_gmm_time_split_ari"] = ari(lab1, lab2)
    lab = gmm_fit_predict(Z.values[sub(tr.values)], Z.values, seed)
    df["cluster"] = lab
    ytr, yva = df.y[tr].values, df.y[va].values
    base = ytr.mean()
    cm = df[tr].groupby("cluster").y.mean()
    pred = df.cluster[va].map(cm).fillna(base).values
    r2c = r2_oos(yva, pred, base)
    sizes = np.bincount(lab[tr.values])
    sizes = sizes[sizes > 0]
    rand = []
    for _ in range(200):
        perm = rng.permutation(np.r_[np.repeat(np.arange(len(sizes)), sizes)])
        # random groups of the same sizes on train; validation windows assigned at random in the same shares
        gm = pd.Series(ytr).groupby(perm).mean()
        pv = rng.choice(len(sizes), size=va.sum(), p=sizes / sizes.sum())
        rand.append(r2_oos(yva, gm.reindex(pv).fillna(base).values, base))
    out["P2_gmm_usefulness"] = r2c - np.percentile(rand, 95)
    out["gmm_r2_oos"], out["gmm_clusters"] = r2c, len(sizes)
    # H2: local slopes, all group types, BH over everything
    gtypes = {**groups, "cluster": "cluster"}
    slopes = []
    for name, col in gtypes.items():
        s = group_slopes(df[tr], feats, col, min_n=60 if name == "stock" else 20)
        if len(s):
            slopes.append(s.assign(gtype=name))
    S = pd.concat(slopes, ignore_index=True)
    S["bh"] = bh(S.p.values)
    out["P3_bh_discoveries"] = int(S.bh.sum())
    out["h2_tests"] = len(S)
    for name in gtypes:
        s = S[S.gtype == name]
        pooled = {f: np.polyfit(df.loc[tr, f], df.y[tr], 1)[0] for f in feats}
        if len(s):
            out[f"h2_{name}_discoveries"] = int(s.bh.sum())
            out[f"h2_{name}_opposite_sign_share"] = float((np.sign(s.slope) != np.sign(s.feature.map(pooled))).mean())
    # H3: random effects
    for name, key in (("stock", "P4_median_I2_stock"), ("year", "P5_median_I2_year")):
        s = S[S.gtype == name]
        I2 = [dersimonian_laird(g.slope.values, g.se.values)[1] for _, g in s.groupby("feature") if len(g) > 2]
        out[key] = float(np.median(I2)) if I2 else np.nan
    for name in ("sector", "cluster"):
        s = S[S.gtype == name]
        I2 = [dersimonian_laird(g.slope.values, g.se.values)[1] for _, g in s.groupby("feature") if len(g) > 2]
        out[f"h3_median_I2_{name}"] = float(np.median(I2)) if I2 else np.nan
    # H4: walk-forward by year, ridge against kNN
    years = df.date.dt.year.values
    early = df.date <= (ridge_until or f"{first_test_year - 1}-12-31")
    alpha = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Z[early].values, df.y[early].values).alpha_
    preds = {"ridge": [], **{f"knn{k}": [] for k in knn_k}}
    ys, bases = [], []
    for yr in range(first_test_year, pd.Timestamp(val_end).year + 1):
        test = years == yr
        trn = (df.date < pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=40)).values
        if test.sum() < 50 or trn.sum() < max(500, max(knn_k)):    # need at least max k training windows
            continue
        Xa, ya = Z.values[trn], df.y.values[trn]
        Xb, yb = Z.values[test], df.y.values[test]
        preds["ridge"].append(Ridge(alpha=alpha).fit(Xa, ya).predict(Xb))
        nn = NearestNeighbors(n_neighbors=max(knn_k), algorithm="brute").fit(Xa)
        idx = np.vstack([nn.kneighbors(Xb[i:i + 2000], return_distance=False) for i in range(0, len(Xb), 2000)])
        for k in knn_k:
            preds[f"knn{k}"].append(ya[idx[:, :k]].mean(1))
        ys.append(yb)
        bases.append(np.full(len(yb), ya.mean()))
    yy, bb = np.concatenate(ys), np.concatenate(bases)
    r2 = {m: r2_oos(yy, np.concatenate(p), bb) for m, p in preds.items()}
    out["P6_knn200_minus_ridge"] = r2["knn200"] - r2["ridge"]
    out["P7_ridge_r2"] = r2["ridge"]
    for m, v in r2.items():
        out[f"h4_r2_{m}"] = v
    # H5: transfer to similar against random groups
    for name, col, key in (("sector", groups.get("sector"), "P8_transfer_sector"), ("cluster", "cluster", "P9_transfer_cluster")):
        if col is None:
            out[key] = np.nan
            continue
        gm = df[tr].groupby(col)[feats].mean()
        diffs = []
        for g in gm.index:
            dg = df[tr & (df[col] == g)]
            if len(dg) < 200:
                continue
            m = Ridge(alpha=alpha).fit(dg[feats].values, dg.y.values)
            base_g = dg.y.mean()
            others = [h for h in gm.index if h != g and (va & (df[col] == h)).sum() >= 50]
            if len(others) < 4:
                continue
            dist = ((gm.loc[others] - gm.loc[g]) ** 2).sum(1).sort_values()
            score = lambda hs: np.mean([r2_oos(df.y[va & (df[col] == h)].values,
                                               m.predict(df.loc[va & (df[col] == h), feats].values), base_g) for h in hs])
            near = score(list(dist.index[:3]))
            rnd = np.mean([score(list(rng.choice(others, 3, replace=False))) for _ in range(30)])
            diffs.append(near - rnd)
        out[key] = float(np.mean(diffs)) if diffs else np.nan
    if extras:
        out["_slopes"] = S
        out["_clusters_train"] = lab[tr.values]
    return out


PRIMARY = ["P1_gmm_time_split_ari", "P2_gmm_usefulness", "P3_bh_discoveries", "P4_median_I2_stock",
           "P5_median_I2_year", "P6_knn200_minus_ridge", "P7_ridge_r2", "P8_transfer_sector", "P9_transfer_cluster"]


def compare(real: dict, nulls: list, keys=PRIMARY) -> pd.DataFrame:
    """z, t based p (one sided, greater) and rank p of each endpoint against the null draws; Holm."""
    from scipy.stats import t as tdist
    rows = []
    for k in keys:
        v = np.array([n[k] for n in nulls if np.isfinite(n.get(k, np.nan))])
        r = real.get(k, np.nan)
        B = len(v)
        if B < 3 or not np.isfinite(r):
            rows.append({"endpoint": k, "real": r, "null_mean": np.nan, "null_sd": np.nan, "z": np.nan, "p": np.nan,
                         "p_rank": np.nan, "B": B})
            continue
        z = (r - v.mean()) / (v.std(ddof=1) * np.sqrt(1 + 1 / B)) if v.std(ddof=1) > 0 else np.nan
        rows.append({"endpoint": k, "real": r, "null_mean": v.mean(), "null_sd": v.std(ddof=1), "z": z,
                     "p": float(tdist.sf(z, B - 1)) if np.isfinite(z) else np.nan,
                     "p_rank": (1 + np.sum(v >= r)) / (B + 1), "B": B})
    out = pd.DataFrame(rows)
    p = out.p.values
    order = np.argsort(np.where(np.isfinite(p), p, 2))
    m = np.isfinite(p).sum()
    holm = np.full(len(p), np.nan)
    running = 0.0
    for i, j in enumerate(order):
        if not np.isfinite(p[j]):
            continue
        running = max(running, min(1.0, (m - i) * p[j]))
        holm[j] = running
    out["p_holm"] = holm
    out["positive_after_holm"] = out.p_holm < 0.05
    return out
