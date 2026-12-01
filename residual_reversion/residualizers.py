"""Many residualizations of the same returns, computed causally in one pass over the days.

Each method removes a different estimate of the common part of a stock's excess return. All are
fitted on days t-L .. t-1 and applied to day t, and all give the exact log residual

    dY_{i,t} = log(1 + r_{i,t}) - log(1 + r_f + fitted excess_{i,t}),

as in factor_residuals.py. They are computed on the same stocks each day: the core, the eligible
stocks with a complete L = 252 day window and a return on day t (the 504 day method only for core
stocks with a complete 504 day window). For a core stock, the pca methods equal
two_stage_residuals exactly (tests/test_residualizers.py).

Every method keeps one definition of "common" over an OU window: fixed k, fixed window lengths,
fixed industry labels. Methods whose definition switches inside a window (k re-chosen daily by a
jumpy rule, clusters refitted monthly, rank-space PCA, pair spreads) are left out on purpose;
pca_rmt is kept because its k barely moves (16 to 20 on CRSP).

None of them is the true idiosyncratic return, which is unobserved. Each one encodes a different,
defensible assumption about what is common. run_residualization_dependence.py measures how much
the spread series, the OU fits and the signals depend on that assumption.
"""
import numpy as np

from .decorrelation import loo_group_demean
from .factor_residuals import fit_window, regress_on_factors
from .residuals import mp_edge
from .universe import Panel

METHODS = {
    "raw": "excess return, nothing removed",
    "market": "CAPM: beta on the CRSP value-weighted index over the window",
    "market+FF12": "market residual minus the leave-one-out mean of its FF12 industry",
    "pca1": "PCA, k = 1: a statistical market factor",
    "pca2": "PCA, k = 2: the largest eigengap",
    "pca6": "PCA, k = 6: the earlier 95 stock choice",
    "pca18": "PCA, k = 18: the Marchenko-Pastur count (main pipeline)",
    "pca50": "PCA, k = 50: far beyond the noise edge",
    "pca_rmt": "PCA, k re-counted every day above the Laloux-corrected Marchenko-Pastur edge",
    "pca_onatski": "PCA, k fixed at the median Onatski (2010) count over 2000 to 2014",
    "pca15_al": "Avellaneda and Lee (2010): 15 eigenportfolios from 252 days, betas from a 60 day regression",
    "pca18_L63": "PCA, k = 18 on a fast 63 day window",
    "pca18_L126": "PCA, k = 18 on a 126 day window",
    "pca18_L504": "PCA, k = 18 on a 504 day window",
    "pca18_ewma": "PCA, k = 18 on an exponentially weighted window, half life 63 days",
    "sector_beta": "Avellaneda and Lee (2010) sector arm: 60 day regression on the leave-one-out cap-weighted FF12 index",
}


def ewma_fit(x_window: np.ndarray, half_life: float, k: int):
    """Weighted means, sds and top k eigenvectors of the weighted correlation matrix."""
    L = len(x_window)
    w = 0.5 ** ((L - 1 - np.arange(L)) / half_life)
    w /= w.sum()
    m = w @ x_window
    s = np.sqrt(np.maximum(w @ (x_window - m) ** 2, 1e-24))
    Zw = np.sqrt(w)[:, None] * ((x_window - m) / s)
    lam, U = np.linalg.eigh(Zw @ Zw.T)
    lam, U = lam[::-1][:k], U[:, ::-1][:, :k]
    V = Zw.T @ U / np.sqrt(np.maximum(lam, 1e-12))
    return m, s, V


def sector_sums(panel: Panel, n_groups: int = 12):
    """Per day and FF12 industry: sum of cap(t-1) x excess return, and sum of cap(t-1), over the universe."""
    x = (panel.ret.values - panel.rf.values[:, None]).astype(np.float32)
    w = np.vstack([np.full((1, x.shape[1]), np.nan, np.float32), panel.cap.values[:-1]])
    member = panel.eligible.values & np.isfinite(x) & np.isfinite(w) & (w > 0)
    w = np.where(member, w, 0).astype(np.float32)
    wx = np.where(member, w * np.nan_to_num(x), 0).astype(np.float32)
    S = np.zeros((len(x), n_groups)); W = np.zeros((len(x), n_groups))
    for g in range(n_groups):
        in_g = panel.industry == g
        S[:, g] = np.where(in_g, wx, 0).sum(axis=1)
        W[:, g] = np.where(in_g, w, 0).sum(axis=1)
    return S, W, w, wx


def ols_1(y: np.ndarray, z: np.ndarray):
    """Per column: intercept and slope of y on z (both (days, n))."""
    zm, ym = z.mean(0), y.mean(0)
    beta = ((z - zm) * (y - ym)).sum(0) / np.maximum(((z - zm) ** 2).sum(0), 1e-24)
    return ym - beta * zm, beta


def residual_stream(panel: Panel, window: int = 252, ks=(1, 2, 6, 18, 50), k_fast: int = 18,
                    fast_windows=(63, 126, 504), ewma_half_life: float = 63.0, al=(15, 60),
                    k_onatski: int | None = None, sector_window: int = 60, start: int | None = None):
    """Yield (t, core, dY, info) for each day: dY maps a method name to residuals of the core stocks.

    Method names follow METHODS, with the pca names taken from ks, k_fast, fast_windows and al.
    sector_beta needs panel.cap and is skipped without it; pca_onatski only when k_onatski is given.
    A method that cannot be computed on a day (a window longer than the history) is left out of
    that day's dY. info holds the day's eigenvalues and core size.
    """
    r = panel.ret.values
    rf = panel.rf.values
    x = r - rf[:, None]
    mk = panel.market.values - rf
    elig = panel.eligible.values
    T, N = x.shape
    finite = np.isfinite(x)
    counts = np.vstack([np.zeros(N, dtype=int), np.cumsum(finite, axis=0)])
    k_max = max(max(ks), k_fast, al[0], k_onatski or 0)
    ewma = f"pca{k_fast}_ewma"
    sectors = panel.cap is not None
    if sectors:
        S, Wsum, wcap, wx = sector_sums(panel)
        ind = panel.industry

    for t in range(start or window, T):
        core = np.flatnonzero(elig[t] & (counts[t] - counts[t - window] == window) & finite[t])
        if len(core) <= k_max + 2:
            continue
        xw, xt = x[t - window:t, core], x[t, core]
        fit = fit_window(x[t - window:t], core, k_max)
        zt = (xt - fit.m) / fit.s
        c = fit.V.T @ zt
        fitted = {"raw": np.zeros(len(core))}
        for k in ks:
            fitted[f"pca{k}"] = fit.m + fit.s * (fit.V[:, :k] @ c[:k])
        edge = (1.0 - fit.lam[0] / len(core)) * mp_edge(len(core), window)
        k_rmt = int(np.clip(np.sum(fit.lam > edge), 1, k_max))
        fitted["pca_rmt"] = fit.m + fit.s * (fit.V[:, :k_rmt] @ c[:k_rmt])
        if k_onatski:
            fitted["pca_onatski"] = fit.m + fit.s * (fit.V[:, :k_onatski] @ c[:k_onatski])

        ka, bw = al                                   # eigenportfolios from the full window, betas from the last bw days
        F = fit.Z[-bw:] @ fit.V[:, :ka]
        coef = regress_on_factors(xw[-bw:], F, np.ones((bw, len(core)), bool))
        fitted[f"pca{ka}_al"] = coef[:, 0] + coef[:, 1:] @ c[:ka]

        mw = mk[t - window:t]
        beta = ((xw - xw.mean(0)) * (mw - mw.mean())[:, None]).mean(0) / mw.var()
        fitted["market"] = xw.mean(0) + beta * (mk[t] - mw.mean())
        e = xt - fitted["market"]
        fitted["market+FF12"] = xt - loo_group_demean(e, panel.industry[t, core].astype(int))

        for fw in fast_windows:
            if t < fw:
                continue
            sub_ = core if fw <= window else core[counts[t, core] - counts[t - fw, core] == fw]
            if len(sub_) <= k_fast + 2:
                continue
            ffit = fit_window(x[t - fw:t], sub_, k_fast)
            zf = (x[t, sub_] - ffit.m) / ffit.s
            out = np.full(len(core), np.nan)
            out[np.searchsorted(core, sub_)] = ffit.m + ffit.s * (ffit.V @ (ffit.V.T @ zf))
            fitted[f"pca{k_fast}_L{fw}"] = out
        m, s, V = ewma_fit(xw, ewma_half_life, k_fast)
        ze = (xt - m) / s
        fitted[ewma] = m + s * (V @ (V.T @ ze))

        if sectors:
            rows = np.arange(t - sector_window, t + 1)
            G = ind[rows][:, core].astype(int)
            own_w, own_wx = wcap[rows][:, core], wx[rows][:, core]
            denom = np.take_along_axis(Wsum[rows], G, axis=1) - own_w
            with np.errstate(invalid="ignore", divide="ignore"):
                idx = np.where(denom > 0, (np.take_along_axis(S[rows], G, axis=1) - own_wx) / denom, np.nan)
            a, b = ols_1(x[rows[:-1]][:, core], idx[:-1])
            fitted["sector_beta"] = a + b * idx[-1]

        log1p_r = np.log1p(np.maximum(r[t, core], -0.99))
        dY = {name: (log1p_r - np.log1p(np.maximum(rf[t] + f, -0.99))).astype(np.float32)
              for name, f in fitted.items()}
        yield t, core, dY, {"lam": fit.lam, "k_rmt": k_rmt, "n_core": len(core)}


def collect_residuals(panel: Panel, **kw) -> dict:
    """All of residual_stream as full (T, N) arrays per method. For small panels only (tests, notebooks)."""
    T, N = panel.ret.shape
    out = {}
    for t, core, dY, _ in residual_stream(panel, **kw):
        for name, v in dY.items():
            out.setdefault(name, np.full((T, N), np.nan))[t, core] = v
    return out
