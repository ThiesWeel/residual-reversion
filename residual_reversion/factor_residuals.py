"""Two-stage rolling PCA residuals for a universe that changes every day.

Stage 1, factors. On each day t the eligible stocks with a complete window t-L .. t-1 form the
core. PCA of their correlation matrix gives eigenvectors V_k, and the factor returns over the
window are F = Z V_k. T << N in practice, so the eigenvectors come from the T x T matrix Z Z^T / T.

Stage 2, loadings. A core stock's regression on F has the closed form of residuals.py. Any other
eligible stock with at least min_obs returns in the window gets its own regression on F over the
days it has. Both then use the same fitted return r_hat = r_f + alpha + beta F_t and the exact log
residual dY = log(1 + r) - log(1 + r_hat). Nothing later than t enters, and t only through F_t.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .residuals import mp_edge
from .universe import Panel

N_SPECTRUM = 42


@dataclass
class WindowFit:
    core: np.ndarray  # column numbers of the core stocks
    m: np.ndarray
    s: np.ndarray
    lam: np.ndarray   # eigenvalues, descending
    V: np.ndarray     # eigenvectors over the core, (n_core, k_max)
    Z: np.ndarray


def fit_window(x_window: np.ndarray, core: np.ndarray, k_max: int) -> WindowFit:
    X = x_window[:, core]
    m = X.mean(axis=0)
    s = np.maximum(X.std(axis=0), 1e-12)
    Z = (X - m) / s
    T = len(Z)
    lam, U = np.linalg.eigh(Z @ Z.T / T)
    lam, U = lam[::-1], U[:, ::-1]
    V = Z.T @ U[:, :k_max] / np.sqrt(T * np.maximum(lam[:k_max], 1e-12))
    return WindowFit(core, m, s, lam, V, Z)


def regress_on_factors(x: np.ndarray, F: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """OLS of each column of x on [1, F] over the days it has. Returns coefficients (n, k + 1)."""
    A = np.column_stack([np.ones(len(F)), F])
    w = ok.astype(float)                         # (T, n)
    AtA = np.einsum("tn,ti,tj->nij", w, A, A, optimize=True)
    Aty = A.T @ (np.nan_to_num(x) * w)           # (k + 1, n)
    return np.linalg.solve(AtA + 1e-10 * np.eye(A.shape[1]), Aty.T[..., None])[..., 0]


def two_stage_residuals(panel: Panel, k: int, window: int = 252, min_obs: int = 126, intercept: str = "trailing"):
    """Returns (dY, spectrum): residual log returns, NaN unless eligible, and daily spectrum diagnostics.

    intercept: the stock's mean excess return in the fitted return. "trailing" (default, used for every published
    result) is its mean over the window t-L .. t-1, "none" leaves it out, "expanding" uses its mean over all days
    before t. The factors themselves are the same in all three.
    """
    if intercept not in ("trailing", "none", "expanding"):
        raise ValueError(intercept)
    r = panel.ret.values
    rf = panel.rf.values
    x = r - rf[:, None]
    elig = panel.eligible.values
    T, N = r.shape
    dY = np.full((T, N), np.nan, dtype=np.float32)
    lam_out = np.full((T, N_SPECTRUM), np.nan)
    n_core = np.zeros(T, dtype=int)
    n_other = np.zeros(T, dtype=int)
    log1p_r = np.log1p(np.maximum(r, -0.99))
    finite = np.isfinite(x)
    counts = np.vstack([np.zeros(N, dtype=int), np.cumsum(finite, axis=0)])
    sums = np.vstack([np.zeros(N), np.cumsum(np.where(finite, x, 0.0), axis=0)])

    for t in range(window, T):
        in_window = counts[t] - counts[t - window]
        core = np.flatnonzero(elig[t] & (in_window == window))
        if len(core) <= k + 1:
            continue
        fit = fit_window(x[t - window:t], core, k)
        zt = np.nan_to_num((x[t, core] - fit.m) / fit.s)   # a core stock with no return today adds nothing
        Ft = fit.V.T @ zt
        fitted = np.full(N, np.nan)
        if intercept == "trailing":
            a_core = fit.m
        elif intercept == "none":
            a_core = 0.0
        else:
            a_core = sums[t, core] / np.maximum(counts[t, core], 1)
        fitted[core] = a_core + fit.s * (fit.V @ Ft)

        other = np.flatnonzero(elig[t] & finite[t] & (in_window >= min_obs) & (in_window < window))
        if len(other):
            coef = regress_on_factors(x[t - window:t, other], fit.Z @ fit.V, finite[t - window:t, other])
            if intercept == "trailing":
                a_other = coef[:, 0]
            elif intercept == "none":
                a_other = 0.0
            else:
                a_other = sums[t, other] / np.maximum(counts[t, other], 1)
            fitted[other] = a_other + coef[:, 1:] @ Ft

        use = np.isfinite(fitted) & finite[t]
        dY[t, use] = log1p_r[t, use] - np.log1p(np.maximum(rf[t] + fitted[use], -0.99))
        lam_out[t, :min(N_SPECTRUM, len(fit.lam))] = fit.lam[:N_SPECTRUM]
        n_core[t], n_other[t] = len(core), len(other)

    idx, cols = panel.ret.index, panel.ret.columns
    spectrum = pd.DataFrame(lam_out, idx, [f"lam{i + 1}" for i in range(N_SPECTRUM)])
    edge = np.array([mp_edge(n, window) if n else np.nan for n in n_core])
    laloux = (1.0 - lam_out[:, 0] / np.maximum(n_core, 1)) * edge
    spectrum["k_rmt"] = (lam_out > laloux[:, None]).sum(axis=1)
    spectrum["n_core"], spectrum["n_other"] = n_core, n_other
    return pd.DataFrame(dY, idx, cols), spectrum
