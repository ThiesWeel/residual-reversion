"""Causal rolling PCA on a complete (balanced) panel, with the exact log residual.

The main pipeline uses factor_residuals.two_stage_residuals, which handles a changing
universe; on a complete panel it reduces to this function, which the tests use as the
reference. mp_edge is shared by both.

At each day t the correlation matrix of excess returns is estimated on days
t-L .. t-1 (strictly before t). With standardized window returns Z, eigenvectors
V_k and PC scores F = Z V_k, the OLS regression of excess return x_i on the k
scores (with intercept) has the closed form

    beta_ik = s_i V_ik,    alpha_i = m_i,

because the scores are centred and mutually orthogonal in the window with
Var(F_k) = lambda_k and Cov(x_i, F_k) = s_i lambda_k V_ik. The fitted excess
return at t is therefore m_i + s_i (P z_t)_i with P = V_k V_k^T, and the fitted
total simple return is r_hat = r_f + that. The residual log return is

    dY_{i,t} = log(1 + r_{i,t}) - log(1 + r_hat_{i,t}).

tests/test_residualization.py checks the closed form against an explicit regression.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ResidualResult:
    dY: pd.DataFrame          # residual log returns (NaN during PCA burn-in)
    Y: pd.DataFrame           # cumulated residual log index
    excess: pd.DataFrame      # excess simple returns r - rf
    market: pd.DataFrame      # per-date spectrum diagnostics
    r2: pd.DataFrame          # per-stock in-window R^2 on the k factors
    V: np.ndarray             # (T, N, k) eigenvectors used at each date, NaN in burn-in


def mp_edge(n: int, t: int) -> float:
    """Upper Marchenko-Pastur edge for a correlation matrix of pure noise."""
    return (1.0 + np.sqrt(n / t)) ** 2


def rolling_pca_residuals(returns: pd.DataFrame, rf: pd.Series, window: int, k: int) -> ResidualResult:
    r = returns.values.astype(float)
    x = r - rf.values[:, None]
    T, N = x.shape
    edge = mp_edge(N, window)

    dY = np.full((T, N), np.nan)
    V = np.full((T, N, k), np.nan, dtype=np.float32)
    r2 = np.full((T, N), np.nan)
    mk = {c: np.full(T, np.nan) for c in ("evr_k", "lam1_share", "k_rmt", "innov_ratio")}

    for t in range(window, T):
        X = x[t - window:t]
        m = X.mean(axis=0)
        s = np.maximum(X.std(axis=0), 1e-12)
        Z = (X - m) / s
        lam, vec = np.linalg.eigh(Z.T @ Z / window)
        lam, vec = lam[::-1], vec[:, ::-1]
        Vk = vec[:, :k]

        zt = (x[t] - m) / s
        proj = Vk @ (Vk.T @ zt)
        r_hat = rf.values[t] + m + s * proj
        dY[t] = np.log1p(r[t]) - np.log1p(r_hat)

        V[t] = Vk
        r2[t] = (Vk ** 2) @ lam[:k]
        mk["evr_k"][t] = lam[:k].sum() / lam.sum()
        mk["lam1_share"][t] = lam[0] / lam.sum()
        mk["k_rmt"][t] = np.sum(lam > (1.0 - lam[0] / N) * edge)  # Laloux-corrected edge
        resid = zt - proj
        mk["innov_ratio"][t] = resid @ resid / max(zt @ zt, 1e-12)

    idx, cols = returns.index, returns.columns
    dY = pd.DataFrame(dY, idx, cols)
    return ResidualResult(
        dY=dY,
        Y=dY.cumsum(skipna=True).where(dY.notna()),
        excess=pd.DataFrame(x, idx, cols),
        market=pd.DataFrame(mk, idx),
        r2=pd.DataFrame(r2, idx, cols),
        V=V,
    )
