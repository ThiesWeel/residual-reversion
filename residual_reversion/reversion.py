"""How strong is mean reversion in the residuals, measured without short windows?

Variance ratio of daily residual returns r over q days, per stock, averaged over stocks:

    VR(q) = Var(r_t + ... + r_{t+q-1}) / (q Var(r_t)),

equal to 1 for a random walk and below 1 under mean reversion. Its link to the
autocorrelations is VR(q) - 1 = 2 sum_{k<q} (1 - k/q) rho_k.

Two-component model (Bertram's two-factor spread): residual level = random walk + OU
with daily AR coefficient b. If a share pi of the daily return variance comes from
the OU part, then

    VR(q) = (1 - pi) + pi (1 - b^q) / (q (1 - b)),

so pi measures how much of the daily variation mean reverts, and b its speed. A
local OU fit implicitly assumes pi = 1.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def vol_standardize(R: np.ndarray, window: int = 60) -> np.ndarray:
    """Divide each return by the trailing (strictly past) std, so calm and turbulent periods weigh equally."""
    sd = pd.DataFrame(R).rolling(window, min_periods=window // 2).std().shift(1).values
    return R / sd


def variance_ratios(R: np.ndarray, qs) -> np.ndarray:
    """Pooled VR(q): per-stock overlapping variance ratios, averaged over stocks (NaN-safe)."""
    out = []
    for q in qs:
        vrs = []
        for j in range(R.shape[1]):
            r = R[:, j]
            r = r[np.isfinite(r)]
            r = r - r.mean()
            c = np.r_[0, np.cumsum(r)]
            s = c[q:] - c[:-q]
            vrs.append(s.var() / (q * r.var()))
        out.append(np.mean(vrs))
    return np.asarray(out)


def variance_ratios_gaps(R: np.ndarray, qs, min_days: int = 252) -> np.ndarray:
    """Pooled VR(q) for a panel with gaps: only q-day sums with every day present are used.

    Each stock's own mean is removed, stocks with fewer than min_days returns are skipped,
    and stocks are weighted equally, as in variance_ratios.
    """
    ok = np.isfinite(R)
    n = ok.sum(axis=0)
    use = n >= min_days
    R = R[:, use]
    ok = ok[:, use]
    mu = np.nansum(R, axis=0) / ok.sum(axis=0)
    D = np.where(ok, R - mu, 0.0)
    var1 = (D ** 2).sum(axis=0) / ok.sum(axis=0)
    c = np.vstack([np.zeros(D.shape[1]), np.cumsum(D, axis=0)])
    cn = np.vstack([np.zeros(D.shape[1]), np.cumsum(ok, axis=0)])
    out = []
    for q in qs:
        s = c[q:] - c[:-q]
        full = (cn[q:] - cn[:-q]) == q
        vq = np.where(full, s ** 2, 0.0).sum(axis=0) / np.maximum(full.sum(axis=0), 1)
        out.append(np.mean(vq / (q * var1)))
    return np.asarray(out)


def two_component_vr(qs, pi, b):
    qs = np.asarray(qs, float)
    return (1 - pi) + pi * (1 - b ** qs) / (qs * (1 - b))


def fit_two_component(qs, vr) -> dict:
    """Least-squares fit of (pi, b) to a VR curve."""
    res = least_squares(lambda p: two_component_vr(qs, p[0], p[1]) - vr, x0=[0.1, 0.8],
                        bounds=([0.0, 0.0], [1.0, 0.999]))
    pi, b = res.x
    return {"pi": pi, "b": b, "half_life": np.log(2) / -np.log(b)}


def block_bootstrap(R: np.ndarray, stat, block: int = 63, n_boot: int = 200, seed: int = 0) -> np.ndarray:
    """Resample whole blocks of dates (all stocks together) and recompute stat(R)."""
    rng = np.random.default_rng(seed)
    T = len(R)
    n_blocks = int(np.ceil(T / block))
    draws = []
    for _ in range(n_boot):
        starts = rng.integers(0, T - block + 1, n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:T]
        draws.append(stat(R[idx]))
    return np.asarray(draws)


def permutation_null(R: np.ndarray, stat, n_perm: int = 200, seed: int = 0) -> np.ndarray:
    """Shuffle each stock's returns in time: keeps the distribution, removes all dependence."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_perm):
        P = R.copy()
        for j in range(R.shape[1]):
            ok = np.isfinite(P[:, j])
            P[ok, j] = rng.permutation(P[ok, j])
        draws.append(stat(P))
    return np.asarray(draws)


def ou_window_vr(qs, half_life):
    """VR curve a pure OU (pi = 1) with the given half-life would produce."""
    return two_component_vr(qs, 1.0, 0.5 ** (1 / half_life))
