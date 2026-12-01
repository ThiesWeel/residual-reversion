"""AR(1) fits on rolling windows and the out-of-sample judgement J.

The OU process sampled daily is an AR(1): Y_{s+1} = a + b Y_s + e, with
kappa = -log b, mu = a / (1 - b), sigma_eq = sigma_e / sqrt(1 - b^2).
All fits are vectorized over a stack of windows w with shape (n_windows, W).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

LOG2PI = np.log(2 * np.pi)


def ar1_fit(w: np.ndarray) -> dict:
    """OLS AR(1) per row of w. sig2 uses the unbiased divisor n - 2."""
    x, y = w[:, :-1], w[:, 1:]
    n = x.shape[1]
    xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    sxx = ((x - xm) ** 2).sum(1)
    b = ((x - xm) * (y - ym)).sum(1) / sxx
    a = ym[:, 0] - b * xm[:, 0]
    e = y - a[:, None] - b[:, None] * x
    sig2 = (e ** 2).sum(1) / (n - 2)
    return dict(a=a, b=b, sig2=sig2, se_b=np.sqrt(sig2 / sxx), e=e)


def rw_sig2(w: np.ndarray) -> np.ndarray:
    """Driftless random walk innovation variance (no mean parameters estimated)."""
    d = np.diff(w, axis=1)
    return (d ** 2).sum(1) / d.shape[1]


def gauss_ll(x, mu, sig2):
    return -0.5 * (LOG2PI + np.log(sig2) + (x - mu) ** 2 / sig2)


def is_invalid(b: np.ndarray) -> np.ndarray:
    """No OU exists for b outside (0, 1)."""
    return (b >= 1.0) | (b <= 0.0) | ~np.isfinite(b)


def judgement(Y: np.ndarray, W: int, h: int):
    """Out-of-sample judgement for a single series Y of length T.

    For every t with a full window Y[t-W+1..t] and a full future Y[t+1..t+h]:
    fit OU (AR(1)) and RW on the window, freeze the parameters, and score the
    one-step-ahead predictive densities on the next h days:

        J_t = sum_{j=1..h} [log N(Y_{t+j}; a + b Y_{t+j-1}, sig2_OU)
                            - log N(Y_{t+j}; Y_{t+j-1}, sig2_RW)].

    If b is outside (0, 1) the OU forecast falls back to the RW and J_t = 0.
    Returns arrays of length T (NaN where undefined): J, mse_ratio, invalid flag.
    """
    T = len(Y)
    J = np.full(T, np.nan)
    mse_ratio = np.full(T, np.nan)
    invalid = np.full(T, np.nan)
    if T < W + h:
        return J, mse_ratio, invalid
    full = sliding_window_view(Y, W + h)
    ok = np.isfinite(full).all(1)
    t_idx = np.arange(W - 1, T - h)[ok]
    full = full[ok]
    if len(full) == 0:
        return J, mse_ratio, invalid
    w, fut = full[:, :W], full[:, W - 1:]
    fit = ar1_fit(w)
    s2_rw = rw_sig2(w)
    prev, nxt = fut[:, :-1], fut[:, 1:]
    pred_ou = fit["a"][:, None] + fit["b"][:, None] * prev
    ll_ou = gauss_ll(nxt, pred_ou, fit["sig2"][:, None]).sum(1)
    ll_rw = gauss_ll(nxt, prev, s2_rw[:, None]).sum(1)
    bad = is_invalid(fit["b"])
    J[t_idx] = np.where(bad, 0.0, ll_ou - ll_rw)
    mse_ou = ((nxt - pred_ou) ** 2).mean(1)
    mse_rw = ((nxt - prev) ** 2).mean(1)
    mse_ratio[t_idx] = np.where(bad, 1.0, mse_ou / np.maximum(mse_rw, 1e-300))
    invalid[t_idx] = bad.astype(float)
    return J, mse_ratio, invalid
