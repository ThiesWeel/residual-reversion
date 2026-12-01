"""Latent reversal strength: a state-space model for a noisy reversal label.

A label y_s (daily score, or monthly label) is a noisy reading of a slowly moving true strength mu_s:

    y_s = mu_s + eps_s,                      eps_s ~ N(0, r_s)
    mu_s - m = phi (mu_{s-1} - m) + eta_s,   eta_s ~ N(0, q)

The noise variance r_s may be known per period (for a monthly label: the variance of its daily
scores divided by their number), which pins down the split between noise and signal. The Kalman
filter gives mu(s | data up to s), which is causal and can be a predictor. The Rauch-Tung-Striebel
smoother gives mu(s | all data), which also uses later periods and is only a training target.
Parameters are fitted by maximum likelihood on the training period alone, so the filter used as a
predictor never borrows later information through them.
"""
import numpy as np
from scipy.optimize import minimize


def kalman(y: np.ndarray, m: float, phi: float, q: float, r):
    """Filtered and smoothed means and variances of mu, and the log likelihood. NaN periods are skipped."""
    T = len(y)
    r = np.broadcast_to(np.asarray(r, float), (T,))
    a_f, p_f = np.empty(T), np.empty(T)
    a_p, p_p = np.empty(T), np.empty(T)
    a, p = m, q / max(1 - phi ** 2, 1e-6)
    ll = 0.0
    for s in range(T):
        if s > 0:
            a, p = m + phi * (a - m), phi ** 2 * p + q
        a_p[s], p_p[s] = a, p
        if np.isfinite(y[s]) and np.isfinite(r[s]):
            f = p + r[s]
            v = y[s] - a
            ll += -0.5 * (np.log(2 * np.pi * f) + v * v / f)
            k = p / f
            a, p = a + k * v, (1 - k) * p
        a_f[s], p_f[s] = a, p
    a_s, p_s = a_f.copy(), p_f.copy()
    for s in range(T - 2, -1, -1):
        j = phi * p_f[s] / p_p[s + 1]
        a_s[s] = a_f[s] + j * (a_s[s + 1] - a_p[s + 1])
        p_s[s] = p_f[s] + j * j * (p_s[s + 1] - p_p[s + 1])
    return a_f, p_f, a_s, p_s, ll


def fit(y: np.ndarray, r_known=None) -> dict:
    """Maximum likelihood (m, phi, q, and r unless it is known); phi is kept in (0, 1)."""
    ok = y[np.isfinite(y)]
    v = ok.var()
    sig = lambda z: 1 / (1 + np.exp(-z))

    if r_known is None:
        def unpack(t):
            return t[0], sig(t[1]), np.exp(t[2]), np.exp(t[3])
        x0 = [ok.mean(), 2.0, np.log(v * 0.1), np.log(v * 0.9)]
    else:
        def unpack(t):
            return t[0], sig(t[1]), np.exp(t[2]), r_known
        x0 = [ok.mean(), 1.0, np.log(max(v - np.nanmean(r_known), v * 0.05))]
    res = minimize(lambda t: -kalman(y, *unpack(t))[4], x0, method="Nelder-Mead",
                   options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-6})
    m, phi, q, r = unpack(res.x)
    state_var = q / (1 - phi ** 2)
    return {"m": m, "phi": phi, "q": q, "r_mean": float(np.nanmean(r)),
            "half_life": np.log(2) / -np.log(phi), "signal_share": state_var / (state_var + np.nanmean(r)),
            "converged": bool(res.success)}
