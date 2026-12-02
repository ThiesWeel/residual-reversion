"""The Kalman model for the latent reversal strength."""
import numpy as np


def test_kalman_recovers_a_latent_ar1_and_smoother_beats_filter():
    from residual_reversion.reliability import fit, kalman
    rng = np.random.default_rng(11)
    T, m, phi, q, r = 4000, 0.01, 0.98, 0.002 ** 2, 0.05 ** 2
    mu = np.empty(T)
    mu[0] = m
    for s in range(1, T):
        mu[s] = m + phi * (mu[s - 1] - m) + np.sqrt(q) * rng.standard_normal()
    y = mu + np.sqrt(r) * rng.standard_normal(T)
    y[100:110] = np.nan
    p = fit(y)
    ll_fit = kalman(y, p["m"], p["phi"], p["q"], p["r_mean"])[4]
    assert ll_fit >= kalman(y, m, phi, q, r)[4] - 0.5         # the optimizer reaches the true likelihood
    assert abs(p["m"] - m) < 0.005 and 0.9 < p["phi"] < 1.0 and abs(p["r_mean"] / r - 1) < 0.1
    a_f, _, a_s, _, _ = kalman(y, p["m"], p["phi"], p["q"], p["r_mean"])
    assert np.mean((a_s - mu) ** 2) < np.mean((a_f - mu) ** 2) < np.mean((y[np.isfinite(y)] - mu[np.isfinite(y)]) ** 2)
    a_f2, *_ = kalman(np.r_[y[:3000], y[3000:] + 1.0], p["m"], p["phi"], p["q"], p["r_mean"])
    assert np.allclose(a_f[:3000], a_f2[:3000])          # the filter is causal


def test_kalman_with_known_noise_variance():
    from residual_reversion.reliability import fit, kalman
    rng = np.random.default_rng(12)
    T, m, phi, q = 600, 0.01, 0.8, 0.006 ** 2
    mu = np.empty(T)
    mu[0] = m
    for s in range(1, T):
        mu[s] = m + phi * (mu[s - 1] - m) + np.sqrt(q) * rng.standard_normal()
    r = (0.01 * rng.uniform(0.5, 2.0, T)) ** 2                # known, different every period
    y = mu + np.sqrt(r) * rng.standard_normal(T)
    p = fit(y, r_known=r)
    assert abs(p["phi"] - phi) < 0.15 and 0.3 < p["signal_share"] < 0.8
    a_f, _, a_s, _, _ = kalman(y, p["m"], p["phi"], p["q"], r)
    assert np.mean((a_s - mu) ** 2) < np.mean((a_f - mu) ** 2) < np.mean((y - mu) ** 2)
