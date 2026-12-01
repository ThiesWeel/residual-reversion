"""Variance ratios and the two-component (random walk plus OU) fit."""
import numpy as np


def test_vr_is_one_for_iid():
    from residual_reversion.reversion import variance_ratios
    R = np.random.default_rng(7).standard_normal((5000, 20))
    vr = variance_ratios(R, [2, 5, 20])
    assert np.allclose(vr, 1, atol=0.03)


def test_two_component_fit_recovers_parameters():
    from residual_reversion.reversion import variance_ratios, fit_two_component
    rng = np.random.default_rng(8)
    T, N, b, pi = 6000, 40, 0.7, 0.3
    # level = random walk + OU, scaled so the OU part has share pi of daily return variance
    sig_m = np.sqrt(1 - pi)
    sig_ou = np.sqrt(pi * (1 - b ** 2) / (2 * (1 - b)))
    m = np.cumsum(sig_m * rng.standard_normal((T, N)), 0)
    x = np.zeros((T, N))
    for t in range(1, T):
        x[t] = b * x[t - 1] + sig_ou * rng.standard_normal(N)
    R = np.diff(m + x, axis=0)
    qs = np.arange(1, 41)
    est = fit_two_component(qs, variance_ratios(R, qs))
    assert abs(est["pi"] - pi) < 0.05 and abs(est["b"] - b) < 0.08


def test_vr_with_gaps_matches_complete_and_does_not_bridge_gaps():
    from residual_reversion.reversion import variance_ratios, variance_ratios_gaps
    rng = np.random.default_rng(3)
    R = rng.standard_normal((2000, 5))
    assert np.allclose(variance_ratios_gaps(R, [1, 5, 20]), variance_ratios(R, [1, 5, 20]), atol=1e-3)
    G = R.copy()
    G[1000:1003] = np.nan
    G[1003] = -G[999]                       # would look like reversion if the gap were bridged
    a, b = variance_ratios_gaps(G, [2])[0], variance_ratios_gaps(R, [2])[0]
    assert abs(a - b) < 0.01
