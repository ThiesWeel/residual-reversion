"""The predictability ceiling R2_max on simulated labels with a known signal share.

Model for the daily reversal score in month m, day d (21 days, 312 months as in the data):
    rho_{m,d} = mu_m + u_{m,d} + e_{m,d}
mu_m is the monthly strength a forecast could target, u_{m,d} is real day-to-day variation in
reversal that averages out within the month, and e_{m,d} is pure sampling noise whose scale
changes from month to month (volatility regimes). The monthly label is the mean of rho over
the month, and the true ceiling is Var(mu) / Var(label).

The second check explains the R2_max_shuffle column of results/ceiling.csv: shuffling dates
removes both mu and u, so the variance of shuffled labels only measures e. It then counts the
day-to-day variation u as predictable and overstates the ceiling. The main estimate does not.
"""
import numpy as np

from residual_reversion.labels import r2_max

M, D = 312, 21


def simulate(rng, sd_mu, sd_u, sd_e=0.08):
    vol = np.exp(0.4 * rng.standard_normal(M))                     # month-to-month noise scale
    mu = 0.01 + sd_mu * rng.standard_normal(M)
    u = sd_u * rng.standard_normal((M, D))
    e = sd_e * vol[:, None] * rng.standard_normal((M, D))
    rho = mu[:, None] + u + e
    label = rho.mean(axis=1)
    truth = np.var(mu, ddof=1) / np.var(label, ddof=1)
    est = r2_max(label, rho.var(axis=1, ddof=1) / D)
    shuffled = e.ravel()[rng.permutation(M * D)].reshape(M, D)     # signal gone, noise mixed over months
    est_shuffle = 1.0 - np.var(shuffled.mean(axis=1), ddof=1) / np.var(label, ddof=1)
    return truth, est, est_shuffle


def mean_over_reps(sd_mu, sd_u, reps=40, seed=0):
    rng = np.random.default_rng(seed)
    return np.mean([simulate(rng, sd_mu, sd_u) for _ in range(reps)], axis=0)


def test_ceiling_is_zero_without_signal():
    truth, est, _ = mean_over_reps(sd_mu=0.0, sd_u=0.0)
    assert truth == 0.0
    assert abs(est) < 0.03


def test_ceiling_recovers_a_known_signal_share():
    for sd_mu in (0.007, 0.011, 0.02):                              # true shares about 0.1, 0.2, 0.5
        truth, est, _ = mean_over_reps(sd_mu=sd_mu, sd_u=0.0)
        assert abs(est - truth) < 0.03, (sd_mu, truth, est)


def test_shuffle_ceiling_overstates_when_reversal_varies_within_the_month():
    truth, est, est_shuffle = mean_over_reps(sd_mu=0.011, sd_u=0.08)
    assert abs(est - truth) < 0.03
    assert est_shuffle > truth + 0.2
