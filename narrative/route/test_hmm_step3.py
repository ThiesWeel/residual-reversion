"""Tests of the Student t AR(1)+GARCH baseline of Rerun 3 (Claude)."""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import t as student_t

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import run_hmm_step3 as r3


def test_t_density_has_the_stated_variance_and_integrates_to_one():
    m, h, nu = 0.3, 2.0, 5.0
    f = lambda y: np.exp(r3.t_logpdf_var(y, m, h, nu))
    assert abs(quad(f, -np.inf, np.inf)[0] - 1) < 1e-6
    assert abs(quad(lambda y: (y - m) ** 2 * f(y), -np.inf, np.inf)[0] - h) < 1e-4


def test_t_crps_matches_monte_carlo():
    rng = np.random.default_rng(0)
    m, h, nu, y = 0.1, 1.5, 4.0, 1.2
    s = np.sqrt(h * (nu - 2) / nu)
    x = m + s * student_t.rvs(nu, size=2_000_000, random_state=rng)
    x2 = m + s * student_t.rvs(nu, size=2_000_000, random_state=rng)
    mc = np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x - x2))
    assert abs(r3.crps_t_var(y, m, h, nu) - mc) < 0.005


def test_t_crps_approaches_the_normal_crps_for_large_nu():
    import hmm_lib as hl
    assert abs(r3.crps_t_var(0.7, 0.0, 1.0, 1e4) - hl.crps_normal(0.7, 0.0, 1.0)) < 1e-3


def test_tgarch_fit_finds_heavy_tails():
    np.random.seed(1)
    e = student_t.rvs(4, size=3000, random_state=np.random.default_rng(2)) * 0.01
    nu = r3.fit_tgarch(e)[3]
    assert 2.5 < nu < 8
