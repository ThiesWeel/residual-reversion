"""Tests for narrative/route/hmm_lib.py (written by Claude). Run: pytest narrative"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hmm_lib as hl

pytestmark = pytest.mark.skipif(not hl.HMM_FILE.exists(), reason="Cointegration-Algorithm not on this machine")


def test_corrected_crps_matches_monte_carlo_and_original_does_not():
    w, mu, sig = [0.5, 0.3, 0.2], [0.0, 0.5, -1.0], [0.3, 0.2, 0.6]
    for y in (0.1, 0.8, -1.5):
        mc = hl.crps_monte_carlo(y, w, mu, sig)
        assert abs(hl.crps_mixture(y, w, mu, sig) - mc) < 3e-3
    y = 0.1
    orig = hl.H["crps_gaussian_mixture"](y, np.array(w), np.array(mu), np.array(sig))
    assert abs(orig - hl.crps_monte_carlo(y, w, mu, sig)) > 0.02


def test_original_mixture_crps_can_be_negative():
    w, mu, sig = np.array([0.5, 0.5]), np.array([0.0, 0.0]), np.array([1.0, 1.0])
    assert hl.H["crps_gaussian_mixture"](0.0, w, mu, sig) < 0 < hl.crps_mixture(0.0, w, mu, sig)


def test_single_component_mixture_equals_gaussian_crps():
    assert np.isclose(hl.crps_mixture(0.3, [1.0], [0.1], [0.5]), hl.crps_normal(0.3, 0.1, 0.5))


def test_daily_baselines_reproduce_the_original_means():
    rng = np.random.default_rng(0)
    u = np.cumsum(rng.standard_normal(600)) * 0.01
    u_tr, u_te = u[:504] - u[:504].mean(), u[504:525] - u[:504].mean()
    for mine, orig in ((hl.ar1_garch_days, "baseline_ar1_garch"), (hl.rw_garch_days, "baseline_rw_garch")):
        np.random.seed(3)
        ls, cr = mine(u_tr, u_te)
        np.random.seed(3)
        ls0, cr0 = hl.H[orig](u_tr, u_te)
        assert np.isclose(ls.mean(), ls0) and np.isclose(cr.mean(), cr0)


def test_trend_and_local_mean_baselines_are_sensible():
    rng = np.random.default_rng(1)
    x = np.zeros(800)
    for t in range(1, 800):
        x[t] = 0.5 * x[t - 1] + rng.standard_normal() * 0.01
    u = x + 0.001 * np.arange(800)
    np.random.seed(0)
    ls_t, _ = hl.ar1_trend_garch_days(u[:504], u[504:800])
    ls_l, _ = hl.local_mean_garch_days(u[:504], 441, u[504:800])
    ls_r, _ = hl.rw_garch_days(u[:504], u[504:800])
    assert np.isfinite(ls_t).all() and np.isfinite(ls_l).all()
    assert ls_t.mean() > ls_r.mean()          # a trend stationary AR(1) is forecast better than by a random walk


def test_spread_variant_uses_only_training_days():
    rng = np.random.default_rng(2)
    lb = np.cumsum(rng.standard_normal(800)) * 0.01 + 3
    la = 0.5 + 0.8 * lb + rng.standard_normal(800) * 0.01
    s1 = hl.spread_variant(la, lb, slice(0, 504), "b")
    la2 = la.copy(); la2[504:] += 1.0
    s2 = hl.spread_variant(la2, lb, slice(0, 504), "b")
    assert np.allclose(s1[:504], s2[:504])
    assert np.allclose(hl.spread_variant(la, lb, slice(0, 504), "a"), la - lb)


def test_dm_and_bh():
    rng = np.random.default_rng(3)
    m, se, z, p = hl.dm_test(rng.standard_normal(2000) + 0.2)
    assert z > 5 and p < 1e-6
    rej = hl.bh(np.array([0.001, 0.01, 0.03, 0.5, 0.9]), q=0.10)
    assert rej.tolist() == [True, True, True, False, False]
    lo, hi = hl.wilson(10, 45)
    assert lo < 10 / 45 < hi


def test_fold_scores_runs_on_a_short_series():
    rng = np.random.default_rng(4)
    u = np.cumsum(rng.standard_normal(620)) * 0.01
    r = hl.fold_scores(u, 567, 21, seed=1)
    for k in ("hmm", "hmm_corrected", "ar1_garch", "ar1_trend_garch", "ar1_localmean_garch", "rw_garch"):
        assert len(r[k][0]) == 21 and np.isfinite(r[k][0]).all() and (r[k][1] > 0).all()
