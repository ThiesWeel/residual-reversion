"""Tests for narrative/trend_analysis.py (written by Claude). Run: pytest narrative"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import trend_analysis as ta


def test_generator_report():
    r = ta.generator_report().set_index("switch").in_simulate_market
    assert r.iloc[0] and not r.iloc[1] and not r.iloc[2]


def test_simulate_adds_factor_mean_and_alpha_only():
    p0, u0, f0, B, _ = ta.simulate(T=300, N=40, seed=1)
    p1, u1, f1, _, has = ta.simulate(T=300, N=40, seed=1, factor_mean=0.05, alpha=0.001, alpha_share=0.25)
    mu = f1[0] - f0[0]
    assert np.allclose(f1 - f0, mu) and (mu > 0).all()
    extra = np.einsum("tnk,k->tn", B, mu) + np.where(has, 0.001, 0.0)
    assert np.allclose(p1.ret.values - p0.ret.values, extra)
    assert np.allclose(u1 - u0, np.where(has, 0.001, 0.0)[None, :].repeat(300, 0))


def test_oracle_is_returns_minus_true_factor_part():
    p, u, f, B, _ = ta.simulate(T=200, N=30, loading_drift=0.002, factor_mean=0.03, seed=2)
    x = p.ret.values - p.rf.values[:, None]
    assert np.allclose(x - np.einsum("tnk,tk->tn", B, f), u)


def test_true_factor_residualization_is_close_without_drift():
    p, u, f, B, _ = ta.simulate(T=600, N=30, seed=3)
    e = ta.residualize(p, f, "true_factors")
    ok = np.isfinite(e[:, 0])
    assert np.corrcoef(e[ok].ravel(), u[ok].ravel())[0, 1] > 0.95


def test_t5_demeaned_returns_are_chord_detrending():
    rng = np.random.default_rng(4)
    e = rng.standard_normal((60, 5)) * 0.01 + 0.002
    Y = np.cumsum(e, 0)
    j = np.arange(1, 61)[:, None]
    assert np.allclose(np.cumsum(e - e.mean(0), 0), Y - j / 60 * Y[-1])


def test_t5_intercept_regression_is_chord_detrending():
    rng = np.random.default_rng(5)
    F = rng.standard_normal((60, 3)) * 0.01 + 0.001
    x = F @ np.array([1.0, 0.5, -0.3]) + rng.standard_normal(60) * 0.01 + 0.003
    A = np.column_stack([np.ones(60), F])
    r = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    assert abs(r.sum()) < 1e-12                                    # cumulative residual ends at zero
    bc = np.linalg.lstsq(F - F.mean(0), x - x.mean(), rcond=None)[0]
    e = x - F @ bc                                                 # no intercept, centered loadings
    Y = np.cumsum(e)
    assert np.allclose(np.cumsum(r), Y - np.arange(1, 61) / 60 * Y[-1])


def test_window_stats_and_admissible():
    rng = np.random.default_rng(6)
    e = rng.standard_normal((400, 20)) * 0.01
    s = ta.window_stats(e)
    assert {"z_gamma", "phi_trend", "phi_demeaned"} <= set(s.columns) and np.isfinite(s.z_gamma).all()
    assert ta.admissible(np.array([0.5, 0.99, 1.2, -0.1])).tolist() == [True, False, False, False]


def test_cluster_ols_recovers_coefficient():
    rng = np.random.default_rng(7)
    g = np.repeat(np.arange(50), 20)
    x = rng.standard_normal(1000)
    y = 0.5 * x + rng.standard_normal(50)[g] + rng.standard_normal(1000)
    b, se = ta.cluster_ols(y, np.column_stack([np.ones(1000), x]), g)
    assert abs(b[1] - 0.5) < 3 * se[1] and se[0] > se[1]


def test_beta_speed_grows_with_loading_drift():
    slow = ta.beta_speed(*_xm(0.0))["sd_yearly_change_true"]
    fast = ta.beta_speed(*_xm(0.01))["sd_yearly_change_true"]
    assert fast > slow + 0.05


def _xm(drift):
    p, u, f, B, _ = ta.simulate(T=1600, N=60, loading_drift=drift, seed=8)
    return p.ret.values - p.rf.values[:, None], f[:, 0]


def test_excess_share_is_five_percent_for_a_null_like_sample():
    rng = np.random.default_rng(9)
    dates = np.repeat(pd.date_range("2000-01-31", periods=40, freq="ME"), 500)
    t = pd.DataFrame({"date": np.r_[dates, dates, np.full(20000, np.datetime64("NaT"))],
                      "kind": ["real"] * 20000 + ["sign_flip"] * 20000 + ["random_walk"] * 20000,
                      "z": rng.standard_normal(60000)})
    r = ta.excess_share(t, "z")
    real = r[(r.data == "real") & (r.null == "sign_flip")].share_above.iloc[0]
    assert abs(real - 0.05) < 0.01


def _synthetic_crsp(leak=0.0, seed=10):
    """A small market in the CRSP layout, residualized by the pipeline (k = true number of factors)."""
    from residual_reversion.factor_residuals import two_stage_residuals
    p, u, f, B, _ = ta.simulate(T=900, N=150, n_industries=3, n_style=1, seed=seed)
    dY = two_stage_residuals(p, 5)[0].values.astype(np.float64)
    mkt = (p.market - p.rf).values
    dY = dY + leak * mkt[:, None]                       # planted leakage: a common loading error on the market
    x = p.ret.values - p.rf.values[:, None]
    return p.ret.index, x, mkt, p.eligible.values, dY


def test_fixed_basis_lagged_residual_tracks_the_pipeline_and_intercept_kills_drift():
    dates, x, mkt, elig, dY = _synthetic_crsp()
    wins = ta.fixed_basis_windows(dates, x, mkt, elig, dY, every=2, k=5)
    assert len(wins) >= 5
    w = wins[0]
    assert np.corrcoef(w["lagged"].ravel(), w["pipeline"].ravel())[0, 1] > 0.9
    assert np.allclose(w["in_window_intercept"].sum(0), 0, atol=1e-10)
    r4, r5 = ta.t4_t5(wins)
    zi = r4[(r4.version == "in_window_intercept") & (r4.stat == "z_drift")]
    assert zi.share_above_flip_q95.iloc[0] < 0.01
    assert set(r5.columns) >= {"corr", "mean_diff_a_minus_b"}


def test_fingerprint_finds_planted_leakage_and_not_in_the_null():
    dates, x, mkt, elig, dY = _synthetic_crsp(leak=0.3)
    wins = ta.fixed_basis_windows(dates, x, mkt, elig, dY, every=1, k=5)
    a, b, c = ta.t6(wins)
    m = c[(c.spec == "market") & (c.term == "cum_mkt")].set_index("kind")
    assert abs(m.loc["real", "coef"] - 0.3) < 3 * m.loc["real", "se"] + 0.05
    assert abs(m.loc["sign_flip", "coef"]) < 3 * m.loc["sign_flip", "se"]
