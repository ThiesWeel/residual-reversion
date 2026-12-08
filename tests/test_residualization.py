"""Residualization: the closed-form PCA residual, causality, and the two-stage panel version."""
import numpy as np
import pandas as pd

from residual_reversion.residuals import rolling_pca_residuals


def random_panel(T=400, N=12, seed=1):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((T, 2)) * 0.01
    load = rng.standard_normal((N, 2))
    r = f @ load.T + 0.01 * rng.standard_normal((T, N))
    idx = pd.bdate_range("2010-01-01", periods=T)
    return pd.DataFrame(r, idx, [f"S{i}" for i in range(N)]), pd.Series(1e-4, idx)


def test_closed_form_equals_regression_on_pc_scores():
    r, rf = random_panel()
    L, k = 100, 3
    res = rolling_pca_residuals(r, rf, L, k)
    t = 250
    x = (r.values - rf.values[:, None])
    X = x[t - L:t]
    m, s = X.mean(0), X.std(0)
    Z = (X - m) / s
    lam, vec = np.linalg.eigh(Z.T @ Z / L)
    Vk = vec[:, ::-1][:, :k]
    F = Z @ Vk
    Ft = ((x[t] - m) / s) @ Vk
    for i in range(r.shape[1]):
        coef, *_ = np.linalg.lstsq(np.c_[np.ones(L), F], X[:, i], rcond=None)
        r_hat = rf.values[t] + coef[0] + Ft @ coef[1:]
        expected = np.log1p(r.values[t, i]) - np.log1p(r_hat)
        assert np.isclose(res.dY.values[t, i], expected)


def test_residuals_are_causal():
    r, rf = random_panel()
    full = rolling_pca_residuals(r, rf, 100, 3)
    cut = rolling_pca_residuals(r.iloc[:300], rf.iloc[:300], 100, 3)
    assert np.allclose(full.dY.values[:300], cut.dY.values, equal_nan=True)
    assert np.allclose(full.market.values[:300], cut.market.values, equal_nan=True)


def test_two_stage_matches_rolling_pca_on_a_complete_panel():
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.universe import balanced_panel
    ret, rf = random_panel(T=320, N=30)
    dY, _ = two_stage_residuals(balanced_panel(ret, rf, ret.mean(axis=1)), k=3, window=100)
    old = rolling_pca_residuals(ret, rf, 100, 3).dY
    assert np.allclose(dY.values[100:], old.values[100:], atol=1e-5)


def test_two_stage_gives_a_new_stock_a_regression_on_the_factors():
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.universe import balanced_panel
    ret, rf = random_panel(T=320, N=30)
    ret = ret.copy()
    ret.iloc[:200, 0] = np.nan                              # listed on day 200
    panel = balanced_panel(ret, rf, ret.mean(axis=1))
    dY, spec = two_stage_residuals(panel, k=3, window=100, min_obs=50)
    assert dY.iloc[:250, 0].isna().all()                    # fewer than 50 days of history before day 250
    assert dY.iloc[250:300, 0].notna().all() and spec["n_other"].iloc[250] == 1
    assert dY.iloc[300:, 0].notna().all() and spec["n_other"].iloc[300] == 0   # in the core from day 300
    # day 260 by hand: factors from the 29 core stocks, OLS of the new stock on its 60 days
    from residual_reversion.factor_residuals import fit_window
    t = 260
    x = ret.values - rf.values[:, None]
    fit = fit_window(x[t - 100:t], np.arange(1, 30), 3)
    F = fit.Z @ fit.V
    coef = np.linalg.lstsq(np.column_stack([np.ones(60), F[40:]]), x[t - 60:t, 0], rcond=None)[0]
    Ft = fit.V.T @ ((x[t, 1:] - fit.m) / fit.s)
    r_hat = rf.values[t] + coef[0] + coef[1:] @ Ft
    assert np.isclose(dY.iloc[t, 0], np.log1p(ret.iloc[t, 0]) - np.log1p(r_hat), atol=1e-6)


def test_two_stage_is_causal_and_keeps_delisting_return():
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.universe import balanced_panel
    ret, rf = random_panel(T=320, N=30)
    ret = ret.copy()
    ret.iloc[250, 5] = -0.9
    ret.iloc[251:, 5] = np.nan                               # delists on day 250
    a, _ = two_stage_residuals(balanced_panel(ret, rf, ret.mean(axis=1)), k=3, window=100)
    assert a.iloc[250, 5] < -1.5 and a.iloc[251:, 5].isna().all()
    changed = ret.copy()
    changed.iloc[301:, 7] += 0.05
    b, _ = two_stage_residuals(balanced_panel(changed, rf, changed.mean(axis=1)), k=3, window=100)
    assert np.array_equal(a.values[:301], b.values[:301], equal_nan=True)


def test_two_stage_intercept_variants():
    """intercept: 'trailing' is the default; 'none' drops the window mean; 'expanding' uses all days before t."""
    import pytest
    from residual_reversion.factor_residuals import fit_window, two_stage_residuals
    from residual_reversion.universe import balanced_panel
    ret, rf = random_panel(T=320, N=30)
    panel = balanced_panel(ret, rf, ret.mean(axis=1))
    default, _ = two_stage_residuals(panel, k=3, window=100)
    trailing, _ = two_stage_residuals(panel, k=3, window=100, intercept="trailing")
    none, _ = two_stage_residuals(panel, k=3, window=100, intercept="none")
    expanding, _ = two_stage_residuals(panel, k=3, window=100, intercept="expanding")
    assert np.array_equal(default.values, trailing.values, equal_nan=True)
    t, i = 260, 4
    x = ret.values - rf.values[:, None]
    fit = fit_window(x[t - 100:t], np.arange(30), 3)
    factor_part = fit.s[i] * (fit.V[i] @ (fit.V.T @ ((x[t] - fit.m) / fit.s)))
    for dY, a in ((trailing, fit.m[i]), (none, 0.0), (expanding, x[:t, i].mean())):
        expected = np.log1p(ret.iloc[t, i]) - np.log1p(rf.iloc[t] + a + factor_part)
        assert np.isclose(dY.iloc[t, i], expected, atol=1e-6)
    with pytest.raises(ValueError):
        two_stage_residuals(panel, k=3, window=100, intercept="median")
