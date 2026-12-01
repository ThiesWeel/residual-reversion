"""The synthetic market, the residualization family and the per-window OU fit."""
import numpy as np
import pandas as pd

from residual_reversion.residualizers import collect_residuals as collect
from residual_reversion.synthetic import simulate_market


KW = dict(window=100, ks=(1, 3, 12), k_fast=3, fast_windows=(40, 150), ewma_half_life=30, al=(3, 40))


def test_synthetic_market_plants_the_stated_reversion():
    from residual_reversion.reversion import fit_two_component, variance_ratios
    sm = simulate_market(T=3000, N=200, ou_share=0.3, b=0.7, seed=1)
    qs = np.arange(1, 31)
    est = fit_two_component(qs, variance_ratios(sm.idio.values / sm.idio.std().values, qs))
    assert abs(est["pi"] - 0.3) < 0.05 and abs(est["b"] - 0.7) < 0.1
    x = sm.panel.ret.values - sm.panel.rf.values[:, None]
    assert np.allclose(x - sm.idio.values, np.einsum("tnk,tk->tn", sm.loadings, sm.factors.values))


def test_pca_methods_equal_two_stage_residuals_on_core_stocks():
    from residual_reversion.factor_residuals import two_stage_residuals
    sm = simulate_market(T=260, N=60, seed=2)
    res = collect(sm.panel, **KW)
    ref, _ = two_stage_residuals(sm.panel, k=3, window=100)
    ok = np.isfinite(res["pca3"])
    assert ok[100:].all()
    assert np.allclose(res["pca3"][ok], ref.values[ok], atol=1e-5)
    assert np.allclose(res["raw"][ok], (np.log1p(sm.panel.ret.values) - np.log1p(sm.panel.rf.values)[:, None])[ok],
                       atol=1e-6)


def test_all_methods_are_causal():
    sm = simulate_market(T=260, N=60, seed=3)
    a = collect(sm.panel, **KW)
    sm.panel.ret.iloc[200:, :] += 0.03 * np.random.default_rng(0).standard_normal((60, 60))
    sm.panel.market.iloc[200:] += 0.02
    b = collect(sm.panel, **KW)
    for name in a:
        assert np.array_equal(a[name][:200], b[name][:200], equal_nan=True), name


def test_the_right_residualization_recovers_the_true_idiosyncratic_return():
    # 12 true factors, a long window and many stocks: then the true k is best, and too few or too
    # many factors are worse. (With a short window and few stocks it is not: estimation error wins.)
    sm = simulate_market(T=450, N=300, n_industries=8, n_style=3, idio_vol=0.008, seed=4)
    res = collect(sm.panel, window=250, ks=(1, 6, 12, 30), k_fast=12, fast_windows=(63,), ewma_half_life=60)
    u = sm.idio.values
    def corr(name):
        e = res[name][250:]
        return np.corrcoef(e[np.isfinite(e)], u[250:][np.isfinite(e)])[0, 1]
    assert corr("pca12") > corr("pca6") > corr("pca1") > corr("raw")
    assert corr("pca12") > corr("pca30")
    assert corr("pca12") > 0.93 and corr("raw") < 0.6


def test_window_ou_matches_ols_and_its_formulas():
    from residual_reversion.dependence import window_ou
    rng = np.random.default_rng(5)
    dY = rng.standard_normal((60, 4)) * 0.01
    ahead = rng.standard_normal((5, 4)) * 0.01
    out = window_ou(dY, ahead)
    Y = np.cumsum(dY, axis=0)
    for i in range(4):
        b, a = np.polyfit(Y[:-1, i], Y[1:, i], 1)
        assert np.isclose(out["b"][i], b)
        if 0 < b < 1:
            assert np.isclose(out["half_life"][i], np.log(2) / -np.log(b))
            m = a / (1 - b)
            assert np.isclose(out["err_ou"][i], (ahead[:, i].sum() - (m + b ** 5 * (Y[-1, i] - m) - Y[-1, i])) ** 2)
    # a strongly reverting spread far above its mean gives a short signal
    o = np.zeros(61)
    e = rng.standard_normal(61) * 0.01
    for t in range(1, 61):
        o[t] = 0.7 * o[t - 1] + e[t]
    o[-1] = o[:-1].mean() + 6 * o.std()
    res = window_ou(np.diff(o)[:, None])
    assert res["admissible"][0] and res["signal"][0] == -1


def test_agreement_of_identical_and_of_opposite_signals():
    from residual_reversion.dependence import agreement
    a = {"b": np.array([0.1, 0.5, 0.9, 0.3]), "admissible": np.array([True, True, False, True]),
         "signal": np.array([1, -1, 0, 0])}
    same = agreement(a, a)
    assert np.isclose(same["rank_corr_b"], 1) and same["jaccard_admissible"] == 1 and same["signal_same"] == 1
    flipped = dict(a, signal=-a["signal"])
    assert agreement(a, flipped)["signal_opposite"] == 1


def test_avellaneda_lee_pca_and_long_window_by_hand():
    from residual_reversion.factor_residuals import fit_window
    sm = simulate_market(T=260, N=60, seed=6)
    res = collect(sm.panel, **KW)
    x = sm.panel.ret.values - sm.panel.rf.values[:, None]
    t, core = 230, np.arange(60)
    fit = fit_window(x[t - 100:t], core, 12)
    F = fit.Z[-40:] @ fit.V[:, :3]
    Ft = fit.V[:, :3].T @ ((x[t] - fit.m) / fit.s)
    for i in (0, 17):
        coef = np.linalg.lstsq(np.column_stack([np.ones(40), F]), x[t - 40:t, i], rcond=None)[0]
        expect = np.log1p(sm.panel.ret.values[t, i]) - np.log1p(sm.panel.rf.values[t] + coef[0] + coef[1:] @ Ft)
        assert np.isclose(res["pca3_al"][t, i], expect, atol=1e-6)
    # the 150 day window starts only once 150 days of history exist, and then uses all of them
    assert np.isnan(res["pca3_L150"][:150]).all() and np.isfinite(res["pca3_L150"][150:]).all()
    fit150 = fit_window(x[t - 150:t], core, 3)
    z = (x[t] - fit150.m) / fit150.s
    assert np.isclose(res["pca3_L150"][t, 5], np.log1p(sm.panel.ret.values[t, 5])
                      - np.log1p(sm.panel.rf.values[t] + fit150.m[5] + fit150.s[5] * (fit150.V[5] @ (fit150.V.T @ z))), atol=1e-6)


def test_sector_regression_uses_a_leave_one_out_cap_weighted_index():
    sm = simulate_market(T=200, N=80, n_industries=4, seed=8)
    kw = dict(KW, window=100, sector_window=60)
    a = collect(sm.panel, **kw)["sector_beta"]
    t, i = 150, 3
    # by hand: index of stock i's industry without stock i, weights = cap of the day before
    x = sm.panel.ret.values - sm.panel.rf.values[:, None]
    capl = np.vstack([np.full((1, 80), np.nan), sm.panel.cap.values[:-1]])
    g = sm.panel.industry[0]
    peers = (g == g[i]) & (np.arange(80) != i)
    idx = (capl[:, peers] * x[:, peers]).sum(1) / capl[:, peers].sum(1)
    b, c = np.polyfit(idx[t - 60:t], x[t - 60:t, i], 1)
    expect = np.log1p(sm.panel.ret.values[t, i]) - np.log1p(sm.panel.rf.values[t] + c + b * idx[t])
    assert np.isclose(a[t, i], expect, atol=1e-6)
    # its own return today does not enter its own index
    sm.panel.ret.iloc[t, i] += 0.05
    b2 = collect(sm.panel, **kw)["sector_beta"]
    assert np.isclose(b2[t, i] - a[t, i], np.log1p(sm.panel.ret.values[t, i]) - np.log1p(sm.panel.ret.values[t, i] - 0.05), atol=1e-6)


def test_factor_count_rules_on_clean_and_on_fat_tailed_noise():
    from residual_reversion.factor_count import all_counts
    rng = np.random.default_rng(0)
    def eig(X):
        Z = (X - X.mean(0)) / X.std(0)
        return np.sort(np.linalg.eigvalsh(Z @ Z.T / len(Z)))[::-1]
    N, T = 600, 252
    for r in (5, 12):
        X = rng.standard_normal((T, r)) @ (0.6 * rng.standard_normal((N, r))).T + rng.standard_normal((T, N))
        assert set(all_counts(eig(X), N, T).values()) == {r}            # every rule finds clean factors
    assert all_counts(eig(rng.standard_normal((T, N))), N, T)["k_onatski"] == 0
    # fat tails and volatility clustering widen the noise bulk: Marchenko-Pastur counts too many,
    # Onatski's edge estimate adapts to it (5 true factors, Student t noise, a common volatility path)
    mp, on = [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        vol = np.exp(np.cumsum(rng.standard_normal(T) * 0.15))[:, None]
        X = vol * (rng.standard_normal((T, 5)) @ (0.6 * rng.standard_normal((N, 5))).T + rng.standard_t(3, (T, N)))
        c = all_counts(eig(X), N, T)
        mp.append(c["k_mp"]); on.append(c["k_onatski"])
    assert np.mean(mp) > 12 and on == [5] * 5
