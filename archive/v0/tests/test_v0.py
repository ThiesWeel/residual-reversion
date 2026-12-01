"""v0 tests (archived, not collected by pytest). They import the archived ou_judge package."""
import numpy as np
import pandas as pd
import pytest

from ou_judge.config import Config
from ou_judge.features import feature_groups, window_features
from ou_judge.ou import ar1_fit, judgement
from ou_judge.residuals import loading_drift, rolling_pca_residuals, subspace_drift

CFG = Config()


def simulate_ou(T, b=0.95, sig=0.01, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = 0.001 + b * y[t - 1] + sig * rng.standard_normal()
    return y


def test_ar1_matches_lstsq():
    w = simulate_ou(300)[None, :]
    fit = ar1_fit(w)
    X = np.c_[np.ones(299), w[0, :-1]]
    coef, *_ = np.linalg.lstsq(X, w[0, 1:], rcond=None)
    assert np.allclose([fit["a"][0], fit["b"][0]], coef)


def test_ar1_recovers_b():
    w = simulate_ou(20000, b=0.9)[None, :]
    assert abs(ar1_fit(w)["b"][0] - 0.9) < 0.01


@pytest.mark.parametrize("c,d", [(3.7, -2.0), (0.01, 5.0)])
def test_judgement_affine_invariant(c, d):
    Y = np.cumsum(np.random.default_rng(2).standard_normal(500)) * 0.01 + simulate_ou(500)
    J1, m1, _ = judgement(Y, 60, 5)
    J2, m2, _ = judgement(c * Y + d, 60, 5)
    ok = np.isfinite(J1)
    assert ok.sum() > 0
    assert np.allclose(J1[ok], J2[ok], atol=1e-8)
    assert np.allclose(m1[ok], m2[ok])


def test_judgement_positive_on_true_ou():
    Y = simulate_ou(5000, b=0.8)
    J, _, _ = judgement(Y, 126, 5)
    assert np.nanmean(J) > 0


def test_judgement_only_uses_window_and_future():
    Y = simulate_ou(400)
    J, _, _ = judgement(Y, 60, 5)
    Y2 = Y.copy()
    Y2[200:] += 1.0  # changes everything from 200 on
    J2, _, _ = judgement(Y2, 60, 5)
    # J_t needs Y up to t+5, so J_t is unchanged for t + 5 < 200
    assert np.allclose(J[:195], J2[:195], equal_nan=True)


def test_subspace_drift_identities():
    r, rf = random_panel()
    res = rolling_pca_residuals(r, rf, 100, 3)
    t, lag = 300, 20
    A, B = res.V[t].astype(float), res.V[t - lag].astype(float)
    PA, PB = A @ A.T, B @ B.T
    sd = subspace_drift(res.V, lag)
    assert np.isclose(sd[f"proj_drift_{lag}"].values[t], np.linalg.norm(PA - PB), atol=1e-5)
    ld = loading_drift(res.V, lag)
    assert np.allclose(ld[t], np.linalg.norm(PA - PB, axis=0), atol=1e-5)


def _feats(Y):
    T = len(Y)
    return window_features(Y, np.zeros(T) + 0.01, np.diff(Y, prepend=Y[0]), 60, CFG)


def test_features_are_causal():
    Y = simulate_ou(400) + np.cumsum(np.random.default_rng(3).standard_normal(400)) * 0.002
    f1 = _feats(Y)
    Y2 = Y.copy()
    Y2[250:] *= 3.0
    f2 = _feats(Y2)
    for name in f1:
        assert np.allclose(f1[name][:250], f2[name][:250], equal_nan=True), name


def test_g1_g2_affine_invariant():
    Y = simulate_ou(400, b=0.97) + np.cumsum(np.random.default_rng(4).standard_normal(400)) * 0.003
    f1, f2 = _feats(Y), _feats(2.5 * Y - 1.0)
    groups = feature_groups(CFG)
    for name in groups["G1"] + groups["G2"]:
        a, b = f1[name], f2[name]
        ok = np.isfinite(a)
        assert np.allclose(a[ok], b[ok], rtol=1e-6, atol=1e-8), name


def test_newey_west_lag0_is_iid_t():
    from ou_judge.judges import newey_west_t
    x = np.random.default_rng(5).standard_normal(500) + 0.1
    iid = x.mean() / (x.std() / np.sqrt(len(x)))
    assert np.isclose(newey_west_t(x, 0), iid)


def test_block_bootstrap_identical_scores_is_zero():
    from ou_judge.judges import block_bootstrap_diff
    rng = np.random.default_rng(6)
    n_dates, n = 60, 10
    df = pd.DataFrame({"date": np.repeat(pd.bdate_range("2020-01-01", periods=n_dates), n),
                       "J_per_day": rng.standard_normal(n_dates * n)})
    df["y_bin"] = (df["J_per_day"] > 0).astype(int)
    s = df["J_per_day"].values + rng.standard_normal(len(df))
    res = block_bootstrap_diff(df, s, s, "auc", block=5, n_boot=20)
    assert res["diff"] == 0 and res["ci_lo"] == 0 and res["ci_hi"] == 0


def test_stake_equals_forecast_departure():
    from ou_judge.analysis import stake
    Y = simulate_ou(300, b=0.9)
    w = Y[None, -60:]
    fit = ar1_fit(w)
    a, b, sig = fit["a"][0], fit["b"][0], np.sqrt(fit["sig2"][0])
    mu, sig_eq = a / (1 - b), sig / np.sqrt(1 - b ** 2)
    s = (w[0, -1] - mu) / sig_eq
    departure = abs(a + b * w[0, -1] - w[0, -1]) / sig
    assert np.isclose(stake(pd.DataFrame({"b_hat": [b], "s_score": [s]})).iloc[0], departure)


def test_ols_b_biased_down_under_random_walk():
    from ou_judge.analysis import b_hat_under_random_walk
    b = b_hat_under_random_walk(60, n_sims=4000)
    assert 0.85 < np.median(b) < 0.95  # Dickey-Fuller bias roughly 1 - 5.5 / W


def _ctx():
    from ou_judge.variants import Context
    r, rf = random_panel(T=500, N=12)
    res = rolling_pca_residuals(r, rf, 100, 3)
    return Context(Y=res.Y.values, x=res.excess.values, dates=res.Y.index,
                   tickers=list(r.columns), pca_window=100, k=3)


def test_plain_variant_matches_v0_target():
    from ou_judge.variants import fit
    ctx = _ctx()
    J, _, _ = judgement(ctx.Y[:, 0], 60, 5)
    for t in (250, 300, 400):
        f = fit(ctx, 0, t, 60, 5, "plain")
        assert np.isclose(f.J, J[t])


def test_al_residual_ends_at_zero_in_window():
    from ou_judge.variants import fit
    ctx = _ctx()
    f = fit(ctx, 2, 300, 60, 5, "al")
    assert abs(f.level_win[-1]) < 1e-12


def test_detrended_removes_a_pure_trend():
    from ou_judge.variants import Context, fit
    ctx = _ctx()
    T = len(ctx.dates)
    Y = ctx.Y.copy()
    Y[:, 0] = 0.01 * np.arange(T) + 0.001 * simulate_ou(T, b=0.5)
    ctx2 = Context(Y=Y, x=ctx.x, dates=ctx.dates, tickers=ctx.tickers, pca_window=100, k=3)
    # a trend makes the plain fit look like a unit root; the detrended fit sees the OU part
    assert fit(ctx2, 0, 300, 60, 5, "plain").b > 0.95
    assert fit(ctx2, 0, 300, 60, 5, "detrended").b < 0.8


def test_daily_fits_match_direct_fit():
    from ou_judge.trades import daily_fits
    Y = simulate_ou(300, b=0.9)
    f = daily_fits(Y, 60)
    t = 200
    fit = ar1_fit(Y[None, t - 59:t + 1])
    a, b = fit["a"][0], fit["b"][0]
    mu, seq = a / (1 - b), np.sqrt(fit["sig2"][0] / (1 - b ** 2))
    assert np.isclose(f["s"][t], (Y[t] - mu) / seq)


def test_frozen_exit_on_return_to_mean():
    from ou_judge.trades import simulate
    T = 200
    fits = pd.DataFrame({"s": np.zeros(T), "mu": np.zeros(T), "sigma_eq": np.ones(T), "sd_d": np.ones(T)})
    Y = np.zeros(T)
    fits.loc[100, "s"] = 2.0          # entry signal: far above the mean, so sell
    Y[100:107] = 2.0
    Y[107:] = 0.1                     # back inside +-0.5 on day 107
    tr = simulate(Y, fits, entry=1.5, exit=0.5, cap=60)
    assert len(tr) == 1
    assert tr[0]["side"] == -1 and tr[0]["hold_frozen"] == 7
    assert np.isclose(tr[0]["ret_frozen"], -1 * (0.1 - 2.0))


def test_trade_features_are_causal():
    from ou_judge.trade_features import stock_daily
    rng = np.random.default_rng(9)
    T = 400
    idx = pd.bdate_range("2010-01-01", periods=T)
    Y = pd.Series(simulate_ou(T, b=0.95) + np.cumsum(rng.standard_normal(T)) * 0.003, idx)
    x = pd.Series(rng.standard_normal(T) * 0.01, idx)
    dY = Y.diff()
    r2 = pd.Series(rng.uniform(0.3, 0.6, T), idx)
    C = pd.Series(100 * np.exp(np.cumsum(rng.standard_normal(T) * 0.01)), idx)
    ohlcv = {"Open": pd.DataFrame({"A": C * 1.001}), "High": pd.DataFrame({"A": C * 1.01}),
             "Low": pd.DataFrame({"A": C * 0.99}), "Close": pd.DataFrame({"A": C}),
             "Volume": pd.DataFrame({"A": pd.Series(rng.uniform(1e6, 2e6, T), idx)})}
    f1 = stock_daily(Y, x, dY, r2, ohlcv, "A", 60, CFG)
    cut = 300
    Y2, x2, C2 = Y.copy(), x.copy(), C.copy()
    Y2.iloc[cut + 1:] += 5.0; x2.iloc[cut + 1:] *= 3; C2.iloc[cut + 1:] *= 2
    ohlcv2 = {k: v.copy() for k, v in ohlcv.items()}
    for k in ("Open", "High", "Low", "Close"):
        ohlcv2[k].iloc[cut + 1:] *= 2
    f2 = stock_daily(Y2, x2, Y2.diff(), r2, ohlcv2, "A", 60, CFG)
    pd.testing.assert_frame_equal(f1.iloc[:cut + 1], f2.iloc[:cut + 1])


def test_load_ohlcv_adjusts_for_splits(tmp_path):
    from ou_judge.data import load_ohlcv
    crsp_db(tmp_path / "c.duckdb")
    index = pd.to_datetime(["2010-01-04", "2010-01-05", "2010-01-06"])
    o = load_ohlcv([4], index, tmp_path / "c.duckdb")
    assert np.allclose(o["Close"][4].values, [1.0, 1.0, 1.0])       # zero total return through the split
    assert np.allclose(o["Open"][4].values, [1.0, 1.02, 1.0])       # 51 / 50, no false gap from the split
    assert np.allclose(o["Volume"][4].values, [20.0, 20.0, 20.0])   # in post-split shares
