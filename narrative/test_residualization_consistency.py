"""Tests for narrative/residualization_consistency.py (written by Claude). Run: pytest narrative"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "environment")]
import detrend
import envlib
import residualization_consistency as rc


def _market(T=1500, burst=(900, 940), seed=0):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal(T) * 0.01
    m[burst[0]:burst[1]] *= 4
    return pd.bdate_range("2000-01-03", periods=T), m


def test_regimes_flag_burst_after_and_calm_and_are_causal():
    dates, m = _market()
    reg = rc.market_regimes(dates, m)
    assert reg.burst_day.iloc[905:940].mean() > 0.8
    assert reg.after_burst.iloc[985] and not reg.calm_before.iloc[985]          # 45 days after the start
    assert reg.calm_before.iloc[850] and not reg.after_burst.iloc[850]
    assert not (reg.after_burst & reg.calm_before).any()
    m2 = m.copy()
    m2[1000:] *= 5                                                               # change only the future
    reg2 = rc.market_regimes(dates, m2)
    assert reg.iloc[:1000].equals(reg2.iloc[:1000])


def test_market_residuals_match_ols():
    rng = np.random.default_rng(1)
    mkt = rng.standard_normal(200) * 0.01
    x = 1.3 * mkt[:, None] + rng.standard_normal((200, 3)) * 0.01
    e = rc.market_residuals(x, mkt)
    t = 150
    xs, ms = x[t - 60:t, 0], mkt[t - 60:t]
    beta = np.cov(xs, ms, bias=True)[0, 1] / ms.var()
    assert np.isclose(e[t, 0], x[t, 0] - beta * mkt[t])


def test_window_features_match_the_direct_fit():
    rng = np.random.default_rng(2)
    dY = rng.standard_normal((400, 10)) * 0.01
    idx = np.array([200, 300])
    f = rc.window_features(dY, idx, chunk=4)
    win = dY[300 - 59:301]
    ref = detrend.window_ou_detrended(win, trend="local")
    assert np.allclose(f["phi"][1], ref["phi"], atol=1e-6)
    assert np.allclose(f["resid_vol"][1], win.std(0, ddof=1), atol=1e-6)
    e_ou, e_rw, _ = detrend.ou_errors_detrended(dY, 60, 5, "local")
    assert np.allclose(f["skill20"][0], envlib.skill(e_ou, e_rw, 20, 5)[200], equal_nan=True, atol=1e-6)


def test_simulate_regimes_shifts_only_inside_bursts():
    panel, u, f, B, mask = rc.simulate_regimes(T=1000, N=40, bursts=(500,), burst_len=30, seed=3)
    assert mask[500:530].all() and mask.sum() == 30
    assert np.allclose(B[499], B[531]) and not np.allclose(B[499], B[510])
    x = panel.ret.values - panel.rf.values[:, None]
    assert np.allclose(x - np.einsum("tnk,tk->tn", B, f), u)


def test_identical_methods_agree_fully():
    rng = np.random.default_rng(4)
    e = rng.standard_normal((1000, 60)) * 0.01
    dates, m = _market(1000, (600, 640))
    reg = rc.market_regimes(dates, m)
    idx = np.arange(320, 1000, 5)
    out, per = rc.r2({"a": e, "b": e.copy()}, reg, idx, dates, "test")
    assert np.allclose(per.rank_corr_phi, 1.0)


def test_oracle_shows_no_history_dependence():
    panel, u, f, B, mask = rc.simulate_regimes(T=2000, N=120, bursts=(700, 1200, 1700), seed=5)
    dates = panel.ret.index
    reg = rc.market_regimes(dates, f[:, 0])
    idx = np.arange(320, 2000, 5)
    res = rc.r1(rc.window_features(u, idx), reg, idx, dates, label="oracle", Xs=(60,))
    for r in res[res.feature.isin(["phi", "z_gamma"])].itertuples():
        assert r.lo90 - 0.02 < 0 < r.hi90 + 0.02          # interval covers zero (with a small margin)


def test_r0_collects_existing_evidence():
    if not (rc.RES / "dependence_spectrum.csv").exists():
        return
    r = rc.r0()
    assert len(r) >= 8 and r.key_number.str.len().min() > 5
