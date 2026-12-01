"""Tests for narrative/detrend.py (written by Claude). Run: pytest narrative

1. Without a trend, the new code reproduces dependence.window_ou and envlib.ou_errors exactly.
2. The rolling fit equals the direct window fit, and both equal a plain least squares solve.
3. A planted trend and phi are recovered on synthetic data.
4. The fit is causal: nothing after the window end changes it.
5. D1 (a) joint and D1 (c) local give nearly the same phi.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "environment")]
import detrend
import envlib
from residual_reversion.dependence import window_ou


def trend_ou(T, n, phi, gamma, sd=0.01, seed=0):
    """Daily residuals whose cumulative sum is gamma t plus an AR(1) with coefficient phi."""
    rng = np.random.default_rng(seed)
    x = np.zeros((T + 1, n))
    e = rng.standard_normal((T + 1, n)) * sd
    for t in range(1, T + 1):
        x[t] = phi * x[t - 1] + e[t]
    return gamma + np.diff(x, axis=0)


def test_none_matches_window_ou():
    rng = np.random.default_rng(0)
    dY, ahead = rng.standard_normal((60, 40)) * 0.01, rng.standard_normal((5, 40)) * 0.01
    ref, new = window_ou(dY, ahead), detrend.window_ou_detrended(dY, ahead, trend="none")
    for k in ref:
        assert np.allclose(np.nan_to_num(ref[k], posinf=1e9), np.nan_to_num(new[k], posinf=1e9)), k


def test_none_matches_ou_errors():
    rng = np.random.default_rng(1)
    dY = rng.standard_normal((300, 7)) * 0.01
    dY[50:55, 2] = np.nan
    ref = envlib.ou_errors(dY)
    for carry in (False, True):                      # carry has no effect without a trend
        new = detrend.ou_errors_detrended(dY, trend="none", carry=carry)
        for r, x in zip(ref, new):
            assert np.array_equal(np.isnan(r), np.isnan(x))
            assert np.allclose(r[np.isfinite(r)], x[np.isfinite(x)])


@pytest.mark.parametrize("trend", ["local", "joint"])
@pytest.mark.parametrize("carry", [False, True])
def test_rolling_matches_window(trend, carry):
    dY = trend_ou(400, 6, 0.9, 0.002, seed=2)
    dY[100:104, 3] = np.nan
    w, h = 60, 5
    f = detrend.fit_rolling(dY, w, h, trend, carry)
    for d in (59, 140, 250, 394):
        win, ahead = dY[d - w + 1:d + 1], dY[d + 1:d + 1 + h]
        ok = np.isfinite(win[1:]).all(0) & np.isfinite(ahead).all(0)
        win = np.nan_to_num(win)                         # the first increment only sets the level
        ref = detrend.window_ou_detrended(win[:, ok], ahead[:, ok], trend, carry)
        assert np.allclose(f["phi"][d, ok], ref["phi"])
        assert np.allclose(f["trend"][d, ok], ref["trend"])
        assert np.allclose(f["level_gap"][d, ok], ref["level_gap"])
        assert np.allclose(f["pred"][d, ok], ref["pred"])
        assert np.allclose(f["err_ou"][d, ok], ref["err_ou"])
        assert np.all(np.isnan(f["err_ou"][d, ~ok]))


def test_window_matches_lstsq():
    dY = trend_ou(126, 5, 0.85, -0.001, seed=3)
    Y = np.cumsum(dY, axis=0)
    loc = detrend.window_ou_detrended(dY, trend="local")
    jnt = detrend.window_ou_detrended(dY, trend="joint")
    t = np.arange(126.0)
    for i in range(5):
        (alpha, gamma), *_ = np.linalg.lstsq(np.column_stack([np.ones(126), t]), Y[:, i], rcond=None)
        z = Y[:, i] - alpha - gamma * t
        (_, phi), *_ = np.linalg.lstsq(np.column_stack([np.ones(125), z[:-1]]), z[1:], rcond=None)
        assert np.isclose(loc["trend"][i], gamma) and np.isclose(loc["phi"][i], phi)
        X = np.column_stack([np.ones(125), t[1:], Y[:-1, i]])
        (_, c, phi_j), *_ = np.linalg.lstsq(X, Y[1:, i], rcond=None)
        assert np.isclose(jnt["phi"][i], phi_j) and np.isclose(jnt["trend"][i], c / (1 - phi_j))


@pytest.mark.parametrize("trend", ["local", "joint"])
def test_recovers_planted_trend_and_phi(trend):
    dY = trend_ou(5000, 20, 0.8, 0.003, seed=4)          # long windows: estimates near the truth
    o = detrend.window_ou_detrended(dY, trend=trend)
    assert abs(np.median(o["phi"]) - 0.8) < 0.02
    assert abs(np.median(o["trend"]) - 0.003) < 0.0003
    plain = detrend.window_ou_detrended(dY, trend="none")
    assert np.median(plain["phi"]) > 0.95                 # without detrending the trend hides the reversion


@pytest.mark.parametrize("trend", ["none", "local", "joint"])
def test_causal(trend):
    dY = trend_ou(300, 4, 0.9, 0.001, seed=5)
    d = 200
    f = detrend.fit_rolling(dY, 60, 5, trend, carry=True)
    later = dY.copy()
    later[d + 1:] = np.random.default_rng(9).standard_normal(later[d + 1:].shape)
    g = detrend.fit_rolling(later, 60, 5, trend, carry=True)
    for k in ("phi", "trend", "level_gap", "pred"):
        assert np.allclose(f[k][:d + 1], g[k][:d + 1], equal_nan=True), k
    assert not np.allclose(f["move"][d], g["move"][d])    # only the outcome changes
    earlier = dY.copy()                                   # data before the window only shifts the level
    earlier[:d - 70] *= 3.0
    e = detrend.fit_rolling(earlier, 60, 5, trend, carry=True)
    for k in ("phi", "trend", "level_gap", "pred"):
        assert np.allclose(f[k][d], e[k][d]), k


def test_joint_and_local_agree():
    dY = trend_ou(126 * 200, 30, 0.85, 0.001, seed=6)
    phis = {}
    for trend in ("local", "joint"):
        f = detrend.fit_rolling(dY, 126, 5, trend)
        phis[trend] = f["phi"][125::126].ravel()          # non overlapping windows
    a, c = phis["joint"], phis["local"]
    assert np.corrcoef(a, c)[0, 1] > 0.97
    assert np.median(np.abs(a - c)) < 0.01


def test_tag_suffix():
    assert detrend.tag_suffix("none", True) == ""
    assert detrend.tag_suffix("local", False) == "_d1c_d2a"
    assert detrend.tag_suffix("joint", True) == "_d1a_d2b"
