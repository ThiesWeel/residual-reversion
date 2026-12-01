"""Tests for narrative/heterogeneity/hetlib.py (written by Claude). Run: pytest narrative"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hetlib as hl


def test_adf_t_matches_statsmodels():
    from statsmodels.tsa.stattools import adfuller
    rng = np.random.default_rng(0)
    Y = np.cumsum(rng.standard_normal((60, 5)), 0)
    t = hl.adf_t(Y)
    for i in range(5):
        assert np.isclose(t[i], adfuller(Y[:, i], maxlag=0, autolag=None, regression="c")[0])
    p = hl.adf_p(t)
    assert np.isclose(p[0], adfuller(Y[:, 0], maxlag=0, autolag=None, regression="c")[1])


def test_kpss_matches_statsmodels():
    import warnings
    from statsmodels.tsa.stattools import kpss
    rng = np.random.default_rng(1)
    Y = np.cumsum(rng.standard_normal((60, 4)), 0)
    s = hl.kpss_stat(Y)
    lag = int(12 * (60 / 100) ** 0.25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(4):
            stat, p, *_ = kpss(Y[:, i], regression="c", nlags=lag)
            assert np.isclose(s[i], stat) and np.isclose(hl.kpss_p(s[i]), p)


def test_forward_skill_is_the_sum_over_the_next_21_origins():
    import detrend
    rng = np.random.default_rng(2)
    dY = rng.standard_normal((300, 3)) * 0.01
    y = hl.forward_skill(dY, np.array([150]))
    f = detrend.fit_rolling(dY, 60, 5, "local")
    o, r = f["err_ou"][151:172], f["err_rw"][151:172]
    assert np.allclose(y[0], 1 - o.sum(0) / r.sum(0))


def test_zscore_past_uses_only_the_past():
    F = np.arange(300, dtype=float)[:, None] * np.ones((1, 2))
    z = hl.zscore_past(F, np.array([200]))
    F2 = F.copy(); F2[201:] = 1e6
    assert np.allclose(z, hl.zscore_past(F2, np.array([200])))
    assert z[0, 0] > 1


def test_dersimonian_laird_and_bh():
    rng = np.random.default_rng(3)
    se = np.full(50, 0.1)
    tau2, I2 = hl.dersimonian_laird(rng.normal(0, 0.1, 50), se)
    assert I2 < 0.3
    tau2, I2 = hl.dersimonian_laird(rng.normal(0, 1.0, 50), se)
    assert I2 > 0.9 and tau2 > 0.5
    assert hl.bh(np.array([0.001, 0.2, 0.03]), 0.1).tolist() == [True, False, True]


def test_group_slopes_recover_opposite_signs():
    rng = np.random.default_rng(4)
    g = np.repeat([0, 1], 500)
    x = rng.standard_normal(1000)
    y = np.where(g == 0, 0.5, -0.5) * x + rng.standard_normal(1000)
    s = hl.group_slopes(pd.DataFrame({"y": y, "x": x, "g": g}), ["x"], "g").set_index("group")
    assert s.loc[0, "slope"] > 0.3 and s.loc[1, "slope"] < -0.3


def test_compare_and_holm():
    nulls = [{"a": v, "b": v} for v in np.random.default_rng(5).standard_normal(19)]
    out = hl.compare({"a": 10.0, "b": 0.0}, nulls, keys=["a", "b"]).set_index("endpoint")
    assert out.loc["a", "positive_after_holm"] and not out.loc["b", "positive_after_holm"]


@pytest.mark.skipif(not (hl.COINT / "models" / "break_detection.py").exists(), reason="no Cointegration-Algorithm")
def test_your_gmm_runs_and_separates_clear_clusters():
    rng = np.random.default_rng(6)
    X = np.vstack([rng.normal(0, 1, (300, 4)), rng.normal(6, 1, (300, 4))])
    lab = hl.gmm_fit_predict(X, X)
    truth = np.r_[np.zeros(300), np.ones(300)]
    assert hl.ari(lab, truth) > 0.5
