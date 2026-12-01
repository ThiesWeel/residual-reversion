"""Tests for narrative/poc_drift_null.py (written by Claude)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import poc_lib as pl

pytestmark = pytest.mark.skipif(not pl.POC.exists(), reason="PoC folder not on this machine")


def test_drift_preserving_keeps_the_drift_and_flips_the_rest():
    import poc_drift_null as q5
    rng = np.random.default_rng(0)
    inc = 0.001 + rng.standard_normal(3000) * 0.01
    X = pd.Series(np.cumsum(inc), pd.bdate_range("2000-01-03", periods=3000))
    N = q5.drift_preserving(X, seed=1)
    dn = np.diff(N.values)
    assert abs(dn.mean() - 0.001) < 0.0006                      # drift kept
    assert np.corrcoef(dn, np.diff(X.values))[0, 1] < 0.2       # deviations randomized
    F = q5.flipped(X, 2)
    assert abs(np.diff(F.values).mean()) < 0.0006               # sign flip removes the drift


def test_trend_z_is_slope_over_increment_sd():
    import detrend
    import poc_drift_null as q5
    X = pd.Series(np.cumsum(np.random.default_rng(3).standard_normal(400)), pd.bdate_range("2000-01-03", periods=400))
    d, z = q5.trend_z(X, 126)
    w = X.values[:126]
    inc = np.diff(w)
    ref = detrend.window_ou_detrended(inc[:, None], trend="local")["trend"][0] / inc.std(ddof=1)
    assert np.isclose(z[0], ref)
