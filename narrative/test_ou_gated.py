"""Tests for narrative/ou_gated.py (written by Claude)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import ou_gated as q7


def test_rolling_adf_matches_statsmodels():
    from statsmodels.tsa.stattools import adfuller
    rng = np.random.default_rng(0)
    dY = rng.standard_normal((200, 3))
    p = q7.rolling_adf_p(dY)
    d = 150
    Y = np.cumsum(dY, 0)[d - 59:d + 1]
    for j in range(3):
        assert abs(p[d, j] - adfuller(Y[:, j], maxlag=0, autolag=None, regression="c")[1]) < 2e-3


def test_gated_returns_pass_rates_and_skill():
    rng = np.random.default_rng(1)
    dY = rng.standard_normal((800, 30)) * 0.01
    dates = pd.bdate_range("2003-01-01", periods=800)
    rows = pd.DataFrame(q7.gated(dY, np.ones_like(dY, bool), dates, "none", chunk=10))
    allp = rows[rows.period == "all"].set_index("gate")
    assert np.isclose(allp.loc["none", "pass_rate"], 1.0)
    assert allp.loc["both", "pass_rate"] <= allp.loc["adf", "pass_rate"]
    assert 0.02 < allp.loc["adf", "pass_rate"] < 0.15      # a random walk rejects at about the nominal 5%
