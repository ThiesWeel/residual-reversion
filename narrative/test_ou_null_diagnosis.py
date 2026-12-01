"""Tests for narrative/ou_null_diagnosis.py (written by Claude)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import ou_null_diagnosis as q6


def test_block_flip_keeps_magnitudes_and_within_block_products():
    x = np.random.default_rng(0).standard_normal((100, 3))
    f = q6.block_flip(x, 5, seed=1)
    assert np.allclose(np.abs(f), np.abs(x))
    for s in range(0, 100, 5):
        assert np.allclose(f[s:s + 4] * f[s + 1:s + 5], x[s:s + 4] * x[s + 1:s + 5])


def test_block_bootstrap_keeps_values_and_missing_pattern():
    x = np.random.default_rng(1).standard_normal((200, 2))
    x[:30, 1] = np.nan
    b = q6.block_bootstrap(x, 10, seed=2)
    assert np.array_equal(np.isnan(b), np.isnan(x))
    assert set(np.round(b[np.isfinite(b[:, 0]), 0], 12)) <= set(np.round(x[:, 0], 12))


def test_autocorr_recovers_a_planted_lag_one_coefficient():
    rng = np.random.default_rng(3)
    e = rng.standard_normal((3000, 50))
    x = e.copy()
    x[1:] += 0.3 * e[:-1]                     # MA(1): lag one autocorrelation 0.3 / 1.09
    dates = pd.bdate_range("2000-01-03", periods=3000)
    a = q6.autocorr(x, np.ones_like(x, bool), dates, lags=(1, 2), n_boot=50)
    r1 = a[(a.lag == 1) & (a.period == "all")].autocorr.iloc[0]
    r2 = a[(a.lag == 2) & (a.period == "all")].autocorr.iloc[0]
    assert abs(r1 - 0.3 / 1.09) < 0.02 and abs(r2) < 0.02
