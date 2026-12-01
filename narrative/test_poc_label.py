"""Tests for the label checks 4b, 4c, 4d (written by Claude). Run: pytest narrative"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import poc_lib as pl

pytestmark = pytest.mark.skipif(not pl.POC.exists(), reason="PoC folder not on this machine")


def test_label_invariant_to_shift_scale_trend_and_zscore():
    import poc_label_invariance as inv
    raws = np.cumsum(np.random.default_rng(0).standard_normal((40, 126)) * 0.01, 1)
    res = inv.invariance(raws)
    assert (res.max_abs_diff_label < 1e-9).all()


def test_mse_gain_negative_only_through_the_clip():
    # without the clip phi is the least squares slope and the random walk (phi = 1) is nested, so the
    # squared error gain cannot be negative; your clip at 0.999 makes it negative when phi_raw > 0.9995
    import poc_label_null as nl
    raws = nl.simulate(60, 3000, 0.0, seed=1)
    lab = nl.poc_labels(raws)
    neg = lab.label_mse < -1e-12
    assert (lab.phi_raw[neg] > 0.9995).all()
    assert (lab.label < 0).any()


def test_label_identical_with_planted_trend():
    import poc_label_null as nl
    a = nl.poc_labels(nl.simulate(126, 200, 0.0, seed=2)).label.values
    b = nl.poc_labels(nl.simulate(126, 200, 0.1, seed=2)).label.values
    assert np.allclose(a, b, atol=1e-9)


def test_positive_control_sees_strong_reversion():
    import poc_positive_control as pc
    m08 = pc.measure(pc.simulate(0.8, 300, 0.01, 0.0, seed=3))
    m10 = pc.measure(pc.simulate(1.0, 300, 0.01, 0.0, seed=4))
    col = f"label_rel_mae_h{pc.H}"
    # the best possible one step MAE gain at phi = 0.8 is about 0.05, so only the direction is tested
    assert m08[col].mean() > 0 and m08[col].mean() > m10[col].mean() + 0.01
    assert m08.label.mean() > m10.label.mean()
