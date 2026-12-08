"""The out-of-sample target and features agree with my PoC's functions."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import build as b  # noqa: E402
import poc_lib as pl  # noqa: E402


def _windows(seed=0, n=40):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(n * 5 + 200) * 0.01) + 0.0004 * np.arange(n * 5 + 200)
    return pl.windows_of(x, b.N, b.STEP)[1][:n]


def test_v1_target_is_honest_label_with_106_days():
    W = _windows()
    assert np.allclose(b.v1_fit(W)["mae"], pl.honest_label(W, m=b.M), atol=1e-12)


def test_v1_in_window_gain_is_the_poc_label_on_106_days():
    W = _windows(1)
    assert np.allclose(b.v1_fit(W)["inwin"], pl.diagnostics(W[:, :b.M])["label"], atol=1e-12)


@pytest.mark.skipif(not pl.POC.exists(), reason="PoC folder not on this machine (set RR_POC_DIR)")
def test_features_match_compute_window_diagnostics():
    W = _windows(2, 10)
    f = b.v1_fit(W)
    cwd = pl.ff_defs()["compute_window_diagnostics"]
    for i in range(len(W)):
        d = cwd(W[i, :b.M])
        assert abs(d["phi_clipped"] - f["phi"][i]) < 1e-12
        assert abs(d["hit_rate"] - f["hit_rate"][i]) < 1e-12
        assert d["zero_crossings"] == f["zero_crossings"][i]
        assert abs(abs(d["trend_tstat"]) - abs(f["trend_tstat"][i])) < 1e-9


def test_v3_removes_a_known_pre_window_drift():
    rng = np.random.default_rng(3)
    W = np.cumsum(rng.standard_normal((5, b.N)) * 0.01, axis=1) + 0.002 * np.arange(b.N)
    f = b.v3_fit(W, np.full(5, 0.002))
    g = b.v3_fit(W - 0.002 * np.arange(b.N), np.zeros(5))
    assert np.allclose(f["mae"], g["mae"]) and np.allclose(f["inwin"], g["inwin"])


def test_v2_filter_rejects_a_steep_trend_and_a_sign_change():
    t = np.arange(b.M, dtype=float)
    steep = (0.002 * t)[None, :]                          # 50% a year
    flip = np.r_[0.0002 * t[:53], 0.0002 * 52 - 0.0002 * (t[53:] - 52)][None, :]
    ok = (0.0002 * t)[None, :]
    mu = np.array([0.0005])
    slope = lambda V: b.v1_fit(np.c_[V, np.zeros((1, b.N - b.M))])["slope"]
    assert not b.v2_pass(steep, slope(steep), mu)[0]
    assert not b.v2_pass(flip, slope(flip), mu)[0]
    assert b.v2_pass(ok, slope(ok), mu)[0]
