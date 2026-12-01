"""The window inspection's fits equal cnn_oos's at run 1's split (Claude, 30 Nov 2026)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cnnlib as cl  # noqa: E402
import windows_inspect as wi  # noqa: E402


def _windows(seed=3, n=40):
    rng = np.random.default_rng(seed)
    X = np.cumsum(rng.standard_normal(1200) * 0.01 + 0.0004)
    starts = np.arange(800, 800 + 5 * n, 5)
    return X, starts, X[starts[:, None] + np.arange(126)[None, :]]


def test_v1_v3_equal_cnn_oos_with_20_scored_days():
    X, starts, W = _windows()
    a, b = wi.fit(W, 20, "v1"), cl.oos.v1_fit(W)
    for k in ("phi", "mae", "crps", "inwin", "slope"):
        assert np.allclose(a[k], b[k])
    assert np.allclose(a["tstat"], b["trend_tstat"])
    mu3, mu_pre = wi.drifts(X, starts)
    a3, b3 = wi.fit(W, 20, "v3", mu3), cl.oos.v3_fit(W, mu3)
    for k in ("mae", "crps", "inwin"):
        assert np.allclose(a3[k], b3[k])
    assert np.array_equal(wi.v2_pass(W[:, :106], b["slope"], mu_pre), cl.oos.v2_pass(W[:, :106], b["slope"], mu_pre))


def test_options_and_horizons():
    X, starts, W = _windows()
    for H in (5, 10):
        for o in ("none", "v1"):
            f = wi.fit(W, H, o)
            M = 126 - H
            assert np.allclose(f["Y"][:, :M].mean(1), 0) and np.allclose(f["base"] + f["Y"], W)
    f = wi.fit(W, 5, "none")
    assert np.allclose(np.ptp(f["base"], 1), 0)                     # a flat level


def test_stock_split_matches_split_of():
    ids = np.repeat(np.arange(100, 160), 3)
    d = np.full(len(ids), np.datetime64("2005-01-01"))
    sp = cl.split_of(ids, d, d)
    s = wi.stock_split(ids)
    assert set(ids[sp == "train"]) == s["train"]
