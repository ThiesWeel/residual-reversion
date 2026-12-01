"""Pieces of the CNN on residual spreads (Claude, 30 Nov 2026)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cnnlib as cl  # noqa: E402


def test_stretches_and_counts():
    f = np.r_[np.ones(130, bool), [False], np.ones(100, bool), [False], np.ones(300, bool)]
    s = cl.stretches(f)
    assert s == [(0, 130), (232, 300)]
    assert cl.n_windows(130) == 1 and cl.n_windows(300) == 35


def test_nulls_keep_sizes_and_structure():
    rng = np.random.default_rng(0)
    inc = rng.standard_normal(600) * 0.01 + 0.001
    sf = cl.transform(inc, "sign_flip", (1, 0))
    assert np.allclose(np.abs(sf), np.abs(inc)) and not np.allclose(sf, inc)
    bl = cl.transform(inc, "block", (1, 0))
    r = bl / inc
    assert np.allclose(np.abs(r), 1) and all(len(set(np.round(r[i:i + 5]))) == 1 for i in range(0, 600, 5))
    dr = cl.transform(inc, "drift", (1, 0))
    assert abs(dr.mean() - inc.mean()) < 0.3 * abs(inc.mean())        # the slow drift is kept
    assert np.array_equal(cl.transform(inc, "sign_flip", (1, 0)), sf)  # seeded


def test_windows_match_cnn_oos_fit():
    rng = np.random.default_rng(1)
    X = np.cumsum(rng.standard_normal(400) * 0.01)
    dates = np.arange(400).astype("datetime64[D]")
    w = cl.stretch_windows(X, dates)
    W = X[np.arange(0, 400 - 126 + 1, 5)[:, None] + np.arange(126)]
    f = cl.oos.v1_fit(W)
    assert np.allclose(w["v1_mae"], f["mae"]) and w["X"].shape == (len(W), 106) and w["X"].dtype == np.float32
    assert np.all(~w["v3_ok"])                                           # no 756 day history in 400 days


def test_split_by_stock_and_dates():
    ids = np.repeat(np.arange(50), 40)
    d = np.tile(np.arange("2010-01-01", "2026-01-01", 146, dtype="datetime64[D]")[:40], 50)
    sp = cl.split_of(ids, d, d + 30)
    for part in ("train", "val", "test"):
        others = set(ids[(sp != part) & (sp != "unused")])
        assert not (set(ids[sp == part]) & others)
    assert (d[sp == "train"] + 30 <= cl.TRAIN_END).all() and (d[sp == "test"] >= cl.TEST_START).all()
