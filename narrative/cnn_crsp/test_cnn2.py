"""Prechecks 1 and 2 of the second CNN design (DESIGN.md): leakage, target and null tests. 1 Dec 2026."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cnn2lib as c2  # noqa: E402
import cnnlib as cl  # noqa: E402

PRIV = c2.PRIVATE


def _stretch(seed=0, L=900):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(L) * 0.01


@pytest.mark.parametrize("H", [5, 10])
def test_nothing_after_the_last_fit_day_is_used(H):
    """Inputs, context scalars, screen, jump filter and features use days up to the last fit day only."""
    M = c2.N - H
    x = _stretch()
    st = c2.starts_of(len(x))
    rng = np.random.default_rng(1)
    T = 2000
    mvol, disp = rng.uniform(0.01, 0.03, T), rng.uniform(0.01, 0.03, T)
    turn, cap = rng.uniform(1, 5, T), rng.uniform(0, 1, T)
    g0 = 300 + st
    a, ca = c2.window_block(x, st, H), c2.context_block(g0, M, mvol, disp, turn, cap)
    for i, s in enumerate(st[:5]):
        x2 = x.copy()
        x2[s + M:] = rng.standard_normal(len(x) - s - M) * 0.05            # change every move after the fit days
        m2, d2, t2, c2_ = mvol.copy(), disp.copy(), turn.copy(), cap.copy()
        cut = g0[i] + M                                                    # first global day after the fit days
        for arr in (m2, d2, t2, c2_):
            arr[cut:] = rng.uniform(5, 9, T - cut)
        b = c2.window_block(x2, st[i:i + 1], H)
        cb = c2.context_block(g0[i:i + 1], M, m2, d2, t2, c2_)
        for k in ("Wf", "phi", "jump_ok", "sig_pre", "b1", "hit_rate", "zero_crossings", "tabs", "drift_sd"):
            assert np.allclose(b[k][0], a[k][i], equal_nan=True), k
        assert c2.screen(b["phi"], "hl10")[0] == c2.screen(a["phi"][i:i + 1], "hl10")[0]
        for k in ("mvr", "ctx_turnover", "ctx_caprank", "ctx_dispersion"):
            assert np.allclose(cb[k][0], ca[k][i], equal_nan=True), k
        assert not np.isclose(b["y"][0], a["y"][i])                         # the target does see the scored days


def test_stock_split_is_disjoint_and_dates_respect_the_periods():
    sp = c2.stock_split(np.arange(1000, 1300))
    parts = {p: {k for k, v in sp.items() if v == p} for p in ("train", "val", "test")}
    assert not (parts["train"] & parts["val"]) and not (parts["train"] & parts["test"]) and not (parts["val"] & parts["test"])
    assert len(parts["train"]) == 240 and len(parts["val"]) == 30
    d1 = np.arange("2010-01-01", "2024-01-01", 30, dtype="datetime64[D]")
    sc, dl = d1 + 170, d1 + 180
    for p in ("train", "val", "test"):
        part = c2.part_of(np.full(len(d1), p), d1, sc, dl)
        if p == "train":
            assert (dl[part == "train"] <= c2.TRAIN_END).all()
        if p == "val":
            assert (sc[part == "val"] >= c2.VAL_START).all() and (dl[part == "val"] <= c2.VAL_END).all()
        if p == "test":
            assert (sc[part == "test"] >= c2.TEST_START).all()


def test_built_windows_respect_the_split():
    """On the built CRSP windows (skipped if not built): no PERMNO in two sets, no training scored day after 2014."""
    f = PRIV / "meta_real_H5.npz"
    if not f.exists():
        pytest.skip("windows not built")
    m = np.load(f, allow_pickle=True)
    part, sid = m["part"], m["sid"]
    sets = {p: set(sid[part == p]) for p in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    assert (m["dlast"][part == "train"] <= c2.TRAIN_END).all()
    assert (m["dscore"][part == "test"] >= c2.TEST_START).all()


def test_standardisation_uses_training_rows_only():
    rng = np.random.default_rng(3)
    C = rng.standard_normal((500, 3))
    tr = np.arange(300)
    Z1, mu1, sd1 = c2.standardize(C, tr)
    C2 = C.copy()
    C2[300:] = rng.standard_normal((200, 3)) * 50 + 7
    Z2, mu2, sd2 = c2.standardize(C2, tr)
    assert np.allclose(mu1, mu2) and np.allclose(sd1, sd2) and np.allclose(Z1[:300], Z2[:300])
    assert np.abs(Z2).max() <= 5 + 1e-9


def test_crps_against_monte_carlo():
    rng = np.random.default_rng(4)
    for e, s in ((0.3, 1.0), (-1.7, 0.5), (0.02, 0.01)):
        X, X2 = rng.normal(0, s, 2_000_000), rng.normal(0, s, 2_000_000)
        mc = np.mean(np.abs(X - e)) - 0.5 * np.mean(np.abs(X - X2))
        assert abs(c2.crps_gauss(np.array([e]), np.array([s]))[0] - mc) < 0.01 * mc


def test_sign_flip_keeps_absolute_moves():
    x = _stretch(5, 700)
    f = cl.transform(x, "sign_flip", (123, 0))
    assert np.array_equal(np.abs(f), np.abs(x)) and not np.array_equal(f, x)


def test_tau_and_half_life_hand_example():
    assert np.isclose(c2.tau_of(0.5), 1 / np.log(2)) and np.isclose(c2.half_life(0.5), 1.0)
    phi10 = np.exp(-np.log(2) / 10)                                         # half life exactly 10 days
    assert np.isclose(c2.half_life(phi10), 10.0)
    assert c2.screen(np.array([phi10 - 1e-6, phi10 + 1e-6, 0.49]), "hl10").tolist() == [True, False, False]
    assert c2.screen(np.array([np.exp(-1 / 30) - 1e-6, np.exp(-1 / 30) + 1e-6]), "al").tolist() == [True, False]


def test_cnn_is_phase3cnn_when_unadapted():
    import poc_lib as pl
    if not pl.POC.exists():
        pytest.skip("PoC folder not on this machine (set RR_POC_DIR)")
    a = c2.make_cnn(3, 0)
    b = pl.train_defs()["Phase3CNN"]()
    sa = [tuple(v.shape) for v in a.state_dict().values()]
    sb = [tuple(v.shape) for v in b.state_dict().values()]
    assert sa == sb
    assert tuple(c2.make_cnn(2, 3).convs[0].weight.shape)[1] == 2 and c2.make_cnn(3, 3).head[0].in_features == 131


def test_channels_numpy_equals_torch():
    import torch
    rng = np.random.default_rng(6)
    W, s, m = rng.standard_normal((4, 121)).cumsum(1), rng.uniform(0.5, 2, 4), rng.uniform(0.5, 2, (4, 121))
    for kind in ("vol", "shape", "nomkt"):
        a = c2.channels(W, s, m, kind)
        b = c2.channels(torch.from_numpy(W), torch.from_numpy(s), torch.from_numpy(m), kind).numpy()
        assert np.allclose(a, b) and a.shape[1] == c2.INPUTS[kind]
        assert np.allclose(a[:, :, 0][:, 1], 0)                             # the first day's change is 0
