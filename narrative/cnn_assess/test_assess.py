"""Tests of the assessment design (DESIGN.md): the target, no look ahead in the residualization signals, the redone
PCA, the null arms and the model shapes. Tests that need the private CRSP outputs are skipped without them."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"cnn_assess_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fe, bu = _load("features"), _load("build")
import cnn2lib as c2  # noqa: E402

PRIV = ROOT / "outputs" / "narrative" / "cnn_assess"
N, H = 126, 10
M = N - H


def test_target_is_ou_error_on_the_average_gap():
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.standard_normal(N + 300)
        sig = x[:252].std(ddof=1)
        W = np.cumsum(x)[252:252 + N]
        Y = W - W[:M].mean()
        phi = np.clip(np.sum(Y[:M - 1] * Y[1:M]) / np.sum(Y[:M - 1] ** 2), *c2.PHI_CLIP)
        y = (abs(Y[M - 1]) - np.abs(Y[M:]).mean()) / sig                      # explore_t2.build
        g = abs(Y[M - 1]) / sig
        closure = g * (1 - np.mean(phi ** np.arange(1, H + 1)))
        a = abs(np.mean(g * phi ** np.arange(1, H + 1) - np.abs(Y[M:]) / sig))   # DESIGN.md
        assert np.isclose(abs(y - closure), a)


def test_ou_scalars_match_the_old_fit():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 600))[0] * 0.01
    st = np.array([252, 272, 292])
    w = c2.window_block(x, st, H)
    gap = np.ones(3)
    C, phi = bu.ou_scalars(w["Wf"], gap, gap, w["hit_rate"], w["zero_crossings"], w["tabs"])
    assert np.allclose(phi, w["phi"], atol=1e-6)
    assert C.shape == (3, len(bu.C_NAMES)) and np.isfinite(C).all()


def _toy(T=420, n=45, seed=2):
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((T, 3)) * 0.01
    L = rng.standard_normal((n, 3))
    x = F @ L.T + rng.standard_normal((T, n)) * 0.01
    finite = np.isfinite(x)
    return {"x": x, "r": x.copy(), "rf": np.zeros(T), "elig": np.ones((T, n), bool), "finite": finite,
            "dY": (rng.standard_normal((T, n)) * 0.01).astype(np.float32),
            "counts": np.vstack([np.zeros(n, int), np.cumsum(finite, 0)])}


def _signals(D, t):
    core = fe.core_of(D, t)
    fit = fe.fit_window(D["x"][t - fe.WIN:t], core, fe.K)
    f50 = fe.fit_window(D["x"][t - 50:t], core, fe.K)
    cols, leak = fe.leakage(D, t, fit)
    return np.concatenate([[fe.recent_share(D, t, 20), fe.recent_share(D, t, 50), fe.rescorr(D, t),
                            fit.lam[:fe.K].sum() / len(core), fe.distance(fe.ortho(fit.V[:, :fe.K]),
                                                                          fe.ortho(f50.V[:, :fe.K]))],
                           (fit.V[:, :fe.K] ** 2) @ fit.lam[:fe.K], leak])


def test_no_look_ahead_in_the_residualization_signals():
    D = _toy()
    t = 400
    before = _signals(D, t)
    rng = np.random.default_rng(9)
    D["x"][t + 1:] += rng.standard_normal(D["x"][t + 1:].shape)
    D["dY"][t + 1:] += rng.standard_normal(D["dY"][t + 1:].shape).astype(np.float32)
    assert np.allclose(before, _signals(D, t), equal_nan=True)


def test_distances():
    rng = np.random.default_rng(3)
    Q = fe.ortho(rng.standard_normal((50, 4)))
    assert fe.distance(Q, Q) == pytest.approx(0, abs=1e-7)
    assert np.allclose(fe.loading_move(Q, Q), 0, atol=1e-7)
    E = np.eye(50)
    assert fe.distance(E[:, :4], E[:, 4:8]) == pytest.approx(1)


@pytest.mark.parametrize("arch", ["cnn", "tcn"])
def test_model_shapes(arch):
    import torch
    run = _load("run")
    m = run.make(arch, 5, 27)
    m.eval()
    out = m(torch.zeros(4, 5, M), torch.zeros(4, 27))
    assert out.shape == (4,)


needs_private = pytest.mark.skipif(not (PRIV / "win_real.npz").exists() or not (PRIV / "win_sign_flip.npz").exists(),
                                   reason="private CRSP outputs not present")


@needs_private
def test_target_recomputed_from_the_stored_residuals():
    import pandas as pd
    from residual_reversion.config import OUT_DIR
    W = np.load(PRIV / "win_real.npz", allow_pickle=True)
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    dates = dY.index.values.astype("datetime64[D]")
    for i in np.random.default_rng(4).choice(len(W["a"]), 25, replace=False):
        g0 = np.searchsorted(dates, W["d1"][i].astype("datetime64[D]"))
        x = dY[int(W["sid"][i])].to_numpy(np.float64)
        Y = np.cumsum(x[g0:g0 + N])
        Y = Y - Y[:M].mean()
        sig = x[g0 - 252:g0].std(ddof=1)
        g = abs(Y[M - 1]) / sig
        phi = W["C"][i, 0]
        a = abs(np.mean(g * phi ** np.arange(1, H + 1) - np.abs(Y[M:]) / sig))
        assert np.isclose(a, W["a"][i], rtol=1e-4, atol=1e-5)


@needs_private
def test_null_arms_share_the_outside_and_residualization_signals():
    R = np.load(PRIV / "win_real.npz", allow_pickle=True)
    S = np.load(PRIV / "win_sign_flip.npz", allow_pickle=True)
    key = lambda W: np.char.add(W["sid"].astype(str), W["d1"].astype(str))
    _, ir, is_ = np.intersect1d(key(R), key(S), return_indices=True)
    assert len(ir) > 1000
    for g in ("A", "B", "Bch"):
        assert np.array_equal(R[g][ir], S[g][is_], equal_nan=True), g
    assert np.mean(R["C"][ir, 0] != S["C"][is_, 0]) > 0.9


@needs_private
def test_redone_pca_gives_the_stored_residuals():
    D = fe.load()
    T = D["x"].shape[0]
    for t in (fe.WIN + 10, T // 2, T - 5):
        assert fe.residual_check(D, t) < 1e-6


bm = _load("build_more")


def _stretch(L=700, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(L) * 0.01
    for t in range(1, L):                                     # some reversion, so phi is not at a clip
        x[t] -= 0.05 * np.sum(x[:t][-30:])
    return x


def test_daily_fits_and_rolling_target_by_hand():
    x = _stretch()
    X = np.cumsum(x)
    st = np.array([252, 272, 400])
    sig = np.array([x[s - 252:s].std(ddof=1) for s in st])
    mu, phi = bm.daily_fits(X)
    for s, sg, got in zip(st, sig, bm.rolling_target(X, st, sig, mu, phi)):
        e = []
        for h in range(1, H + 1):
            t = s + M + h - 1                                 # window day M + h
            V = X[t - M:t]
            Y = V - V.mean()
            ph = np.clip(np.sum(Y[:-1] * Y[1:]) / np.sum(Y[:-1] ** 2), *c2.PHI_CLIP)
            assert np.isclose(mu[t], V.mean()) and np.isclose(phi[t], ph)
            e.append(ph * abs(X[t - 1] - V.mean()) - abs(X[t] - V.mean()))
        assert np.isclose(got, abs(np.mean(e)) / sg)
    # h = 1 is the first term of a: the fit of the window itself
    W = X[st[0]:st[0] + N]
    Y = W - W[:M].mean()
    ph = np.clip(np.sum(Y[:M - 1] * Y[1:M]) / np.sum(Y[:M - 1] ** 2), *c2.PHI_CLIP)
    assert np.isclose(phi[st[0] + M], ph)


def test_track_record_has_no_look_ahead():
    x = _stretch(seed=6)
    st = np.array([300, 320, 500])
    sig = np.array([x[s - 252:s].std(ddof=1) for s in st])
    X = np.cumsum(x)
    base = bm.track_record(X, x, st, sig, *bm.daily_fits(X))
    for k, s in enumerate(st):
        x2 = x.copy()
        x2[s + M:] = np.random.default_rng(k).standard_normal(len(x) - s - M) * 0.05   # after the last fit day
        X2 = np.cumsum(x2)
        D2 = bm.track_record(X2, x2, st[k:k + 1], sig[k:k + 1], *bm.daily_fits(X2))
        assert np.allclose(D2[0], base[k], equal_nan=True)
    assert base.shape == (3, len(bm.D_NAMES)) and np.isfinite(base).all()


@pytest.mark.skipif(not (PRIV / "more_real.npz").exists(), reason="private CRSP outputs")
def test_more_rows_match_the_windows():
    for s in ("real", "sign_flip"):
        W = np.load(PRIV / f"win_{s}.npz", allow_pickle=True)
        Q = np.load(PRIV / f"more_{s}.npz", allow_pickle=True)
        assert np.array_equal(W["sid"], Q["sid"]) and np.array_equal(W["d1"].astype("datetime64[D]"), Q["d1"])
        assert np.isfinite(Q["a_roll"]).mean() > 0.999
