"""The follow up of the assessment design (DESIGN.md, "Follow up"). 5 December 2026.

  python narrative/cnn_assess/build_more.py SAMPLE        SAMPLE: real | sign_flip

For every window of win_<SAMPLE>.npz (same rows, same order) this rebuilds the window's stretch of daily residual moves
exactly as explore_t2.build does (the same sign flip seed per stock and stretch), checks that it gives the cached fit,
and adds:
  D       7 scalars of OU's track record on the same stock, from the sample's own series, all on days up to the last
          fit day
  a_roll  the rolling target: OU's closure error when it predicts one day ahead, refitted every day
  vol20   recent volatility: the sd of the last 20 fit day moves / sigma_pre (for check 3)
  size_next  the size of the coming moves: mean |move| over the 10 scored days / sigma_pre (check 3; not an input)
Writes outputs/narrative/cnn_assess/more_<SAMPLE>.npz (private, CRSP derived).
"""
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]
import cnn2lib as c2  # noqa: E402
import cnnlib as cl  # noqa: E402

PRIV = ROOT / "outputs" / "narrative" / "cnn_assess"
N, H = 126, 10
M = N - H
PAST, PAST_STEP, PAST_LAG = 6, 20, 10        # past windows m = 0..5 start PAST_LAG + 20 m days before the window
REC = 60                                     # days of one day forecasts in the track record
D_NAMES = ["past_a_mean", "past_a_last", "past_bias", "past_y_mean", "past_phi_sd", "past_1d_gain", "past_1d_hit"]


def ar1_rows(Y0: np.ndarray, Y1: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(np.sum(Y0 * Y1, -1) / np.sum(Y0 ** 2, -1), *c2.PHI_CLIP)


def closure_parts(X: np.ndarray, s: np.ndarray, sig: np.ndarray) -> tuple:
    """phi, OU's predicted closure and the realised closure of the windows of the cumulated stretch X starting at s,
    in units of sig (as explore_t2.build and cnn2lib.window_block)."""
    W = X[s[:, None] + np.arange(N)[None, :]]
    Y = W - W[:, :M].mean(1)[:, None]
    phi = ar1_rows(Y[:, :M - 1], Y[:, 1:M])
    gap = np.abs(Y[:, M - 1]) / sig
    ou = gap * (1 - np.mean(phi[:, None] ** np.arange(1, H + 1)[None, :], 1))
    y = (np.abs(Y[:, M - 1]) - np.abs(Y[:, M:]).mean(1)) / sig
    return phi, ou, y


def daily_fits(X: np.ndarray) -> tuple:
    """For every day t >= M of the stretch: mu_t and phi_t of OU fitted on the M days t - M .. t - 1 (demeaned, no
    intercept, as window_block). Entries for t < M are nan."""
    L = len(X)
    mu, phi = np.full(L, np.nan), np.full(L, np.nan)
    if L <= M:
        return mu, phi
    V = sliding_window_view(X, M)[:L - M]                 # row i: days i .. i + M - 1, used for day t = i + M
    m = V.mean(1)
    Y = V - m[:, None]
    mu[M:], phi[M:] = m, ar1_rows(Y[:, :-1], Y[:, 1:])
    return mu, phi


def rolling_target(X: np.ndarray, st: np.ndarray, sig: np.ndarray, mu: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """a_roll: for h = 1..H, OU refitted on the M days before day M + h predicts the gap of day M + h from the actual
    gap of day M + h - 1; the error is predicted minus actual gap; a_roll = |mean of the H errors| / sig."""
    t = st[:, None] + M + np.arange(H)[None, :]          # 0 based stretch index of window day M + h, h = 1..H
    m, p = mu[t], phi[t]
    e = p * np.abs(X[t - 1] - m) - np.abs(X[t] - m)
    return np.abs(e.mean(1)) / sig


def track_record(X: np.ndarray, x: np.ndarray, st: np.ndarray, sig: np.ndarray, mu: np.ndarray,
                 phi: np.ndarray) -> np.ndarray:
    """The D scalars. Past window m starts PAST_LAG + 20 m days before the window, so its last scored day is at
    most the last fit day. The one day record uses days t = last fit day - 59 .. last fit day, each predicted by OU
    fitted on the M days before it."""
    P = [closure_parts(X, st - PAST_LAG - PAST_STEP * m, sig) for m in range(PAST)]
    ph = np.column_stack([q[0] for q in P])
    err = np.column_stack([q[2] - q[1] for q in P])        # realised minus predicted closure
    yy = np.column_stack([q[2] for q in P])
    t = st[:, None] + M - REC + np.arange(REC)[None, :]
    e_ou = X[t] - (mu[t] + phi[t] * (X[t - 1] - mu[t]))
    e_rw = x[t]
    gain = (np.abs(e_ou) - np.abs(e_rw)) / sig[:, None]
    return np.column_stack([np.abs(err).mean(1), np.abs(err[:, 0]), err.mean(1), yy.mean(1), ph.std(1),
                            gain.mean(1), (np.abs(e_ou) < np.abs(e_rw)).mean(1)])


def build(sample: str) -> dict:
    import pandas as pd
    from residual_reversion.config import OUT_DIR
    Z = np.load(PRIV / f"win_{sample}.npz", allow_pickle=True)
    sid, d1 = Z["sid"].astype(np.int64), Z["d1"].astype("datetime64[D]")
    ax = np.load(ROOT / "outputs" / "narrative" / "cnn_crsp" / "v2" / "axes.npz")
    dates, perm = ax["dates"], ax["permnos"]
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    assert np.array_equal(np.asarray(dY.columns).astype(np.int64), perm)
    V = dY.values
    del dY
    g0 = np.searchsorted(dates, d1)
    assert np.array_equal(dates[g0], d1)
    n = len(sid)
    D, a_roll, done = np.full((n, len(D_NAMES)), np.nan), np.full(n, np.nan), np.zeros(n, bool)
    vol20, size_next = np.full(n, np.nan), np.full(n, np.nan)
    col = {int(p): j for j, p in enumerate(perm)}
    phi_c = Z["C"][:, 0].astype(np.float64)                   # C[:, 0] is phi (float32)
    worst = {"phi": 0.0, "closure": 0.0, "y": 0.0, "sig": 0.0}
    for p in np.unique(sid):
        rows = np.flatnonzero(sid == p)
        inc = V[:, col[int(p)]].astype(np.float64)
        for s0, L in cl.stretches(np.isfinite(inc)):
            here = rows[(g0[rows] >= s0) & (g0[rows] + N <= s0 + L)]
            if not len(here):
                continue
            x = cl.transform(inc[s0:s0 + L], sample, (int(p), int(s0)))
            X = np.cumsum(x)
            st = g0[here] - s0
            assert st.min() >= c2.PRE
            sig = x[st[:, None] - c2.PRE + np.arange(c2.PRE)[None, :]].std(1, ddof=1)
            phi0, ou0, y0 = closure_parts(X, st, sig)
            for k, a, b in (("phi", phi0, phi_c), ("closure", ou0, Z["closure"]), ("y", y0, Z["y"]),
                            ("sig", sig, Z["sig_pre"])):
                worst[k] = max(worst[k], float(np.max(np.abs(a - b[here]))))
            mu, phi = daily_fits(X)
            a_roll[here] = rolling_target(X, st, sig, mu, phi)
            D[here] = track_record(X, x, st, sig, mu, phi)
            vol20[here] = x[st[:, None] + M - 20 + np.arange(20)[None, :]].std(1, ddof=1) / sig
            size_next[here] = np.abs(x[st[:, None] + M + np.arange(H)[None, :]]).mean(1) / sig
            done[here] = True
    assert done.all(), f"{(~done).sum()} windows not found in their stretch"
    print(sample, "largest difference to the cache:", {k: f"{v:.1e}" for k, v in worst.items()})
    assert worst["phi"] < 1e-5 and worst["closure"] < 1e-6 and worst["y"] < 1e-6 and worst["sig"] < 1e-9, worst
    PRIV.mkdir(parents=True, exist_ok=True)
    np.savez(PRIV / f"more_{sample}.npz", sid=sid, d1=d1, D=D.astype(np.float32), a_roll=a_roll, vol20=vol20,
             size_next=size_next, D_names=D_NAMES)
    print(sample, "windows", n, "share finite:", {k: round(float(np.isfinite(v).mean()), 4)
                                                  for k, v in zip(D_NAMES + ["a_roll"], [*D.T, a_roll])})
    return {"D": D, "a_roll": a_roll}


if __name__ == "__main__":
    build(sys.argv[1])
