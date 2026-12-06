"""Part 4 of the follow up (DESIGN.md): the stock's place in the factor structure. 5 December 2026.

  python narrative/cnn_assess/build_place.py

For every window of win_real.npz and win_sign_flip.npz (same rows, same order), at the last fit day:
  E   13 scalars: the stock's Fama French 12 industry (12 indicators, from the panel's industry codes) and its
      market beta over the 252 days that end on the last fit day (at least 200 present, else nan)
From real data in both arms. Writes outputs/narrative/cnn_assess/place_<SAMPLE>.npz (private, CRSP derived).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT)]

PRIV = ROOT / "outputs" / "narrative" / "cnn_assess"
N, H = 126, 10
M = N - H
BETA_WIN, BETA_MIN, N_IND = 252, 200, 12
E_NAMES = [f"ff12_{i}" for i in range(N_IND)] + ["beta252"]


def beta_of(x: np.ndarray, m: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Slope of x[:, col] on m over the BETA_WIN days ending at row (inclusive), for each (row, col) pair."""
    out = np.full(len(rows), np.nan)
    for i, (t, j) in enumerate(zip(rows, cols)):
        if t + 1 < BETA_WIN:
            continue
        xs, ms = x[t + 1 - BETA_WIN:t + 1, j], m[t + 1 - BETA_WIN:t + 1]
        ok = np.isfinite(xs) & np.isfinite(ms)
        if ok.sum() < BETA_MIN:
            continue
        xs, ms = xs[ok], ms[ok]
        mc = ms - ms.mean()
        out[i] = np.sum(mc * (xs - xs.mean())) / np.sum(mc ** 2)
    return out


def build():
    import pandas as pd
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    ax = np.load(ROOT / "outputs" / "narrative" / "cnn_crsp" / "v2" / "axes.npz")
    dates, perm = ax["dates"], ax["permnos"]
    assert np.array_equal(p["ret"].index.values.astype("datetime64[D]"), dates.astype("datetime64[D]"))
    assert np.array_equal(np.asarray(p["ret"].columns).astype(np.int64), perm)
    rf = p["rf"].values
    x = p["ret"].values - rf[:, None]
    m = p["market"].values - rf
    ind = p["industry"]
    del p
    order = np.argsort(perm)
    for sample in ("real", "sign_flip"):
        Z = np.load(PRIV / f"win_{sample}.npz", allow_pickle=True)
        sid, d1 = Z["sid"].astype(np.int64), Z["d1"].astype("datetime64[D]")
        g0 = np.searchsorted(dates, d1)
        assert np.array_equal(dates[g0], d1)
        j = order[np.searchsorted(perm[order], sid)]
        assert np.array_equal(perm[j], sid)
        gl = g0 + M - 1
        code = ind[gl, j].astype(int)
        E = np.zeros((len(sid), len(E_NAMES)))
        okc = (code >= 0) & (code < N_IND)
        E[np.flatnonzero(okc), code[okc]] = 1.0
        E[:, -1] = beta_of(x, m, gl, j)
        np.savez(PRIV / f"place_{sample}.npz", sid=sid, d1=d1, E=E.astype(np.float32), E_names=E_NAMES)
        print(sample, "windows", len(sid), "industry known", round(float(okc.mean()), 4),
              "beta finite", round(float(np.isfinite(E[:, -1]).mean()), 4),
              "beta median", round(float(np.nanmedian(E[:, -1])), 3), flush=True)


if __name__ == "__main__":
    build()
