"""Phase 3 preparation: the 1985 to 1998 windows, built like the late set of confirmation 2 (SEARCH.md). 6 December 2026.

  python narrative/cnn_assess/early_windows.py

Reads outputs/crsp/residuals_early_k18.pkl (early_data.py). The market volatility series is computed from these
residuals as context2.py computes it for 1999 to 2025 (root mean square of all residual returns over 20 days). The
windows loop as holdout.windows: every stock's stretches of residuals, 126 days (116 fit days, H = 10 scored days),
step 20, at least 252 days of history before the window, the jump filter and the A&L screen, the same sign flip
seeds. Every stock is kept (these years are new to every model); `in_dev` marks the stocks that also have windows in
the development data, so a reading can leave them out.

Writes, private (CRSP derived, per stock): outputs/narrative/cnn_assess/win_early_<SAMPLE>.npz with the base inputs
(Wf, sig_pre, mvr) and a = |y - closure|. The judges' extra signals (A, B, C) are not built for these years.
Prints only counts. No model is trained or scored here.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]
import cnn2lib as c2  # noqa: E402
import cnnlib as cl  # noqa: E402
import run  # noqa: E402
from residual_reversion.config import OUT_DIR  # noqa: E402

N, H = 126, 10
M = N - H
SAMPLES = ("real", "sign_flip")


def market_vol(V: np.ndarray) -> np.ndarray:
    """context2.py's mvol: root mean square of all residual returns over the 20 days up to t."""
    T = V.shape[0]
    fin = np.isfinite(V)
    sq = np.concatenate([np.nansum(V[a:a + 500].astype(np.float64) ** 2, 1) for a in range(0, T, 500)])
    cnt = fin.sum(1)
    cs, cc = np.r_[0.0, np.cumsum(sq)], np.r_[0, np.cumsum(cnt)]
    t = np.arange(19, T)
    mvol = np.full(T, np.nan)
    n20 = cc[t + 1] - cc[t - 19]
    mvol[t] = np.where(n20 > 0, np.sqrt((cs[t + 1] - cs[t - 19]) / np.maximum(n20, 1)), np.nan)
    return mvol


def windows(sample: str, V, dates, perm, mvol, dev_ids) -> dict:
    out = {}
    for j, p in enumerate(perm):
        p = int(p)
        inc = V[:, j].astype(np.float64)
        for s0, L in cl.stretches(np.isfinite(inc)):
            st = c2.starts_of(L)
            if not len(st):
                continue
            x = cl.transform(inc[s0:s0 + L], sample, (p, int(s0)))
            w = c2.window_block(x, st, H)
            Y = np.cumsum(x)[st[:, None] + np.arange(N)[None, :]]
            Y = Y - Y[:, :M].mean(1)[:, None]
            y = (np.abs(Y[:, M - 1]) - np.abs(Y[:, M:]).mean(1)) / w["sig_pre"]
            g0 = s0 + st
            keep = w["ok"] & np.isfinite(y) & w["jump_ok"] & c2.screen(w["phi"], "al")
            if not keep.any():
                continue
            cx = c2.context_block(g0[keep], M, mvol, None, None, None)
            gap = np.abs(Y[keep, M - 1]) / w["sig_pre"][keep]
            phi = w["phi"][keep]
            closure = gap * (1 - np.mean(phi[:, None] ** np.arange(1, H + 1)[None, :], 1))
            n = int(keep.sum())
            rec = {"sid": np.full(n, p), "in_dev": np.full(n, p in dev_ids), "d1": dates[g0[keep]],
                   "dscore": dates[g0[keep] + M], "dlast": dates[g0[keep] + N - 1], "dev": np.zeros(n, bool),
                   "y": y[keep], "closure": closure, "a": np.abs(y[keep] - closure), "gap": gap,
                   "sig_pre": w["sig_pre"][keep], "Wf": w["Wf"][keep], "mvr": cx["mvr"],
                   **{k: w[k][keep] for k in ("phi", "tabs", "drift_sd", "hit_rate", "zero_crossings")}}
            for k, v in rec.items():
                out.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["part"] = np.full(len(out["y"]), "early")
    return out


def main():
    t0 = time.time()
    d = pd.read_pickle(OUT_DIR / "residuals_early_k18.pkl")["dY"]
    dates = d.index.values.astype("datetime64[D]")
    perm = np.asarray(d.columns).astype(np.int64)
    V = d.values
    del d
    mvol = market_vol(V)
    c2.N = N
    dev_ids = set(int(x) for x in np.unique(np.load(run.PRIV / "win_real.npz", allow_pickle=True)["sid"]))
    for s in SAMPLES:
        W = windows(s, V, dates, perm, mvol, dev_ids)
        np.savez(run.PRIV / f"win_early_{s}.npz", **W)                                  # private (CRSP)
        print(f"{s}: {len(W['y'])} windows, {len(np.unique(W['sid']))} stocks "
              f"({len(np.unique(W['sid'][W['in_dev']]))} also in the development data), scored {W['dscore'].min()} "
              f"to {W['dscore'].max()} ({time.time() - t0:.0f} s)", flush=True)
        del W


if __name__ == "__main__":
    main()
