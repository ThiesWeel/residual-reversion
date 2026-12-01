"""Build the windows of the second CNN design (DESIGN.md) for one sample and horizon. Written by Claude, 1 Dec 2026.

  python narrative/cnn_crsp/build2.py SAMPLE H        SAMPLE: real | sign_flip; H: 5 | 10
Writes to outputs/narrative/cnn_crsp/v2/ (private, CRSP derived):
  meta_<SAMPLE>_H<H>.npz  every window (with 252 days of history): stock, dates, split part, filter and screen flags,
                          phi, target, Baseline 1, features, trend, sigma_pre, context scalars, and `row` (its row in
                          the arrays below, -1 if not stored)
  Wf_<SAMPLE>_H<H>.npy    raw fit day spreads (float32) of the windows that pass the jump filter and the A&L screen
  mvr_<SAMPLE>_H<H>.npy   their market volatility ratio channel (float32)
One process, stocks one at a time.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import cnn2lib as c2  # noqa: E402
import cnnlib as cl  # noqa: E402

MIN_FREE_GB = 2.0


def free_gb():
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def load_inputs():
    from residual_reversion.config import OUT_DIR
    d = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    ax = np.load(c2.PRIVATE / "axes.npz")
    assert np.array_equal(ax["permnos"], np.asarray(d.columns).astype(np.int64))
    V = d.values
    del d
    return {"V": V, "dates": ax["dates"], "perm": ax["permnos"], "mvol": np.load(c2.PRIVATE / "mvol.npy"),
            "disp": np.load(c2.PRIVATE / "disp.npy"), "turn": np.load(c2.PRIVATE / "turnover.npy"),
            "cap": np.load(c2.PRIVATE / "caprank.npy")}


def split_stocks(V, perm) -> dict:
    """The design's stock list: every PERMNO with a stretch of at least 126 days (as the earlier design and the
    inspection notebooks), split 80/10/10 with seed 42."""
    has = [int(p) for j, p in enumerate(perm) if cl.stretches(np.isfinite(V[:, j]))]
    return c2.stock_split(has)


def build(sample: str, H: int, D=None):
    t0 = time.time()
    D = D or load_inputs()
    V, dates, perm = D["V"], D["dates"], D["perm"]
    M = c2.N - H
    sp = split_stocks(V, perm)
    meta, Wl, Ml, nrow = {}, [], [], 0
    for j, p in enumerate(perm):
        p = int(p)
        if p not in sp:
            continue
        inc = V[:, j].astype(np.float64)
        for s0, L in cl.stretches(np.isfinite(inc)):
            st = c2.starts_of(L)
            if not len(st):
                continue
            x = cl.transform(inc[s0:s0 + L], sample, (p, int(s0)))
            w = c2.window_block(x, st, H)
            g0 = s0 + st
            cx = c2.context_block(g0, M, D["mvol"], D["disp"], D["turn"][:, j], D["cap"][:, j])
            al = c2.screen(w["phi"], "al")
            keep = w["ok"] & w["jump_ok"] & al
            row = np.full(len(st), -1, dtype=np.int64)
            row[keep] = nrow + np.arange(keep.sum())
            nrow += int(keep.sum())
            Wl.append(w.pop("Wf")[keep])
            Ml.append(cx.pop("mvr")[keep])
            rec = {"sid": np.full(len(st), p, dtype=np.int64), "s0": np.full(len(st), s0), "start": st, "g0": g0,
                   "d1": dates[g0], "dscore": dates[g0 + M], "dlast": dates[g0 + c2.N - 1],
                   "stock_part": np.full(len(st), sp[p]), "hl10": c2.screen(w["phi"], "hl10"), "al": al, "row": row,
                   **w, **cx}
            for k, v in rec.items():
                meta.setdefault(k, []).append(v)
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    meta["part"] = c2.part_of(meta["stock_part"], meta["d1"], meta["dscore"], meta["dlast"]).astype(str)
    meta["stock_part"] = meta["stock_part"].astype(str)
    c2.PRIVATE.mkdir(parents=True, exist_ok=True)
    np.save(c2.PRIVATE / f"Wf_{sample}_H{H}.npy", np.concatenate(Wl))
    del Wl
    np.save(c2.PRIVATE / f"mvr_{sample}_H{H}.npy", np.concatenate(Ml))
    del Ml
    np.savez(c2.PRIVATE / f"meta_{sample}_H{H}.npz", **meta)
    print(f"{sample} H={H}: {len(meta['sid']):,} windows, {nrow:,} stored (jump filter and A&L screen), "
          f"{len(np.unique(meta['sid'])):,} stocks ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    sample, H = sys.argv[1], int(sys.argv[2])
    if (c2.PRIVATE / f"meta_{sample}_H{H}.npz").exists():
        print("done before")
        sys.exit(0)
    if free_gb() < MIN_FREE_GB:
        print(f"paused: {free_gb():.1f} GB free", flush=True)
        sys.exit(3)
    build(sample, H)
