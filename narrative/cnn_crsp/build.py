"""Build the windows of the CNN on residual spreads (DESIGN.md). Written by Claude, 30 November 2026.

  python narrative/cnn_crsp/build.py SOURCE SAMPLE
SOURCE: crsp (primary: residuals_daily_k18.pkl, PCA k = 18) or demo (the PoC's 116 FF5 residual stocks, Yahoo).
SAMPLE: real, sign_flip, drift (drift preserving) or block (5 day block sign flip).
Writes outputs/narrative/cnn_crsp/<SOURCE>/meta_<SAMPLE>.npz (per window: stock, dates, targets, features)
and X_<SAMPLE>.npy (the z-scored inputs, float32, memory mapped). One process, stocks one at a time.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cnnlib as cl  # noqa: E402


def crsp_series():
    """(permno, dates, increments) per stock: the exact log residuals, NaN outside the universe."""
    import pandas as pd
    from residual_reversion.config import OUT_DIR
    d = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    dates = d.index.values.astype("datetime64[D]")
    vals, cols = d.values, np.asarray(d.columns)
    del d
    for j in range(vals.shape[1]):
        yield int(cols[j]), dates, vals[:, j].astype(np.float64)


def demo_series():
    """(ticker number, dates, increments) of the PoC's FF5 residual log indices (Jensen corrected by the PoC)."""
    from poc_drift_null import stock_series
    for i, (tk, X) in enumerate(stock_series()):
        inc = np.diff(X.values.astype(float), prepend=X.values[0])   # 0 on day 0: windows start where the PoC's do
        yield i, X.index.values.astype("datetime64[D]"), inc


def build(source: str, sample: str):
    t0 = time.time()
    gen = crsp_series if source == "crsp" else demo_series
    out_dir = cl.PRIVATE / source
    out_dir.mkdir(parents=True, exist_ok=True)
    # pass 1: the stretches (the same for every sample, from finiteness only)
    plan = []
    for sid, dates, inc in gen():
        for s, L in cl.stretches(np.isfinite(inc)):
            plan.append((sid, s, L))
    total = int(sum(cl.n_windows(L) for _, _, L in plan))     # a plain int: np.int64 breaks the .npy header
    X = np.lib.format.open_memmap(out_dir / f"X_{sample}.npy", mode="w+", dtype=np.float32, shape=(total, cl.M))
    by_sid = {}
    for sid, s, L in plan:
        by_sid.setdefault(sid, []).append((s, L))
    meta, pos = {}, 0
    for sid, dates, inc in gen():
        for s, L in by_sid.get(sid, []):
            x = cl.transform(inc[s:s + L], sample, (sid, int(s)))
            w = cl.stretch_windows(np.cumsum(x), dates[s:s + L])
            n = len(w["X"])
            X[pos:pos + n] = w.pop("X")
            pos += n
            w["sid"] = np.full(n, sid, dtype=np.int64)
            for k, v in w.items():
                meta.setdefault(k, []).append(v)
    assert pos == total
    X.flush()
    del X
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    np.savez(out_dir / f"meta_{sample}.npz", **meta)
    print(f"{source} {sample}: {total:,} windows from {len(by_sid):,} stocks, {len(plan):,} stretches "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
