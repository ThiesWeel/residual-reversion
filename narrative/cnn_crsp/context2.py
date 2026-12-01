"""Daily context arrays for the second CNN design (DESIGN.md, Inputs), aligned to residuals_daily_k18.pkl's dates and
PERMNOs. Written by Claude, 1 December 2026. Private (CRSP derived, per stock): outputs/narrative/cnn_crsp/v2/.

  turnover.npy  (T, N) float32  dlyvol / shrout (dsf_v2), NaN where missing
  caprank.npy   (T, N) float32  percentile rank of dlycap at the day's close among the universe stocks that day
  mvol.npy      (T,)            root mean square of all residual returns over the 20 days up to t
  disp.npy      (T,)            cross sectional sd of the residual returns of day t
  axes.npz      dates, permnos

  python narrative/cnn_crsp/context2.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import cnn2lib as c2  # noqa: E402


def main():
    t0 = time.time()
    from residual_reversion.config import CRSP_DB_PATH, OUT_DIR
    c2.PRIVATE.mkdir(parents=True, exist_ok=True)
    d = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    dates = d.index.values.astype("datetime64[D]")
    perm = np.asarray(d.columns).astype(np.int64)
    V = d.values
    del d
    T, Np = V.shape
    fin = np.isfinite(V)
    sq, cnt, disp = np.zeros(T), fin.sum(1), np.full(T, np.nan)
    for a in range(0, T, 500):
        b = V[a:a + 500].astype(np.float64)
        sq[a:a + 500] = np.nansum(b ** 2, 1)
        with np.errstate(invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                disp[a:a + 500] = np.nanstd(b, 1, ddof=1)
    cs, cc = np.r_[0.0, np.cumsum(sq)], np.r_[0, np.cumsum(cnt)]
    t = np.arange(19, T)
    mvol = np.full(T, np.nan)
    n20 = cc[t + 1] - cc[t - 19]
    mvol[t] = np.where(n20 > 0, np.sqrt((cs[t + 1] - cs[t - 19]) / np.maximum(n20, 1)), np.nan)
    np.save(c2.PRIVATE / "mvol.npy", mvol)
    np.save(c2.PRIVATE / "disp.npy", disp)
    np.savez(c2.PRIVATE / "axes.npz", dates=dates, permnos=perm)
    del V, fin
    print(f"market series done ({time.time() - t0:.0f}s)", flush=True)

    # turnover from dsf_v2, in chunks of PERMNOs
    import duckdb
    turn = np.lib.format.open_memmap(c2.PRIVATE / "turnover.npy", mode="w+", dtype=np.float32, shape=(T, Np))
    turn[:] = np.nan
    di = pd.Index(pd.to_datetime(dates))
    col = {int(p): j for j, p in enumerate(perm)}
    con = duckdb.connect(str(CRSP_DB_PATH), read_only=True)
    try:
        for a in range(0, Np, 400):
            ch = [int(p) for p in perm[a:a + 400]]
            q = con.execute("""select permno, dlycaldt, dlyvol, shrout from dsf_v2
                               where permno in (select unnest(?)) and dlycaldt between ? and ?""",
                            [ch, str(dates[0]), str(dates[-1])]).df()
            q = q[(q.shrout > 0) & q.dlyvol.notna()]
            r = di.get_indexer(pd.to_datetime(q.dlycaldt))
            k = r >= 0
            cols = np.array([col[int(p)] for p in q.permno.values[k]])
            turn[r[k], cols] = (q.dlyvol.values[k] / q.shrout.values[k]).astype(np.float32)
            del q
    finally:
        con.close()
    turn.flush()
    del turn
    print(f"turnover done ({time.time() - t0:.0f}s)", flush=True)

    # market cap rank within the universe (the pipeline's eligible set) at each day's close
    pan = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    cap, elig = pan["cap"], pan["eligible"]
    del pan
    cap = cap.reindex(index=pd.to_datetime(dates)).astype(np.float32)
    elig = elig.reindex(index=pd.to_datetime(dates)).fillna(False).astype(bool)
    capv = np.where(elig.values, cap.values, np.nan)
    pcols = np.asarray(cap.columns).astype(np.int64)
    del cap, elig
    rank = pd.DataFrame(capv).rank(axis=1, pct=False).values
    n = np.isfinite(capv).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = (rank - 1) / np.maximum(n - 1, 1)[:, None]
    del capv, rank
    cr = np.lib.format.open_memmap(c2.PRIVATE / "caprank.npy", mode="w+", dtype=np.float32, shape=(T, Np))
    cr[:] = np.nan
    pj = {int(p): j for j, p in enumerate(pcols)}
    for j, p in enumerate(perm):
        if int(p) in pj:
            cr[:, j] = pct[:, pj[int(p)]]
    cr.flush()
    print(f"cap rank done; {np.isfinite(pct).sum(1).mean():.0f} universe stocks a day on average ({time.time() - t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    main()
