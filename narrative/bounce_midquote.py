"""Is the short bounce bid-ask bounce? The lag table of the residual moves, from closing prices and from midquotes.

Same stocks, days and statistic as narrative/ou_null_diagnosis.py (a): the e8 subsample of 1,600 stocks, PCA residuals
with k = 18, eligible stock days, 1999 to 2025, autocorrelation pooled over stock days, 90% intervals from months
drawn with replacement.

The midquote residual move is the closing one plus the change in log(midquote / closing price):
    dY_mid(t) = dY(t) + log(m_t / P_t) - log(m_{t-1} / P_{t-1}),   m = (bid + ask) / 2.
The factor part of a stock's residual is estimated from about 1,000 stocks a day, so swapping one stock's closing return
for its midquote return barely moves it; this is an approximation that avoids rerunning the PCA. A day counts only if
the closing bid and ask are valid on it and on the day before (bid > 0, ask > bid, spread below 20% of the midquote).
The closing-price table is reported both on all eligible days and on the same days as the midquote table.

  python narrative/bounce_midquote.py            reads dlyprc, dlybid, dlyask from the CRSP DuckDB file
  MQ_PARQUET_DIR=... python narrative/bounce_midquote.py   reads the same columns from yearly parquet exports
A Roll (1984) consistency check per period: the effective spread implied by the drop in lag one autocorrelation from
closing prices to midquotes, s = 2 sigma sqrt(-(rho_close - rho_mid)), with sigma the median daily residual sd of the
stocks, against the median quoted closing spread (ask - bid) / midquote on the same stock days.
Writes results/narrative/q6_autocorrelation_midquote.csv and results/narrative/bounce_roll_check.csv (aggregates only).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from ou_null_diagnosis import autocorr  # noqa: E402

OUT = HERE.parent / "results" / "narrative" / "q6_autocorrelation_midquote.csv"
ROLL = HERE.parent / "results" / "narrative" / "bounce_roll_check.csv"


def quotes(permnos, start, end) -> pd.DataFrame:
    d = os.environ.get("MQ_PARQUET_DIR")
    if d:
        q = pd.concat([pd.read_parquet(f) for f in sorted(Path(d).glob("ba_*.parquet"))])
    else:
        import duckdb
        from residual_reversion.config import CRSP_DB
        con = duckdb.connect(str(CRSP_DB), read_only=True)
        con.register("p", pd.DataFrame({"permno": list(permnos)}))
        q = con.sql(f"select permno, dlycaldt, dlyprc, dlybid, dlyask from dsf_v2 where permno in (select permno from p) "
                    f"and dlycaldt between '{start}' and '{end}'").df()
    q["dlycaldt"] = pd.to_datetime(q["dlycaldt"])
    return q


def main():
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    dates = p["ret"].index
    cols = np.random.default_rng(1).choice(p["ret"].shape[1], 1600, replace=False)   # e8's subsample
    permnos = p["ret"].columns[cols]
    elig = p["eligible"].values[:, cols]
    del p
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"].values[:, cols].astype(np.float64)
    q = quotes(permnos, (dates[0] - pd.Timedelta(days=40)).date(), dates[-1].date())
    grid = lambda c: q.pivot_table(index="dlycaldt", columns="permno", values=c).reindex(index=dates, columns=permnos).values
    prc, bid, ask = np.abs(grid("dlyprc")), grid("dlybid"), grid("dlyask")
    mid = (bid + ask) / 2
    ok = (bid > 0) & (ask > bid) & ((ask - bid) / mid < 0.2) & (prc > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(ok, np.log(mid / prc), np.nan)
    adj = np.full_like(r, np.nan)
    adj[1:] = r[1:] - r[:-1]
    both = np.isfinite(adj) & np.isfinite(dY) & elig
    dY_mid = np.where(both, dY + np.nan_to_num(adj), np.nan)
    rows = []
    for name, x, e in (("close, all eligible days", dY, elig), ("close, days with valid quotes", dY, both),
                       ("midquote, days with valid quotes", dY_mid, both)):
        a = autocorr(x, e, dates)
        a.insert(0, "returns", name)
        rows.append(a)
    out = pd.concat(rows, ignore_index=True)
    out["coverage"] = both.sum() / (elig & np.isfinite(dY)).sum()
    out.to_csv(OUT, index=False)
    print(out[out.period == "all"].round(4).to_string(index=False))
    print(out[out.lag == 1].round(4).to_string(index=False))
    from ou_null_diagnosis import PERIODS
    per = np.select([dates <= pd.Timestamp(x) for _, x in PERIODS], [p_ for p_, _ in PERIODS], "")
    rel = np.where(both, (ask - bid) / mid, np.nan)
    rows = []
    for p_name, _ in PERIODS:
        m = per == p_name
        sd = np.nanstd(np.where(both[m], dY[m], np.nan), axis=0, ddof=1)
        sigma = float(np.nanmedian(sd[np.isfinite(sd) & (np.sum(both[m], 0) > 50)]))
        r1 = out[(out.lag == 1) & (out.period == p_name)].set_index("returns")["autocorr"]
        drop = r1["close, days with valid quotes"] - r1["midquote, days with valid quotes"]
        rows.append({"period": p_name, "rho1_close": r1["close, days with valid quotes"], "rho1_mid": r1["midquote, days with valid quotes"],
                     "sigma_median": sigma, "roll_spread_bp": 1e4 * 2 * sigma * np.sqrt(max(-drop, 0)),
                     "quoted_spread_median_bp": 1e4 * float(np.nanmedian(rel[m]))})
    roll = pd.DataFrame(rows)
    roll.to_csv(ROLL, index=False)
    print(roll.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
