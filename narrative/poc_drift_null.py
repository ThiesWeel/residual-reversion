"""Q5: a drift preserving null for the PoC, and the trend test (T3) on the PoC's own windows.

Written by Claude, on your PoC and your hypothesis: detrending was needed there because the
Fama-French portfolios are excess returns, not residuals, and carry the equity premium, while on
the CRSP PCA residuals it is not needed.

Series (each a log index, built with your functions via poc_lib):
  ff       the 381 Fama-French portfolios (excess returns, not residualized), 1990 to 2026
  stocks   FF5 rolling OLS residuals of your stock tickers (your build_stock_windows.py functions on
           Cointegration-Algorithm/data/parquets/pairs, which end in 2024, so fewer windows than your
           stock_windows.parquet; the match with your stored labels is reported)
Nulls on the daily increments of each log index:
  sign_flip         every increment gets a random sign: no drift, no reversion
  drift_preserving  the local drift mu_t (the 252 day centered mean of the increments) is kept, the
                    deviations get a random sign: inc' = mu_t + s_t (inc - mu_t). The equity premium
                    stays, reversion goes.
Outputs (aggregates):
  poc_q5_trend_test.csv     T3 on the PoC windows (126 days, every 5, and 60 days): share of real
                            windows whose |z_gamma| exceeds the null's 95th percentile, with a
                            bootstrap over months; per series kind and null
  poc_q5_deciles.csv/.png   beyond-window deciles by CNN score and by label: real, sign flip, drift
                            preserving, for portfolios and stocks
  poc_q5_summary.csv        rank correlations and means per series kind and sample
  python narrative/poc_drift_null.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import detrend
import poc_lib as pl
from poc_beyond_window import deciles, flipped, window_table, yearly_spearman

OUT = HERE.parent / "results" / "narrative"


def drift_preserving(X: pd.Series, seed: int, span: int = 252) -> pd.Series:
    inc = np.diff(X.values, prepend=X.values[0])
    inc[0] = 0.0
    mu = pd.Series(inc).rolling(span, center=True, min_periods=span // 2).mean().bfill().ffill().values
    s = np.where(np.random.default_rng(seed).random(len(inc)) < 0.5, -1.0, 1.0)
    return pd.Series(X.values[0] + np.cumsum(mu + s * (inc - mu)), X.index)


def stock_series():
    defs = pl.load_poc_defs(pl.BUILD_STOCK, ["load_ff5", "collect_ticker_log_prices", "rolling_ols_idiosyncratic",
                                             "build_log_index"], ["FACTOR_COLS", "OLS_WINDOW", "MIN_OLS_OBS"])
    ff = defs["load_ff5"](pl.FF_FACTORS)
    prices = defs["collect_ticker_log_prices"](pl.COINT / "data" / "parquets" / "pairs")
    for tk in sorted(prices):
        idio = defs["rolling_ols_idiosyncratic"](prices[tk], ff)
        if len(idio) < 252 + pl.N_WIN + 10:
            continue
        yield tk, defs["build_log_index"](idio).dropna()


def trend_z(X: pd.Series, w: int):
    starts, Wm = pl.windows_of(X.values, w, pl.STEP)
    inc = np.diff(Wm, axis=1)
    loc = detrend.window_ou_detrended(inc.T, trend="local")
    return X.index[starts + w - 1], loc["trend"] / inc.std(1, ddof=1)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    sets = pl.poc_split_sets()
    stored = pd.read_parquet(pl.WINDOWS / "stock_windows.parquet", columns=["ticker", "window_start", "rel_delta_mae"])
    tables, trend_rows, match = [], [], []
    for kind, gen in (("ff", pl.ff_portfolio_series()), ("stocks", stock_series())):
        for i, (tk, X) in enumerate(gen):
            series = {"real": X, "sign_flip": flipped(X, 4242 + i), "drift_preserving": drift_preserving(X, 9191 + i)}
            for sample, S in series.items():
                t = window_table(tk, S, sets, sample)
                tables.append(t.assign(kind=kind))
                for w in (126, 60):
                    d, z = trend_z(S, w)
                    trend_rows.append(pd.DataFrame({"kind": kind, "sample": sample, "W": w, "date": d, "z_gamma": z}))
            if kind == "stocks":
                st = stored[stored.ticker == tk]
                starts, _ = pl.windows_of(X.values, pl.N_WIN, pl.STEP)
                m = pd.DataFrame({"window_start": X.index[starts]}).merge(st, on="window_start")
                if len(m):
                    lab = pl.diagnostics(np.stack([X.values[X.index.get_loc(s):X.index.get_loc(s) + pl.N_WIN] for s in m.window_start]))["label"]
                    match.append({"ticker_count": 1, "windows_compared": len(m), "max_abs_label_diff": float(np.max(np.abs(lab - m.rel_delta_mae.values)))})
        print(f"{kind} done ({time.time() - t0:.0f}s)", flush=True)
    t = pd.concat(tables, ignore_index=True)
    tz = pd.concat(trend_rows, ignore_index=True)
    # T3 on the PoC windows
    res = []
    rng = np.random.default_rng(0)
    for (kind, w), g in tz.groupby(["kind", "W"]):
        for null in ("sign_flip", "drift_preserving"):
            q95 = np.quantile(np.abs(g[g["sample"] == null].z_gamma), 0.95)
            for sample in ("real", "sign_flip", "drift_preserving"):
                s = g[g["sample"] == sample]
                hit = (np.abs(s.z_gamma) > q95).groupby(s.date.dt.to_period("M")).agg(["sum", "size"])
                boot = [hit["sum"].values[i].sum() / hit["size"].values[i].sum()
                        for i in (rng.integers(0, len(hit), len(hit)) for _ in range(300))]
                res.append({"kind": kind, "W": w, "null": null, "sample": sample, "windows": len(s), "null_q95_abs": q95,
                            "share_above": hit["sum"].sum() / hit["size"].sum(), "lo90": np.percentile(boot, 5),
                            "hi90": np.percentile(boot, 95), "var_ratio_vs_null": s.z_gamma.var() / g[g["sample"] == null].z_gamma.var(),
                            "median_z_gamma": s.z_gamma.median()})
    pd.DataFrame(res).to_csv(OUT / "poc_q5_trend_test.csv", index=False)
    # beyond-window deciles and summary, H = 21, the PoC label metric
    col = "label_rel_mae_h21"
    decs, summ = [], []
    for (kind, sample), g in t.groupby(["kind", "sample"]):
        for by in ("cnn", "label"):
            decs.append(deciles(g, by, col).assign(kind=kind, sample=sample, by=by))
        ok = g[np.isfinite(g[col])]
        rho, ym, yse = yearly_spearman(ok, "cnn", col)
        summ.append({"kind": kind, "sample": sample, "windows": len(ok), "mean_label": ok.label.mean(),
                     "pass_rate": (ok.label > pl.THRESHOLD).mean(), "mean_beyond": ok[col].mean(),
                     "share_ou_better": (ok[col] > 0).mean(), "spearman_cnn_beyond": rho, "spearman_yearly_se": yse,
                     "spearman_label_beyond": yearly_spearman(ok, "label", col)[0]})
    dec = pd.concat(decs, ignore_index=True)
    dec.to_csv(OUT / "poc_q5_deciles.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "poc_q5_summary.csv", index=False)
    pd.DataFrame(match).agg({"ticker_count": "sum", "windows_compared": "sum", "max_abs_label_diff": "max"}).to_frame().T.to_csv(
        OUT / "poc_q5_stock_rebuild_match.csv", index=False)
    print(pd.DataFrame(res).round(4).to_string(index=False))
    print(s.round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
