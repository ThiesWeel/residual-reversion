"""4c: your PoC label on pure noise.

Written by Claude, on your PoC. Random walks of 60, 126 and 252 days, without and with a planted
linear trend (a drift of 0.1 daily standard deviations per day), 10,000 windows per setting, put
through exactly your pipeline: zscore_window, then compute_window_diagnostics (local linear
detrend, demeaning, the AR(1) coefficient without intercept, clipped to [0.01, 0.999], the label),
then your 0.03 threshold. The same noise draws are used with and without the trend, so any
difference between the two is the effect of the trend alone.

Both in-window gains are reported:
  label (MAE)  your label, (MAE_rw - MAE_ou) / MAE_rw
  MSE          (MSE_rw - MSE_ou) / MSE_rw. Without the clip, phi is the least squares slope and
               the random walk (phi = 1) is one of the values it could have taken, so in squared
               error the fitted model could never lose. Your clip to [0.01, 0.999] changes that in
               one case: when the estimate is above 0.9995, the clipped 0.999 is further from it
               than 1 is, and the gain is negative. The share with phi_raw > 0.9995 is reported.
               The MAE label can be negative in any window.
For comparison: the label of your real windows (stored rel_delta_mae of both window files), and
their MSE gain (recomputed with narrative/poc_lib.diagnostics, which reproduces your label).

  python narrative/poc_label_null.py
Writes results/narrative/poc_label_null.csv and poc_label_null.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import poc_lib as pl

OUT = HERE.parent / "results" / "narrative"
QS = (0.05, 0.25, 0.5, 0.75, 0.95)


def simulate(n: int, windows: int, drift: float, seed: int) -> np.ndarray:
    e = np.random.default_rng(seed).standard_normal((windows, n))
    return np.cumsum(e + drift, axis=1)


def poc_labels(raws: np.ndarray) -> pd.DataFrame:
    """Your pipeline, window by window (zscore_window, then compute_window_diagnostics)."""
    f = pl.ff_defs()
    rows = [f["compute_window_diagnostics"](f["zscore_window"](w)) for w in raws]
    out = pd.DataFrame({"label": [r["rel_delta_mae"] for r in rows], "phi_raw": [r["phi_raw"] for r in rows],
                        "trend_tstat": [r["trend_tstat"] for r in rows]})
    out["label_mse"] = pl.diagnostics(raws)["label_mse"]
    return out


def describe(name: str, n: int | None, drift, lab: pd.Series, mse: pd.Series | None, extra=None) -> dict:
    r = {"setting": name, "window": n, "drift_per_sd": drift, "n_windows": len(lab),
         "pass_rate_0.03": float((lab > pl.THRESHOLD).mean()), "mean_label": float(lab.mean()),
         "share_label_negative": float((lab < 0).mean())}
    for q in QS:
        r[f"label_q{int(q * 100):02d}"] = float(lab.quantile(q))
    if mse is not None:
        r["share_mse_negative"] = float((mse < -1e-12).mean())
        r["min_mse_gain"] = float(mse.min())
        r["median_mse_gain"] = float(mse.median())
    if extra is not None and "phi_raw" in extra:
        r["share_phi_raw_above_09995"] = float((extra.pop("phi_raw") > 0.9995).mean())
    r.update({k: v for k, v in (extra or {}).items() if k != "phi_raw"})
    return r


def real_windows():
    cols = pl.train_defs()["SERIES_COLS"]
    st = pd.read_parquet(pl.WINDOWS / "stock_windows.parquet", columns=["rel_delta_mae", "trend_tstat"] + cols)
    st_mse = pl.diagnostics(st[cols].values.astype(np.float64))["label_mse"]
    ff = pd.read_parquet(pl.WINDOWS / "ff_portfolio_windows.parquet", columns=["rel_delta_mae", "trend_tstat"])
    cache = pl.PRIVATE / "poc_windows.parquet"
    ff_mse = pd.read_parquet(cache, columns=["sample", "label_mse"]).query("sample == 'real'").label_mse if cache.exists() else None
    return st, pd.Series(st_mse), ff, ff_mse


def main(windows: int = 10000):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, dists = [], {}
    for i, n in enumerate((60, 126, 252)):
        for drift in (0.0, 0.1):
            raws = simulate(n, windows, drift, seed=100 + i)          # same draws with and without trend
            lab = poc_labels(raws)
            name = f"random walk{' with trend' if drift else ''}"
            extra = {"share_trend_abs_t_gt_2": float((lab.trend_tstat.abs() > 2).mean()), "phi_raw": lab.phi_raw}
            if drift:
                extra["max_abs_label_diff_vs_no_trend"] = float(np.max(np.abs(lab.label.values - dists[(n, 0.0)])))
            dists[(n, drift)] = lab.label.values
            rows.append(describe(name, n, drift, lab.label, lab.label_mse, extra))
    st, st_mse, ff, ff_mse = real_windows()
    rows.append(describe("PoC stock windows", 126, None, st.rel_delta_mae, st_mse,
                         {"share_trend_abs_t_gt_2": float((st.trend_tstat.abs() > 2).mean())}))
    rows.append(describe("PoC Fama-French portfolio windows", 126, None, ff.rel_delta_mae, ff_mse,
                         {"share_trend_abs_t_gt_2": float((ff.trend_tstat.abs() > 2).mean())}))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "poc_label_null.csv", index=False)
    print(res.round(4).to_string(index=False))
    figure(dists[(126, 0.0)], ff.rel_delta_mae.values, st.rel_delta_mae.values, OUT / "poc_label_null.png")
    bins = np.linspace(-0.06, 0.14, 81)                      # histogram counts, for the evidence notebook
    hist = {"bin_left": bins[:-1], "bin_right": bins[1:]}
    for name, x in (("ff_portfolios", ff.rel_delta_mae.values), ("stocks", st.rel_delta_mae.values),
                    *[(f"random_walk_{n}", dists[(n, 0.0)]) for n in (60, 126, 252)]):
        hist[name] = np.histogram(np.clip(x, bins[0], bins[-1]), bins=bins, density=True)[0]
    pd.DataFrame(hist).to_csv(OUT / "poc_label_null_hist.csv", index=False)


def figure(rw, ff, st, path):
    import figstyle
    import matplotlib.pyplot as plt
    figstyle.style()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bins = np.linspace(-0.06, 0.14, 81)
    for x, color, name in ((ff, figstyle.REAL, "PoC Fama-French portfolio windows"),
                           (st, figstyle.THIRD, "PoC stock windows"),
                           (rw, figstyle.NULL, "pure random walks (126 days)")):
        ax.hist(np.clip(x, bins[0], bins[-1]), bins=bins, density=True, histtype="step", linewidth=2,
                color=color, label=name)
    ax.axvline(pl.THRESHOLD, color=figstyle.TEXT2, linewidth=1, linestyle="--")
    ax.text(pl.THRESHOLD + 0.004, ax.get_ylim()[1] * 0.92, "admissible above 0.03", color=figstyle.TEXT2, fontsize=9)
    ax.set_xlabel("in-window label: relative MAE gain of AR(1) over the random walk")
    ax.set_ylabel("density")
    ax.legend(loc="upper right")
    ax.set_title("Your label on real windows and on pure random walks", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
