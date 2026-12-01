"""4b: your PoC label is a function of the CNN's input.

Written by Claude, on your PoC. The label (relative MAE gain of the one step AR(1) forecast over the
random walk on the detrended window) is recomputed with your own compute_window_diagnostics after
random transformations of the raw window:
  shift          raw + a                       (a random level)
  scale          raw * s, s > 0                (a random positive scale, 0.001 to 1000)
  shift_scale    a + s * raw
  trend          raw + a + b t                 (a random linear trend, removed by the detrending)
  zscore         your zscore_window(raw), the window the CNN is given
and compared with the label of the raw window. If every difference is zero up to rounding, the
label is an exact function of the z-scored window, which is the CNN's input: the detrending on the
label side and the raw input on the network side are not a separation (narrative section 6).

Data: 3,000 or more Fama-French portfolio windows (raw, rebuilt with your build_log_index), and the
stock windows of your stock_windows.parquet, for which only the z-scored series is stored: there the
label recomputed from the z-scored series is compared with your stored label.

  python narrative/poc_label_invariance.py
Writes results/narrative/poc_label_invariance.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import poc_lib as pl

OUT = HERE.parent / "results" / "narrative"


def transforms(raw: np.ndarray, rng) -> dict:
    n = len(raw)
    sd = raw.std() or 1.0
    a = rng.normal(0, 100) * sd
    s = 10 ** rng.uniform(-3, 3)
    b = rng.normal(0, 1) * sd / n * 10
    return {"shift": raw + a, "scale": raw * s, "shift_scale": a + s * raw,
            "trend": raw + a + b * np.arange(n)}


def invariance(raws: np.ndarray, seed: int = 0) -> pd.DataFrame:
    f = pl.ff_defs()
    diag, zscore = f["compute_window_diagnostics"], f["zscore_window"]
    rng = np.random.default_rng(seed)
    diffs = {k: [] for k in ("shift", "scale", "shift_scale", "trend", "zscore")}
    phis = {k: [] for k in diffs}
    for raw in raws:
        base = diag(raw)
        for k, w in {**transforms(raw, rng), "zscore": zscore(raw)}.items():
            o = diag(w)
            diffs[k].append(abs(o["rel_delta_mae"] - base["rel_delta_mae"]))
            phis[k].append(abs(o["phi_raw"] - base["phi_raw"]))
    return pd.DataFrame([{"data": "ff_portfolio_raw", "transform": k, "n_windows": len(v),
                          "max_abs_diff_label": float(np.max(v)), "mean_abs_diff_label": float(np.mean(v)),
                          "max_abs_diff_phi": float(np.max(phis[k]))} for k, v in diffs.items()])


def stock_check(n: int = 5000, seed: int = 1) -> pd.DataFrame:
    cols = pl.train_defs()["SERIES_COLS"]
    st = pd.read_parquet(pl.WINDOWS / "stock_windows.parquet", columns=["rel_delta_mae"] + cols)
    st = st.sample(n=min(n, len(st)), random_state=seed)
    d = pl.diagnostics(st[cols].values.astype(np.float64))
    diff = np.abs(d["label"] - st.rel_delta_mae.values)
    return pd.DataFrame([{"data": "stock_zscored_series", "transform": "label from the stored z-scored input vs stored label",
                          "n_windows": len(st), "max_abs_diff_label": float(diff.max()),
                          "mean_abs_diff_label": float(diff.mean()), "max_abs_diff_phi": np.nan}])


def main(n_windows: int = 3000):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    raws = []
    series = list(pl.ff_portfolio_series())
    per = int(np.ceil(n_windows / len(series)))
    for _, X in series:
        starts, Wm = pl.windows_of(X.values, pl.N_WIN, pl.STEP)
        raws.extend(Wm[rng.choice(len(starts), per, replace=False)])
    res = pd.concat([invariance(np.array(raws)), stock_check()], ignore_index=True)
    res.to_csv(OUT / "poc_label_invariance.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
