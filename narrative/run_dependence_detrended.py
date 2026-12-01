"""The sixteen residualization comparison, rerun with the detrended OU fit.

Written by Claude. The comparison itself is scripts/run_residualization_dependence.py (Claude, on
your idea); this script repeats its evaluation loop with the fit of narrative/detrend.py, D1 (c).
It does not recompute the eigenvalue pass: the Onatski count is read from that script's output
(outputs/crsp/dependence_spectrum.csv, median over 2000 to 2014), as it was fixed there.

At each month end tau and for W = 60 and 126, on exactly the stock windows of the original run,
every method gets three fits:
  none     the original fit (dependence.window_ou); reproduces the original dependence_methods.csv
  d1c_d2a  detrended, the trend not carried forward
  d1c_d2b  detrended, the trend carried forward (same fit and signal as d1c_d2a, other forecast)

Outputs (aggregates per month, no per stock rows), in outputs/crsp/narrative/:
  dependence_methods_detrended.csv  per month, W, method and fit: as dependence_methods.csv
  dependence_pairs_detrended.csv    per month and W: every method pair under the detrended fit,
                                    and per method the original against the detrended fit
  python narrative/run_dependence_detrended.py
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from residual_reversion.config import OUT_DIR
from residual_reversion.dependence import agreement, window_ou
from residual_reversion.residualizers import METHODS, residual_stream
from residual_reversion.universe import load_panel
import detrend

WINDOWS, H = (60, 126), 5
BUF = max(WINDOWS) + H + 1
OUT = OUT_DIR / "narrative"


def method_row(o: dict) -> dict:
    sig = o["signal"] != 0
    hl = o["half_life"][np.isfinite(o["half_life"])]
    return {
        "share_admissible": o["admissible"].mean(),
        "median_half_life": float(np.median(hl)) if len(hl) else np.nan,
        "ou_beats_rw": float((o["err_ou"] < o["err_rw"]).mean()),
        "ou_rel_mse": float(o["err_ou"].sum() / o["err_rw"].sum() - 1),
        "ou_beats_rw_admissible": float((o["err_ou"] < o["err_rw"])[o["admissible"]].mean())
        if o["admissible"].any() else np.nan,
        "n_signal": int(sig.sum()),
        "signal_pnl_mean": float(o["signal_pnl"][sig].mean()) if sig.any() else np.nan,
        "signal_hit": float((o["signal_pnl"][sig] > 0).mean()) if sig.any() else np.nan,
        "median_abs_trend": float(np.median(np.abs(o["trend"]))) if "trend" in o else 0.0,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spec = pd.read_csv(OUT_DIR / "dependence_spectrum.csv", usecols=["date", "k_onatski"], parse_dates=["date"])
    k_onatski = int(spec[spec.date <= "2014-12-31"].k_onatski.median())
    panel = load_panel()
    dates = panel.ret.index
    T, N = panel.ret.shape
    names = list(METHODS)
    started = time.time()
    print(f"Onatski k = {k_onatski} (from dependence_spectrum.csv)", flush=True)
    month_end = np.r_[dates.month[1:] != dates.month[:-1], True]
    eval_at = {t + H: t for t in np.flatnonzero(month_end) if t + H < T}
    buf = {m: np.full((BUF, N), np.nan, dtype=np.float32) for m in names}
    method_rows, pair_rows = [], []

    for t, core, dY, info in residual_stream(panel, k_onatski=k_onatski):
        row = t % BUF
        common = np.all([np.isfinite(dY[m]) if m in dY else np.zeros(len(core), bool) for m in names], axis=0)
        for m in names:
            buf[m][row] = np.nan
            if m in dY:
                buf[m][row, core[common]] = dY[m][common]
        if t not in eval_at:
            continue
        tau = eval_at[t]
        for W in WINDOWS:
            rows = [(tau - W + 1 + j) % BUF for j in range(W + H)]
            blocks = {m: buf[m][rows] for m in names}
            have = np.all([np.isfinite(blocks[m]).all(axis=0) for m in names], axis=0)
            cols = np.flatnonzero(have)
            if len(cols) < 50:
                continue
            fits = {}
            for m in names:
                win, ahead = blocks[m][:W, cols], blocks[m][W:, cols]
                fits[(m, "none")] = window_ou(win, ahead)
                fits[(m, "d1c_d2a")] = detrend.window_ou_detrended(win, ahead, "local", carry=False)
                fits[(m, "d1c_d2b")] = detrend.window_ou_detrended(win, ahead, "local", carry=True)
            for (m, fit), o in fits.items():
                method_rows.append({"date": dates[tau], "W": W, "method": m, "fit": fit, "n": len(cols),
                                    **method_row(o)})
            for a, b in itertools.combinations(names, 2):
                pair_rows.append({"date": dates[tau], "W": W, "a": a, "b": b, "fit": "d1c",
                                  **agreement(fits[(a, "d1c_d2a")], fits[(b, "d1c_d2a")])})
            for m in names:
                pair_rows.append({"date": dates[tau], "W": W, "a": m, "b": m, "fit": "none_vs_d1c",
                                  **agreement(fits[(m, "none")], fits[(m, "d1c_d2a")])})
        print(f"{dates[tau].date()}  {len(cols):5d} stocks  {time.time() - started:6.0f}s", flush=True)

    pd.DataFrame(method_rows).to_csv(OUT / "dependence_methods_detrended.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(OUT / "dependence_pairs_detrended.csv", index=False)
    print(f"done in {time.time() - started:.0f}s; written to {OUT}")


if __name__ == "__main__":
    main()
