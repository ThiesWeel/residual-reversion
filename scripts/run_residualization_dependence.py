"""How much do the spread, the OU fit and the signal depend on the residualization?

The original plan was a chain: residualize -> spread with a fitted OU model -> signals and patterns
-> a model that learns when OU works -> a statement about OU effectiveness. Every step after the
first takes the residualization as given. This script runs sixteen residualizations
(residual_reversion/residualizers.py) on the same stocks and days and measures what changes.

Pass 1 computes each day's eigenvalues (252 day window) and five rules for the number of factors
(residual_reversion/factor_count.py). The Onatski count is fixed at its median over 2000 to 2014
for the pca_onatski method, so that method keeps one k, as every method here must.

Pass 2 computes the residuals causally every day on the core of the point-in-time universe
(complete 252 day window), keeping only stock-days that have a residual under every method, so all
methods are compared on exactly the same stock-days (the 504 day method drops stocks with less
than two years of history, and 1999 to 2000 entirely). At each month end tau and for windows of W = 60 and 126 days, every stock with a
residual under every method on all of tau-W+1 .. tau+h (h = 5) gets, per method, the OU fit, the
admissibility flag, the s-score signal and the outcome of residual_reversion/dependence.py.

Only aggregates are written (no per-stock rows), so all outputs can be published:
  dependence_methods.csv   per month, W and method: stocks, share admissible, median half life,
                           OU vs random walk forecast, signal count and mean signal outcome
  dependence_pairs.csv     per month, W and method pair: rank correlation of the AR(1) slope,
                           overlap of admissible sets, share of signals that agree or are opposite
  dependence_vr.csv        per method: pooled variance ratio VR(q) over 2000 to 2025, q = 5, 20, 60
  dependence_spectrum.csv  per day: core size, the five factor counts, top eigenvalue share, the top 40 eigenvalues
It holds 16 methods x 132 days of residuals in memory, not full residual panels.
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from residual_reversion.config import OUT_DIR
from residual_reversion.dependence import agreement, window_ou
from residual_reversion.factor_count import all_counts
from residual_reversion.factor_residuals import fit_window
from residual_reversion.residualizers import METHODS, residual_stream
from residual_reversion.universe import load_panel

WINDOWS, H, QS = (60, 126), 5, (5, 20, 60)
BUF = max(WINDOWS) + H + 1

panel = load_panel()
dates = panel.ret.index
T, N = panel.ret.shape
names = list(METHODS)
started = time.time()

# pass 1: the spectrum and the factor counts, every day
x = panel.ret.values - panel.rf.values[:, None]
elig, finite = panel.eligible.values, np.isfinite(x)
counts = np.vstack([np.zeros(N, dtype=int), np.cumsum(finite, axis=0)])
spec_rows = []
for t in range(252, T):
    core = np.flatnonzero(elig[t] & (counts[t] - counts[t - 252] == 252) & finite[t])
    if len(core) < 100:
        continue
    lam = fit_window(x[t - 252:t], core, 1).lam
    spec_rows.append({"date": dates[t], "n_core": len(core), **all_counts(lam, len(core), 252),
                      "top_share": lam[0] / len(core), **{f"lam{j + 1}": lam[j] for j in range(40)}})
spec = pd.DataFrame(spec_rows)
spec.to_csv(OUT_DIR / "dependence_spectrum.csv", index=False, float_format="%.5g")
k_onatski = int(spec[spec.date <= "2014-12-31"].k_onatski.median())
print(f"pass 1 done in {time.time() - started:.0f}s; Onatski k fixed at {k_onatski} (median 2000 to 2014)", flush=True)
del x, counts
month_end = np.r_[dates.month[1:] != dates.month[:-1], True]
eval_at = {t + H: t for t in np.flatnonzero(month_end) if t + H < T}

buf = {m: np.full((BUF, N), np.nan, dtype=np.float32) for m in names}
vr = {m: {"n1": np.zeros(N), "s1": np.zeros(N), "s2": np.zeros(N),
          **{f"n{q}": np.zeros(N) for q in QS}, **{f"a{q}": np.zeros(N) for q in QS},
          **{f"b{q}": np.zeros(N) for q in QS}} for m in names}
method_rows, pair_rows = [], []

for t, core, dY, info in residual_stream(panel, k_onatski=k_onatski):
    row = t % BUF
    common = np.all([np.isfinite(dY[m]) if m in dY else np.zeros(len(core), bool) for m in names], axis=0)
    for m in names:
        buf[m][row] = np.nan
        if m in dY:
            buf[m][row, core[common]] = dY[m][common]

    # pooled variance ratios: running sums per stock of daily residuals and of complete q-day sums
    for m in names:
        acc, v = vr[m], buf[m][row, core].astype(float)
        f = np.isfinite(v)
        acc["n1"][core[f]] += 1
        acc["s1"][core[f]] += v[f]
        acc["s2"][core[f]] += v[f] ** 2
        for q in QS:
            rows = [(t - j) % BUF for j in range(q)]
            S = buf[m][rows][:, core].astype(float)
            full = np.isfinite(S).all(axis=0)
            s = S[:, full].sum(axis=0)
            acc[f"n{q}"][core[full]] += 1
            acc[f"a{q}"][core[full]] += s
            acc[f"b{q}"][core[full]] += s ** 2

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
        fits = {m: window_ou(blocks[m][:W, cols], blocks[m][W:, cols]) for m in names}
        for m, o in fits.items():
            sig = o["signal"] != 0
            method_rows.append({
                "date": dates[tau], "W": W, "method": m, "n": len(cols),
                "share_admissible": o["admissible"].mean(),
                "median_half_life": float(np.median(o["half_life"][np.isfinite(o["half_life"])]))
                if np.isfinite(o["half_life"]).any() else np.nan,
                "ou_beats_rw": float((o["err_ou"] < o["err_rw"]).mean()),
                "ou_rel_mse": float(o["err_ou"].sum() / o["err_rw"].sum() - 1),
                "ou_beats_rw_admissible": float((o["err_ou"] < o["err_rw"])[o["admissible"]].mean())
                if o["admissible"].any() else np.nan,
                "n_signal": int(sig.sum()),
                "signal_pnl_mean": float(o["signal_pnl"][sig].mean()) if sig.any() else np.nan,
                "signal_hit": float((o["signal_pnl"][sig] > 0).mean()) if sig.any() else np.nan,
            })
        for a, b in itertools.combinations(names, 2):
            pair_rows.append({"date": dates[tau], "W": W, "a": a, "b": b, **agreement(fits[a], fits[b])})
    print(f"{dates[tau].date()}  {len(cols):5d} stocks  {time.time() - started:6.0f}s", flush=True)

vr_rows = []
for m in names:
    acc = vr[m]
    use = acc["n1"] >= 252
    var1 = acc["s2"][use] / acc["n1"][use] - (acc["s1"][use] / acc["n1"][use]) ** 2
    mu = acc["s1"][use] / acc["n1"][use]
    for q in QS:
        nq = np.maximum(acc[f"n{q}"][use], 1)
        varq = acc[f"b{q}"][use] / nq - 2 * q * mu * acc[f"a{q}"][use] / nq + (q * mu) ** 2   # about each stock's mean
        vr_rows.append({"method": m, "q": q, "VR": float(np.mean(varq / (q * var1))), "stocks": int(use.sum())})

pd.DataFrame(method_rows).to_csv(OUT_DIR / "dependence_methods.csv", index=False)
pd.DataFrame(pair_rows).to_csv(OUT_DIR / "dependence_pairs.csv", index=False)
pd.DataFrame(vr_rows).to_csv(OUT_DIR / "dependence_vr.csv", index=False)
print(f"done in {time.time() - started:.0f}s; written to {OUT_DIR}")
