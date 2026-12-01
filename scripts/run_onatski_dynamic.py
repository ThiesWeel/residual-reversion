"""Does a k that is re-chosen every day destabilize the OU fit? A diagnostic with Onatski's rule.

The method set of run_residualization_dependence.py keeps one definition of "common" over an OU
window, and leaves out rules whose k can switch inside a window. This script measures what that
rule protects against. Three PCA residualizations on the same core stocks and days (252 day window):

  pca2              k = 2, Onatski's median count over 2000 to 2014 (fixed)
  pca_onatski_dyn   k = Onatski's count on each day's own window (1 to 18), so it can switch
  pca18             k = 18, the main method (fixed)

At each month end, for W = 60 day OU windows: how many times k switched inside the window, and for
each pair of methods the agreement measures of residual_reversion/dependence.py, plus each
method's share of admissible windows, OU forecast and signal outcome. Aggregates only:
  onatski_dynamic.csv   per month end: switches of k in the window, k range, and per pair agreement
  onatski_dynamic_methods.csv   per month end and method: the per-method statistics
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
from residual_reversion.factor_count import onatski
from residual_reversion.factor_residuals import fit_window
from residual_reversion.universe import load_panel

L, W, H, K_FIXED, K_MAIN = 252, 60, 5, 2, 18
BUF = W + H + 1
names = ["pca2", "pca_onatski_dyn", "pca18"]

panel = load_panel()
dates = panel.ret.index
r = panel.ret.values
rf = panel.rf.values
x = r - rf[:, None]
elig, finite = panel.eligible.values, np.isfinite(x)
T, N = x.shape
counts = np.vstack([np.zeros(N, dtype=int), np.cumsum(finite, axis=0)])
month_end = np.r_[dates.month[1:] != dates.month[:-1], True]
eval_at = {t + H: t for t in np.flatnonzero(month_end) if t + H < T}

buf = {m: np.full((BUF, N), np.nan, dtype=np.float32) for m in names}
kbuf = np.zeros(BUF, dtype=int)
pair_rows, method_rows = [], []
started = time.time()
for t in range(L, T):
    row = t % BUF
    for m in names:
        buf[m][row] = np.nan
    core = np.flatnonzero(elig[t] & (counts[t] - counts[t - L] == L) & finite[t])
    if len(core) <= K_MAIN + 2:
        continue
    fit = fit_window(x[t - L:t], core, K_MAIN)
    k_dyn = int(np.clip(onatski(fit.lam), 1, K_MAIN))
    kbuf[row] = k_dyn
    zt = (x[t, core] - fit.m) / fit.s
    c = fit.V.T @ zt
    log1p_r = np.log1p(np.maximum(r[t, core], -0.99))
    for m, k in (("pca2", K_FIXED), ("pca_onatski_dyn", k_dyn), ("pca18", K_MAIN)):
        fitted = fit.m + fit.s * (fit.V[:, :k] @ c[:k])
        buf[m][row, core] = log1p_r - np.log1p(np.maximum(rf[t] + fitted, -0.99))

    if t not in eval_at:
        continue
    tau = eval_at[t]
    rows = [(tau - W + 1 + j) % BUF for j in range(W + H)]
    ks = kbuf[rows[:W]]
    blocks = {m: buf[m][rows] for m in names}
    cols = np.flatnonzero(np.all([np.isfinite(b).all(axis=0) for b in blocks.values()], axis=0))
    if len(cols) < 50:
        continue
    fits = {m: window_ou(blocks[m][:W, cols], blocks[m][W:, cols]) for m in names}
    base = {"date": dates[tau], "switches": int(np.sum(ks[1:] != ks[:-1])), "k_min": int(ks.min()),
            "k_max": int(ks.max()), "k_end": int(ks[-1]), "share_days_k_is_2": float(np.mean(ks == K_FIXED))}
    for a, b in itertools.combinations(names, 2):
        pair_rows.append({**base, "a": a, "b": b, **agreement(fits[a], fits[b])})
    for m, o in fits.items():
        sig = o["signal"] != 0
        method_rows.append({**base, "method": m, "n": len(cols), "share_admissible": o["admissible"].mean(),
                            "ou_beats_rw": float((o["err_ou"] < o["err_rw"]).mean()),
                            "signal_hit": float((o["signal_pnl"][sig] > 0).mean()) if sig.any() else np.nan})
    print(f"{dates[tau].date()}  k {ks.min()} to {ks.max()}, {base['switches']} switches  {time.time() - started:5.0f}s",
          flush=True)

pd.DataFrame(pair_rows).to_csv(OUT_DIR / "onatski_dynamic.csv", index=False)
pd.DataFrame(method_rows).to_csv(OUT_DIR / "onatski_dynamic_methods.csv", index=False)
print(f"done in {time.time() - started:.0f}s")
