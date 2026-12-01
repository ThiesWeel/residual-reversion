"""Step 4: does the residual reversion survive the daily universe, and is it outside the pipeline null?

Residuals use the k chosen in step 3 (outputs/crsp/k_choice.csv); k = 6 and 50 are run as a
sensitivity check on the real data only.
Panels, all scored over 2007 to 2024 so they cover the same dates:
  balanced    the 659 stocks with every day from 2006 to 2024 (survivorship-biased)
  daily       the top 25% universe each day, delisted stocks included
  survivors   the daily universe, restricted to stocks still listed at the end of 2024
Null: dates permuted within each calendar year, the same permutation for every stock, then the
whole pipeline is rerun. Within-year shuffling keeps the universe's composition (who is listed in
which year) and the cross-sectional correlation, and destroys the order of days.
Writes outputs/crsp/reversion_replication.csv and outputs/crsp/residuals_daily_k{k}.pkl.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from residual_reversion.config import CFG, OUT_DIR, PanelConfig
from residual_reversion.decorrelation import chosen_k
from residual_reversion.data import load_prices, simple_returns
from residual_reversion.factor_residuals import two_stage_residuals
from residual_reversion.reversion import fit_two_component, variance_ratios_gaps, vol_standardize
from residual_reversion.universe import Panel, balanced_panel, load_panel

QS = [1, 2, 3, 5, 10, 15, 20, 30, 40, 60]
N_NULL = 8
SCORE = slice("2007-01-01", "2024-12-31")
t0 = time.time()

K = chosen_k()
pc = PanelConfig()
print(f"k = {K}", flush=True)


def vr_rows(dY: pd.DataFrame, panel_name: str, rep=None) -> list:
    R = dY.loc[SCORE].values.astype(float)
    rows = []
    for kind, X in (("vol-standardized", vol_standardize(R)), ("raw", R)):
        for q, v in zip(QS, variance_ratios_gaps(X, QS)):
            rows.append({"panel": panel_name, "rep": rep, "returns": kind, "q": q, "VR": v})
    return rows


def permute_within_years(panel: Panel, rng) -> Panel:
    years = panel.ret.index.year.values
    perm = np.concatenate([rng.permutation(np.flatnonzero(years == y)) for y in np.unique(years)])
    idx = panel.ret.index
    return Panel(pd.DataFrame(panel.ret.values[perm], idx, panel.ret.columns),
                 pd.DataFrame(panel.eligible.values[perm], idx, panel.ret.columns),
                 panel.industry[perm], pd.Series(panel.rf.values[perm], idx), pd.Series(panel.market.values[perm], idx))


rows = []
daily = load_panel(pc)
dY, spectrum = two_stage_residuals(daily, K, pc.window, pc.min_obs)
pd.to_pickle({"dY": dY, "spectrum": spectrum, "k": K}, OUT_DIR / f"residuals_daily_k{K}.pkl")
rows += vr_rows(dY, "daily")
alive = daily.ret.loc["2024-12-31"].notna()
rows += vr_rows(dY.loc[:, alive.values], "survivors")
print(f"daily universe done {time.time() - t0:.0f}s", flush=True)

ret = simple_returns(load_prices(CFG))
bal = balanced_panel(ret, daily.rf.reindex(ret.index), daily.market.reindex(ret.index))
dY_bal, _ = two_stage_residuals(bal, K, pc.window, pc.min_obs)
rows += vr_rows(dY_bal, "balanced")
print(f"balanced done {time.time() - t0:.0f}s", flush=True)

for k_alt in (6, 50):
    d, _ = two_stage_residuals(daily, k_alt, pc.window, pc.min_obs)
    pd.to_pickle({"dY": d, "k": k_alt}, OUT_DIR / f"residuals_daily_k{k_alt}.pkl")
    rows += vr_rows(d, f"daily k={k_alt}")
print(f"sensitivity done {time.time() - t0:.0f}s", flush=True)

rng = np.random.default_rng(0)
for rep in range(N_NULL):
    d, _ = two_stage_residuals(permute_within_years(daily, rng), K, pc.window, pc.min_obs)
    rows += vr_rows(d, "daily null", rep)
    b, _ = two_stage_residuals(permute_within_years(bal, rng), K, pc.window, pc.min_obs)
    rows += vr_rows(b, "balanced null", rep)
    print(f"null rep {rep + 1}/{N_NULL} {time.time() - t0:.0f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "reversion_replication.csv", index=False)
pd.set_option("display.width", 200)
wide = df[df.returns == "vol-standardized"].groupby(["panel", "q"])["VR"].agg(["mean", "min", "max"]).unstack(0)
print(wide.round(4).to_string())
for p in ("balanced", "daily", "survivors"):
    v = df[(df.panel == p) & (df.returns == "vol-standardized")].sort_values("q")
    print(p, {k: round(float(x), 3) for k, x in fit_two_component(v.q.values, v.VR.values).items()})
