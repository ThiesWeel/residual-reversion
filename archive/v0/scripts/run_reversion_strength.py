"""Pooled reversion strength of the residuals, overall and per period. Writes outputs/reversion_*.csv."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ou_judge.config import CFG, OUT_DIR
from ou_judge.dataset import build_residuals
from ou_judge.reversion import (block_bootstrap, fit_two_component, permutation_null,
                                variance_ratios, vol_standardize)

QS = np.r_[1, 2, 3, 5, 10, 15, 20, 30, 40, 60]
t0 = time.time()
res = build_residuals(CFG)
dY = res.dY.dropna(how="all")
raw = dY.values
std = vol_standardize(raw)[60:]
dates = dY.index[60:]
raw = raw[60:]

rows, fits = [], []
for name, R in (("vol-standardized", std), ("raw", raw)):
    vr = variance_ratios(R, QS)
    boot = block_bootstrap(R, lambda X: variance_ratios(X, QS), n_boot=200)
    perm = permutation_null(R, lambda X: variance_ratios(X, QS), n_perm=100)
    for k, q in enumerate(QS):
        rows.append({"returns": name, "q": q, "VR": vr[k],
                     "boot_lo": np.quantile(boot[:, k], 0.025), "boot_hi": np.quantile(boot[:, k], 0.975),
                     "null_mean": perm[:, k].mean(),
                     "null_lo": np.quantile(perm[:, k], 0.025), "null_hi": np.quantile(perm[:, k], 0.975)})
    f = fit_two_component(QS, vr)
    fb = [fit_two_component(QS, v) for v in boot]
    fits.append({"returns": name, **f,
                 "pi_lo": np.quantile([x["pi"] for x in fb], 0.025), "pi_hi": np.quantile([x["pi"] for x in fb], 0.975),
                 "hl_lo": np.quantile([x["half_life"] for x in fb], 0.025),
                 "hl_hi": np.quantile([x["half_life"] for x in fb], 0.975)})
    print(f"{name} done {time.time() - t0:.0f}s", flush=True)

# per two-year period, vol-standardized
per = []
years = dates.year
for y0 in range(2007, 2025, 2):
    m = (years >= y0) & (years < y0 + 2)
    R = std[m]
    vr = variance_ratios(R, QS)
    boot = block_bootstrap(R, lambda X: variance_ratios(X, QS), block=21, n_boot=100)
    f = fit_two_component(QS, vr)
    per.append({"period": f"{y0}-{min(y0 + 1, 2024)}", "VR5": vr[list(QS).index(5)], "VR20": vr[list(QS).index(20)],
                "VR5_lo": np.quantile(boot[:, 3], 0.025), "VR5_hi": np.quantile(boot[:, 3], 0.975),
                "VR20_lo": np.quantile(boot[:, 6], 0.025), "VR20_hi": np.quantile(boot[:, 6], 0.975),
                "pi": f["pi"], "half_life": f["half_life"]})

pd.DataFrame(rows).to_csv(OUT_DIR / "reversion_vr.csv", index=False)
pd.DataFrame(fits).to_csv(OUT_DIR / "reversion_fit.csv", index=False)
pd.DataFrame(per).to_csv(OUT_DIR / "reversion_periods.csv", index=False)
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(pd.DataFrame(fits).round(4).to_string(index=False))
print(pd.DataFrame(per).round(4).to_string(index=False))
print(f"done in {time.time() - t0:.0f}s")
