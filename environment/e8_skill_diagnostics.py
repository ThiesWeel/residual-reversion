"""E8 diagnostic: is OU forecast skill real at all, for any fit window W and horizon H?

Real residuals against the sign flip null: pooled skill 1 - sum e_ou / sum e_rw over eligible stock
days by period, and persistence, the rank correlation of a stock's skill over L forecasts now with
its skill over the next L forecasts. If episodes of good OU performance are real, persistence must be
higher in the real data than in the null. Writes outputs/crsp/environment/skill_diagnostics.csv.
  python environment/e8_skill_diagnostics.py pca18 [--detrend local|joint --d2 a|b]

--detrend and --d2 (added by Claude for the narrative reruns) use the detrended OU fit of
narrative/detrend.py and write skill_diagnostics_<method>_d1c_d2a.csv etc. Default: as before.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from residual_reversion.config import OUT_DIR
import envlib

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("method", nargs="?", default="pca18")
ap.add_argument("--detrend", choices=["none", "local", "joint"], default="none")
ap.add_argument("--d2", choices=["a", "b"], default="a")
args = ap.parse_args()
method = args.method
ou_errors, suffix = envlib.ou_errors, ""
if args.detrend != "none":
    sys.path.insert(0, str(HERE.parent / "narrative"))
    import detrend
    suffix = detrend.tag_suffix(args.detrend, args.d2 == "b")
    ou_errors = lambda x, w, h: detrend.ou_errors_detrended(x, w, h, trend=args.detrend, carry=args.d2 == "b")
p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
elig, dates = p["eligible"].values, p["ret"].index
del p
dY0 = pd.read_pickle(OUT_DIR / f"residuals_daily_k{method[3:]}.pkl")["dY"].values.astype(np.float64)
rng = np.random.default_rng(20261126)
flip = np.where(rng.random(dY0.shape) < 0.5, -1.0, 1.0)
period = np.select([dates <= "2006-12-31", dates <= "2014-12-31", dates <= "2018-12-31"],
                   ["1999-2006", "2007-2014", "2015-2018"], "2019-2025")
cols = np.random.default_rng(1).choice(dY0.shape[1], 1600, replace=False)   # subsample for speed
rows = []
for Wf, Hf, L in [(60, 5, 126), (60, 10, 126), (126, 5, 126), (126, 10, 252), (126, 21, 252), (252, 21, 252), (30, 5, 126)]:
    for kind in ("real", "null"):
        dY = dY0[:, cols] * (flip[:, cols] if kind == "null" else 1.0)
        e_ou, e_rw, _ = ou_errors(dY, Wf, Hf)
        e = elig[:, cols] & np.isfinite(e_ou)
        rec = {"W": Wf, "H": Hf, "L": L, "kind": kind}
        for per in np.unique(period):
            m = e & (period == per)[:, None]
            rec["pooled_" + per] = 1 - e_ou[m].sum() / e_rw[m].sum()
        S = envlib.skill(e_ou, e_rw, L, Hf)
        now, later = S[:-(L + Hf)], S[L + Hf:]
        ok = np.isfinite(now) & np.isfinite(later) & elig[:-(L + Hf)][:, cols]
        idx = np.flatnonzero(ok.ravel())[::50]
        rec["persistence"] = spearmanr(now.ravel()[idx], later.ravel()[idx])[0]
        rec["median_skill"] = float(np.nanmedian(S[elig[:, cols]]))
        rec["share_skill_pos"] = float(np.nanmean(S[elig[:, cols]] > 0))
        rows.append(rec)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
pd.DataFrame(rows).to_csv(OUT_DIR / "environment" / f"skill_diagnostics_{method}{suffix}.csv", index=False)
