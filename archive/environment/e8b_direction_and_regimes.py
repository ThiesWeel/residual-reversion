"""E8b: (1) does the OU forecast direction carry information that the noisy b spoils, and
(2) are there persistent periods in which pooled OU skill beats the null?

(1) lambda* = sum(move * pred) / sum(pred^2) pooled over eligible stock days, by period: the scaling of
    the OU forecast that minimizes squared error. lambda* = 1 means the forecast is right in size;
    0 < lambda* < 1 means right in direction but too large; real minus null is the information.
(2) monthly pooled skill real minus null, and its autocorrelation: an environment level regime.
Writes outputs/crsp/environment/direction_<method>.csv and regimes_<method>.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from residual_reversion.config import OUT_DIR
import envlib

method = sys.argv[1] if len(sys.argv) > 1 else "pca18"
p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
elig, dates = p["eligible"].values, p["ret"].index
del p
dY0 = pd.read_pickle(OUT_DIR / f"residuals_daily_k{method[3:]}.pkl")["dY"].values.astype(np.float64)
flip = np.where(np.random.default_rng(20261126).random(dY0.shape) < 0.5, -1.0, 1.0)
year = dates.year.values
month = dates.to_period("M")
dir_rows, reg = [], {}
for Wf, Hf in [(60, 5), (126, 5), (126, 21)]:
    acc = {}
    for kind in ("real", "null"):
        num = np.zeros(len(dates)); den = np.zeros(len(dates)); so = np.zeros(len(dates)); sr = np.zeros(len(dates))
        for c0 in range(0, dY0.shape[1], 800):
            sl = slice(c0, c0 + 800)
            dY = dY0[:, sl] * (flip[:, sl] if kind == "null" else 1.0)
            fin = np.isfinite(dY)
            Y = np.cumsum(np.where(fin, dY, 0.0), axis=0)
            e_ou, e_rw, b = envlib.ou_errors(dY, Wf, Hf)
            move = np.full_like(Y, np.nan); move[:-Hf] = Y[Hf:] - Y[:-Hf]
            # pred recovered from the errors: e_ou = (move - pred)^2 and sign from b, recompute directly
            pred = move - np.sign(move) * 0  # placeholder replaced below
            ok = np.isfinite(e_ou) & elig[:, sl]
            # move - pred = +-sqrt(e_ou); solve sign via e_rw and e_ou: pred = move -/+ sqrt(e_ou); pick by
            # recomputing the forecast with the same formula as envlib.ou_errors
            pred = _ = None
            n = Wf - 1
            y0 = np.vstack([np.full((1, Y.shape[1]), np.nan), Y[:-1]]); y0z = np.nan_to_num(y0)
            S0, S1 = envlib._roll(y0z, n), envlib._roll(Y, n)
            a = (S1 - b * S0) / n
            okb = (b > 0) & (b < 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                pred = np.where(okb, (1 - b ** Hf) * (a / (1 - b) - Y), 0.0)
            num += np.where(ok, move * pred, 0).sum(1); den += np.where(ok, pred * pred, 0).sum(1)
            so += np.where(ok, e_ou, 0).sum(1); sr += np.where(ok, e_rw, 0).sum(1)
        acc[kind] = (num, den, so, sr)
        for per, m in [("1999-2006", year <= 2006), ("2007-2014", (year > 2006) & (year <= 2014)),
                       ("2015-2018", (year > 2014) & (year <= 2018)), ("2019-2025", year > 2018)]:
            dir_rows.append({"W": Wf, "H": Hf, "kind": kind, "period": per, "lambda": num[m].sum() / den[m].sum(),
                             "skill": 1 - so[m].sum() / sr[m].sum(),
                             "skill_at_lambda": (num[m].sum() ** 2 / den[m].sum()) / sr[m].sum()})
    mm = pd.DataFrame({"so_r": acc["real"][2], "sr_r": acc["real"][3], "so_n": acc["null"][2],
                       "sr_n": acc["null"][3]}, index=dates).groupby(month).sum()
    d = (1 - mm.so_r / mm.sr_r) - (1 - mm.so_n / mm.sr_n)
    reg[f"W{Wf}_H{Hf}"] = d
    print(f"W={Wf} H={Hf}: monthly skill real minus null: mean {d.mean():+.4f}, sd {d.std():.4f}, "
          f"share > 0 {np.mean(d > 0):.2f}, autocorr lag 1 {d.autocorr(1):+.2f}, lag 3 {d.autocorr(3):+.2f}", flush=True)
dr = pd.DataFrame(dir_rows)
dr.to_csv(OUT_DIR / "environment" / f"direction_{method}.csv", index=False)
pd.DataFrame(reg).to_csv(OUT_DIR / "environment" / f"regimes_{method}.csv")
print(dr.pivot_table(index=["W", "H", "period"], columns="kind", values=["lambda", "skill_at_lambda"]).round(4).to_string())
