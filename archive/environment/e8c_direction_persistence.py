"""E8c: is the OU forecast's directional information persistent per stock?

rho_L(t) = sum(move * pred) / sqrt(sum pred^2 * sum move^2) over the last L resolved forecasts of a stock
(an uncentered correlation of OU forecast and realized move). If some stocks are in genuine OU phases,
rho now predicts rho over the next L forecasts more in the real data than in the sign flip null.
Writes outputs/crsp/environment/direction_persistence_<method>.csv.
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


def forecasts(dY, Wf, Hf):
    """pred and move by forecast day, NaN where invalid (same formula as envlib.ou_errors)."""
    e_ou, e_rw, b = envlib.ou_errors(dY, Wf, Hf)
    fin = np.isfinite(dY)
    Y = np.cumsum(np.where(fin, dY, 0.0), axis=0)
    n = Wf - 1
    y0z = np.nan_to_num(np.vstack([np.full((1, Y.shape[1]), np.nan), Y[:-1]]))
    a = (envlib._roll(Y, n) - b * envlib._roll(y0z, n)) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        pred = np.where((b > 0) & (b < 1), (1 - b ** Hf) * (a / (1 - b) - Y), 0.0)
    move = np.full_like(Y, np.nan); move[:-Hf] = Y[Hf:] - Y[:-Hf]
    ok = np.isfinite(e_ou)
    return np.where(ok, pred, np.nan), np.where(ok, move, np.nan)


def rho(pred, move, L, Hf, min_share=0.9):
    ok = np.isfinite(pred)
    pm = envlib._roll(np.where(ok, pred * move, 0), L)
    pp = envlib._roll(np.where(ok, pred * pred, 0), L)
    mm = envlib._roll(np.where(ok, move * move, 0), L)
    c = envlib._roll(ok.astype(float), L)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where((c >= min_share * L) & (pp > 0) & (mm > 0), pm / np.sqrt(pp * mm), np.nan)
    out = np.full_like(r, np.nan); out[Hf:] = r[:-Hf]
    return out


if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else "pca18"
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    elig = p["eligible"].values
    del p
    dY0 = pd.read_pickle(OUT_DIR / f"residuals_daily_k{method[3:]}.pkl")["dY"].values.astype(np.float64)
    flip = np.where(np.random.default_rng(20261126).random(dY0.shape) < 0.5, -1.0, 1.0)
    cols = np.random.default_rng(1).choice(dY0.shape[1], 1600, replace=False)
    rows = []
    for Wf, Hf, L in [(60, 5, 126), (60, 5, 252), (126, 5, 252), (126, 21, 252)]:
        for kind in ("real", "null"):
            dY = dY0[:, cols] * (flip[:, cols] if kind == "null" else 1.0)
            pred, move = forecasts(dY, Wf, Hf)
            R = rho(pred, move, L, Hf)
            gap = L + Hf
            now, later = R[:-gap], R[gap:]
            ok = np.isfinite(now) & np.isfinite(later) & elig[:-gap][:, cols]
            idx = np.flatnonzero(ok.ravel())[::25]
            x, y = now.ravel()[idx], later.ravel()[idx]
            top = x >= np.quantile(x, 0.9)
            rec = {"W": Wf, "H": Hf, "L": L, "kind": kind, "mean_rho": float(np.mean(x)),
                   "persistence": spearmanr(x, y)[0], "later_rho_if_top10": float(y[top].mean()),
                   "later_rho_if_rest": float(y[~top].mean())}
            rows.append(rec)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "environment" / f"direction_persistence_{method}.csv", index=False)
