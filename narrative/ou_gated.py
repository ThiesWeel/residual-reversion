"""Q7, as Claude read it from the evidence notebook brief (the Q7 message itself did not arrive):
was OU fitted on windows that were never mean reverting? OU skill on gated windows only.

Written by Claude. e8 subsample (1,600 stocks), PCA k = 18 residuals, eligible stock days, W = 60,
H = 5, with and without detrending (D1 (c), D2 (a)). A forecast counts only if its window passes a
mean reversion gate, fixed before looking at results:
  admissible   0 < phi < 1 and mean reversion time -1 / ln phi below W / 2 (dependence.py's rule)
  adf          the Dickey Fuller test (constant, no lags) on the window's cumulated residual rejects
               a unit root at 5% (MacKinnon p-value)
  both         admissible and adf
Reported per gate, real against the sign flip null (3 draws): the share of windows passing, and the
pooled skill 1 - sum e_ou / sum e_rw over the passing forecasts, overall and by period.

  python narrative/ou_gated.py
Writes results/narrative/q7_gated.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "environment")]
import detrend
import envlib

OUT = HERE.parent / "results" / "narrative"
W, H = 60, 5
PERIODS = [("1999-2006", "2006-12-31"), ("2007-2014", "2014-12-31"), ("2015-2018", "2018-12-31"), ("2019-2025", "2099-12-31")]


def rolling_adf_p(dY: np.ndarray, w: int = W) -> np.ndarray:
    """Dickey Fuller p-value (constant, no lags) of each rolling window's cumulated residual, from rolling sums."""
    from statsmodels.tsa.adfvalues import mackinnonp
    fin = np.isfinite(dY)
    Y = np.cumsum(np.where(fin, dY, 0.0), axis=0)
    y0 = np.vstack([np.full((1, Y.shape[1]), np.nan), Y[:-1]])
    y0z = np.nan_to_num(y0)
    n = w - 1
    R = envlib._roll
    S0, S1, S00, S01, S11 = R(y0z, n), R(Y, n), R(y0z * y0z, n), R(y0z * Y, n), R(Y * Y, n)
    V00, C01, V11 = S00 - S0 * S0 / n, S01 - S0 * S1 / n, S11 - S1 * S1 / n
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = C01 / V00
        sse = np.maximum(V11 - phi * C01, 1e-300)
        t = (phi - 1) / np.sqrt(sse / (n - 2) / V00)
    grid = np.linspace(-12, 4, 3201)
    pg = np.array([mackinnonp(x, regression="c", N=1) for x in grid])
    return np.where(np.isfinite(t), np.interp(t, grid, pg), np.nan)


def gated(dY: np.ndarray, elig: np.ndarray, dates, trend: str, chunk: int = 400) -> list:
    per = np.select([dates <= pd.Timestamp(e) for _, e in PERIODS], [p for p, _ in PERIODS], "")
    acc = {}
    for c0 in range(0, dY.shape[1], chunk):
        x = dY[:, c0:c0 + chunk]
        f = detrend.fit_rolling(x, W, H, trend)
        phi = f["phi"]
        ok = (phi > 0) & (phi < 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            adm = ok & (-1 / np.log(np.where(ok, phi, 0.5)) < W / 2)
        adf = rolling_adf_p(x) < 0.05
        valid = f["valid"] & elig[:, c0:c0 + chunk]
        gates = {"none": np.ones_like(adm), "admissible": adm, "adf": adf, "both": adm & adf}
        for g, m in gates.items():
            for p_name in ["all"] + [p for p, _ in PERIODS]:
                rows = np.ones(len(per), bool) if p_name == "all" else per == p_name
                v = valid & rows[:, None]
                sel = v & m
                a = acc.setdefault((g, p_name), [0.0, 0.0, 0, 0])
                a[0] += f["err_ou"][sel].sum()
                a[1] += f["err_rw"][sel].sum()
                a[2] += int(sel.sum())
                a[3] += int(v.sum())
    return [{"gate": g, "period": p, "pooled_skill": 1 - a[0] / a[1] if a[1] > 0 else np.nan,
             "pass_rate": a[2] / a[3] if a[3] else np.nan, "forecasts": a[2]} for (g, p), a in acc.items()]


def main():
    from residual_reversion.config import OUT_DIR
    t0 = time.time()
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    dates = p["ret"].index
    cols = np.random.default_rng(1).choice(p["ret"].shape[1], 1600, replace=False)
    elig = p["eligible"].values[:, cols]
    del p
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"].values[:, cols].astype(np.float64)
    rows = []
    for trend in ("none", "local"):
        for kind, b in [("real", 0)] + [("sign_flip", i) for i in (1, 2, 3)]:
            x = dY if b == 0 else dY * np.where(np.random.default_rng(31 + b).random(dY.shape) < 0.5, -1.0, 1.0)
            for r in gated(x, elig, dates, trend):
                rows.append({"fit": "no detrending" if trend == "none" else "detrended (D1 c, D2 a)", "kind": kind, "draw": b, **r})
            print(trend, kind, b, f"{time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(rows)
    s = d.groupby(["fit", "gate", "period", "kind"]).agg(pooled_skill=("pooled_skill", "mean"), pooled_skill_range=("pooled_skill", np.ptp),
                                                         pass_rate=("pass_rate", "mean"), forecasts=("forecasts", "mean")).reset_index()
    s.to_csv(OUT / "q7_gated.csv", index=False)
    print(s[s.period == "all"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
