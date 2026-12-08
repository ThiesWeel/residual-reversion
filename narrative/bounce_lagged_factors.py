"""Is the one-day bounce a delayed reaction to factor moves? (audit item I10; CRSP, aggregates only)

If a stock reacts to a factor move partly a day late (nonsynchronous trading, partial adjustment), its residual is
pushed one way on the day of the move and back the next, which shows as negative lag one autocorrelation without any
reversion of the stock's own moves. This script removes the part of each residual that lagged factor moves explain and
asks whether the lag one autocorrelation (-0.020 on e8's 1,600-stock subsample, results/narrative/q6_autocorrelation.csv)
survives.

Factors. The PCA re-estimates the factors every day, so factor j has no stable identity from one day to the next.
We use what the pipeline subtracted from each stock instead: its fitted factor return c_t (loadings times factor
returns plus the trailing intercept), recovered from the stored residual by
  log(1 + rf_t + c_t) = log(1 + r_t) - dY_t,
and the market return m_t. For each stock, OLS over its eligible days of
  dY_t = a + b1 c_{t-1} + b2 c_{t-2} + g1 m_{t-1} + g2 m_{t-2} + e_t,
and the adjusted residual is dY_t - (b1 c_{t-1} + b2 c_{t-2} + g1 m_{t-1} + g2 m_{t-2}). The regression is in sample
over all years, which can only overstate what the lagged factors explain. Autocorrelations use the same pooled
estimator and month bootstrap as q6 (ou_null_diagnosis.autocorr), on the stock days where all regressors exist, for
the residual before and after the adjustment.

Decision rule, fixed before the run: the bounce survives the lagged factors if the adjusted lag one autocorrelation
(all periods) is negative with a 90% interval entirely below 0. We also report the share of the lag one
autocorrelation the adjustment removes, 1 - rho_after / rho_before; above one half would mean most of the bounce is
delayed reaction to factors.

  python narrative/bounce_lagged_factors.py
Writes results/narrative/bounce_lagged_factors.csv (aggregates only).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from ou_null_diagnosis import autocorr  # noqa: E402

OUT = ROOT / "results" / "narrative" / "bounce_lagged_factors.csv"
MIN_DAYS = 100


def lag(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def main():
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    dates = p["ret"].index
    cols = np.random.default_rng(1).choice(p["ret"].shape[1], 1600, replace=False)   # e8's subsample, as q6
    r = p["ret"].values[:, cols].astype(np.float64)
    elig = p["eligible"].values[:, cols]
    rf = p["rf"].values.astype(np.float64)
    mkt = p["market"].values.astype(np.float64)
    del p
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"].values[:, cols].astype(np.float64)

    c = np.expm1(np.log1p(np.maximum(r, -0.99)) - dY) - rf[:, None]       # fitted factor return, NaN where dY is
    c1, c2 = lag(c, 1), lag(c, 2)
    m1, m2 = lag(mkt, 1), lag(mkt, 2)
    ok_m = np.isfinite(m1) & np.isfinite(m2)
    sample = np.isfinite(dY) & elig & np.isfinite(c1) & np.isfinite(c2) & ok_m[:, None]
    adj = np.full_like(dY, np.nan)
    coefs, r2 = [], []
    for j in range(dY.shape[1]):
        m = sample[:, j]
        if m.sum() < MIN_DAYS:
            sample[:, j] = False
            continue
        X = np.column_stack([np.ones(m.sum()), c1[m, j], c2[m, j], m1[m], m2[m]])
        y = dY[m, j]
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        part = X[:, 1:] @ beta[1:]
        adj[m, j] = y - part
        coefs.append(beta[1:])
        r2.append(1 - np.var(y - X @ beta) / np.var(y))
    before = np.where(sample, dY, np.nan)
    rows = []
    for name, x in (("published sample", dY), ("regression sample, before", before), ("regression sample, after", adj)):
        e = elig if name == "published sample" else sample
        a = autocorr(x, e, dates, lags=(1, 2, 3))
        a.insert(0, "residual", name)
        rows.append(a)
    out = pd.concat(rows, ignore_index=True)
    C = np.array(coefs)
    summ = pd.DataFrame([{"residual": "coefficients", "lag": np.nan, "period": "median over stocks",
                          "autocorr": np.nan, "b1_c_lag1": np.median(C[:, 0]), "b2_c_lag2": np.median(C[:, 1]),
                          "g1_mkt_lag1": np.median(C[:, 2]), "g2_mkt_lag2": np.median(C[:, 3]),
                          "r2_median": np.median(r2), "stocks": len(C)}])
    out = pd.concat([out, summ], ignore_index=True)
    out.to_csv(OUT, index=False, float_format="%.5f")

    get = lambda n, k=1, per="all": out[(out.residual == n) & (out.lag == k) & (out.period == per)].iloc[0]
    b, af = get("regression sample, before"), get("regression sample, after")
    print(out[out.lag == 1].round(4).to_string(index=False))
    print(summ.round(4).to_string(index=False))
    share = 1 - af["autocorr"] / b["autocorr"]
    verdict = "survives" if (af["autocorr"] < 0 and af["hi90"] < 0) else "does not survive"
    print(f"\nDecision: the bounce {verdict} the lagged factors: lag one {b["autocorr"]:+.4f} before, {af["autocorr"]:+.4f} "
          f"after (90% {af.lo90:+.4f} to {af.hi90:+.4f}); share removed {share:.0%}.")


if __name__ == "__main__":
    main()
