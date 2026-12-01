"""E0's synthetic checks: does the pipeline recover a known residual and a planted reversion? (Claude)

A small synthetic market (residual_reversion.synthetic.simulate_market, 14 true factors: market,
10 industries, 3 styles; 600 days, 120 stocks) run through the pipeline's own residualization,
residual_reversion.factor_residuals.two_stage_residuals. Synthetic data only.

  (b) recovery   per stock, the correlation between estimated and true residual returns, for a grid
                 of k, with fixed loadings and with loadings that drift at the rate calibrated on CRSP
                 (trend_t6d_calibration.csv)
  (c) VR         the pooled variance ratio VR(q) for several OU shares: the theory of synthetic.py's
                 docstring, the true residuals, and the pipeline's residuals (k = 14)

  python narrative/e0_synthetic.py [--workers 3]
Writes results/narrative/e0_recovery.csv and e0_vr.csv (aggregates of synthetic data). About 5 minutes;
--only vr reruns the VR part (1,500 days).
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT)]
OUT = ROOT / "results" / "narrative"

T, N, N_IND, N_STYLE = 600, 120, 10, 3
T_VR = 1500                      # VR(q) at q up to 60 needs a longer sample: its small sample bias is about -q/n
K_TRUE = 1 + N_IND + N_STYLE
KS = (1, 4, 8, 11, 14, 17, 25, 40)
SHARES = (0.0, 0.2, 0.4)
B = 0.9
QS = (1, 2, 3, 5, 10, 15, 20, 30, 40, 60)
SEED = 11


def calibrated_drift() -> float:
    c = pd.read_csv(OUT / "trend_t6d_calibration.csv")
    return float(c.calibrated_loading_drift.dropna().iloc[0])


def market(ou_share, drift, T=T):
    from residual_reversion.synthetic import simulate_market
    return simulate_market(T=T, N=N, n_industries=N_IND, n_style=N_STYLE, ou_share=ou_share, b=B,
                           loading_drift=drift, seed=SEED)


def recovery_task(args):
    k, drift_name, drift = args
    from residual_reversion.factor_residuals import two_stage_residuals
    m = market(0.3, drift)
    e = two_stage_residuals(m.panel, k)[0].values
    u = np.log1p(m.idio.values)
    ok = np.isfinite(e)
    c = np.array([np.corrcoef(e[ok[:, j], j], u[ok[:, j], j])[0, 1] for j in range(N)])
    return {"k": k, "loadings": drift_name, "loading_drift": drift, "corr_median": np.median(c),
            "corr_q10": np.quantile(c, 0.1), "corr_q90": np.quantile(c, 0.9), "stocks": N, "days": int(ok.any(1).sum())}


def vr_task(share):
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.reversion import variance_ratios
    m = market(share, 0.0, T=T_VR)
    e = two_stage_residuals(m.panel, K_TRUE)[0].values
    first = np.isfinite(e).any(1).argmax()
    rows = []
    theory = [(1 - share) + share * (1 - B ** q) / (q * (1 - B)) for q in QS]
    true = variance_ratios(m.idio.values[first:], QS)
    est = variance_ratios(e[first:], QS)
    for q, th, tr, es in zip(QS, theory, true, est):
        rows.append({"ou_share": share, "b": B, "q": q, "vr_theory": th, "vr_true": tr, "vr_pipeline": es})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", choices=("all", "vr"), default="all")
    a = ap.parse_args()
    drift = calibrated_drift()
    rec_jobs = [(k, name, d) for name, d in (("fixed", 0.0), ("drifting", drift)) for k in KS]
    with ProcessPoolExecutor(a.workers) as ex:
        if a.only == "all":
            rec = list(ex.map(recovery_task, rec_jobs))
            pd.DataFrame(rec).assign(k_true=K_TRUE, T=T, N=N).to_csv(OUT / "e0_recovery.csv", index=False)
            print(pd.DataFrame(rec).round(3).to_string())
        vr = [r for rows in ex.map(vr_task, SHARES) for r in rows]
    pd.DataFrame(vr).assign(k=K_TRUE, T=T_VR, N=N).to_csv(OUT / "e0_vr.csv", index=False)
    print(pd.DataFrame(vr).round(3).to_string())


if __name__ == "__main__":
    main()
