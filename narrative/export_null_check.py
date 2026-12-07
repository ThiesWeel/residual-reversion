"""Small public files for the null check in Methods section 3 (synthetic markets only, no CRSP).

  python narrative/export_null_check.py

1. results/narrative/power_pca_null_z.csv: per synthetic market with no planted reversion (power_pca.py, pi = 0),
   the z of OU's pooled forecast skill against 19 sign flips, on the true residual and on the residual after the PCA.
2. results/narrative/power_pca_example_stock.csv: one stock of the first of those markets (seed 7000, no reversion),
   its true daily residual and the residual after the two stage PCA, on the same days.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
import power_pca as pp  # noqa: E402

OUT = ROOT / "results" / "narrative"


def z_table():
    from residual_reversion.config import OUT_DIR
    s = pd.read_csv(OUT_DIR / "narrative" / "power_pca_sims.csv")
    s = s[(s.pi == 0) & (s.kind == "constant")][["seed", "residual", "pooled_z", "pooled_p"]]
    s.sort_values(["seed", "residual"]).to_csv(OUT / "power_pca_null_z.csv", index=False)


def example_stock(seed=7000, stock=100):
    from residual_reversion import synthetic
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.universe import Panel
    B = synthetic.simulate_market(ou_share=0.0, T=pp.T, N=pp.N, n_industries=pp.N_IND, n_style=pp.N_STYLE, b=0.9, seed=seed)
    panel = Panel(B.panel.ret, B.panel.eligible, B.panel.industry, B.panel.rf, B.panel.market, B.panel.cap)
    est = two_stage_residuals(panel, 1 + pp.N_IND + pp.N_STYLE)[0].values[:, stock]
    true = B.idio.values[:, stock]
    ok = np.isfinite(est)
    pd.DataFrame({"day": np.arange(len(est))[ok], "true": true[ok], "pca": est[ok]}).to_csv(OUT / "power_pca_example_stock.csv", index=False)


if __name__ == "__main__":
    z_table()
    example_stock()
    print("written")
