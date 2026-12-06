"""How far do the states of the CRSP HMM fits differ in variance and in phi? Aggregates over the folds where BIC chose
a regime model (B or C), from the stored per fold fits of hmm_crsp.py. No new fit.

Per fold: the high variance state (largest state variance) against the low variance state, and the main state (largest
share of training days). Written 2 December 2026 for notebooks/03_hmm.ipynb, section 6.
  python narrative/route/hmm_crsp_contrast.py
Reads outputs/narrative/hmm_crsp/*_fits.parquet (private, per stock); writes only aggregates across stocks and folds to
results/narrative/route/hmm_crsp_state_contrast.csv.
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "outputs" / "narrative" / "hmm_crsp"
OUT = ROOT / "results" / "narrative" / "route" / "hmm_crsp_state_contrast.csv"


def _arr(x):
    return np.array(ast.literal_eval(x) if isinstance(x, str) else x, float)


def half_life(phi):
    return np.log(0.5) / np.log(phi) if 0 < phi < 1 else np.inf


def main():
    f = pd.concat([pd.read_parquet(p) for p in sorted(PRIVATE.glob("*_fits.parquet"))])
    rows = []
    for _, r in f.iterrows():
        m = r.chosen
        if m not in ("B", "C"):
            continue
        phi, var, use = _arr(r[f"{m}_phi"]), _arr(r[f"{m}_state_var"]), _arr(r[f"{m}_use"])
        hi, lo, main_ = int(np.argmax(var)), int(np.argmin(var)), int(np.argmax(use))
        rows.append({"model": m, "var_ratio": var[hi] / var[lo], "use_high_var": use[hi], "phi_main": phi[main_],
                     "phi_high_var": phi[hi], "hl_main": half_life(phi[main_]), "hl_high_var": half_life(phi[hi])})
    d = pd.DataFrame(rows)
    out = []
    for name, g in [("B and C", d)] + [(m, g) for m, g in d.groupby("model")]:
        out.append({"chosen": name, "folds": len(g), "stocks": int(f[f.chosen.isin(g.model.unique())].permno.nunique()),
                    "var_ratio_median": g.var_ratio.median(), "var_ratio_above_4": (g.var_ratio > 4).mean(),
                    "use_high_var_median": g.use_high_var.median(), "use_high_var_below_10pct": (g.use_high_var < 0.1).mean(),
                    "phi_main_median": g.phi_main.median(), "hl_main_above_63": (g.hl_main > 63).mean(),
                    "phi_high_var_median": g.phi_high_var.median(), "hl_high_var_median": g.hl_high_var.median()})
    pd.DataFrame(out).to_csv(OUT, index=False)
    print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
