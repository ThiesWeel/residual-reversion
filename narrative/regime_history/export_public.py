"""Small synthetic aggregates for the regime history notebook (notebooks/01b_regime_history.ipynb), so that it runs
from the repository alone. 5 December 2026. Synthetic only.

  python narrative/regime_history/export_public.py

Reads R1's per history files (outputs/narrative/regime_history/h_ou_<seed>_<block>.npz) and writes
results/narrative/regime_history/r1_stock_half_life_seed0.csv (per synthetic stock of seed 0: the oracle half life and
the 5th, 50th and 95th percentile of its fitted half life over the 243 histories) and r1_screen_jaccard.csv (histogram
of the overlap of the screened stocks between pairs of histories, per seed).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report as rep  # noqa: E402
import cnn2lib as c2  # noqa: E402

RES = HERE.parents[1] / "results" / "narrative" / "regime_history"


def main():
    d = rep.load("ou", 0)
    hl, hlo = c2.half_life(d["phi"]), c2.half_life(d["phi_oracle"])
    p5, p50, p95 = np.percentile(hl, [5, 50, 95], axis=0)
    pd.DataFrame({"stock": np.arange(len(hlo)), "oracle_half_life": hlo, "p5": p5, "p50": p50, "p95": p95}).to_csv(
        RES / "r1_stock_half_life_seed0.csv", index=False)
    edges = np.linspace(0.4, 1.0, 61)
    rows = []
    for seed in rep.SEEDS:
        q = rep.load("ou", seed)
        scr = c2.screen(q["phi"], "al").astype(float)
        inter = scr @ scr.T
        size = scr.sum(1)
        iu = np.triu_indices(len(scr), 1)
        jac = (inter / (size[:, None] + size[None, :] - inter))[iu]
        cnt, _ = np.histogram(jac, edges)
        rows += [{"seed": seed, "lo": edges[i], "hi": edges[i + 1], "pairs": int(cnt[i])} for i in range(len(cnt))]
    pd.DataFrame(rows).to_csv(RES / "r1_screen_jaccard.csv", index=False)
    print("wrote r1_stock_half_life_seed0.csv and r1_screen_jaccard.csv")


if __name__ == "__main__":
    main()
