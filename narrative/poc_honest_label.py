"""4f: an honest label. Does a label scored out of sample inside the window predict the window's future better?

Written by Claude, on your PoC. For each Fama-French portfolio window, the PoC detrend and AR(1)
fit use the first 100 of the 126 days; the one step forecasts on the remaining 26 days are scored
with your label formula (poc_lib.honest_label). This label is out of sample inside the window,
so it cannot be raised by fitting the noise of the days it scores.

Compared with your original label, on how well each ranks OU performance on the 21 days after
the window (rank correlation, per calendar year, mean and standard error), on real windows and on
the sign flip null. Reads the per window table of narrative/poc_beyond_window.py.

  python narrative/poc_honest_label.py
Writes results/narrative/poc_honest_label.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import poc_lib as pl
from poc_beyond_window import deciles, yearly_spearman

OUT = HERE.parent / "results" / "narrative"


def main():
    t = pd.read_parquet(pl.PRIVATE / "poc_windows.parquet")
    t["sample"] = t["sample"].replace("null", "sign_flip")
    rows = []
    for sample in ("real", "sign_flip"):
        s = t[t["sample"] == sample]
        for H in (5, 21):
            for metric in ("label_rel_mae", "d2b_skill"):
                col = f"{metric}_h{H}"
                ok = s[np.isfinite(s[col]) & np.isfinite(s.honest_label)]
                r = {"sample": sample, "H": H, "metric": metric, "n_windows": len(ok),
                     "mean_honest_label": ok.honest_label.mean(), "mean_label": ok.label.mean(),
                     "share_honest_label_positive": (ok.honest_label > 0).mean()}
                for by in ("label", "honest_label"):
                    rho, ym, yse = yearly_spearman(ok, by, col)
                    r[f"spearman_{by}"], r[f"spearman_{by}_yearly_mean"], r[f"spearman_{by}_yearly_se"] = rho, ym, yse
                d = deciles(ok, "honest_label", col)
                r["beyond_top_decile_honest"], r["beyond_bottom_decile_honest"] = d["mean"].iloc[-1], d["mean"].iloc[0]
                d = deciles(ok, "label", col)
                r["beyond_top_decile_label"], r["beyond_bottom_decile_label"] = d["mean"].iloc[-1], d["mean"].iloc[0]
                rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "poc_honest_label.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
