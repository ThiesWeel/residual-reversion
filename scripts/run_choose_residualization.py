"""Step 3: score residualization candidates out of sample and choose k without looking at reversion.

The planned rule was one standard error from the best k on blocks ending by 2014-12-31. It found no
turning point: decorrelation keeps improving up to k = 200. The decision therefore fell back on the
spectrum (the Marchenko-Pastur count, median 18, stable over time) and is recorded with all the
candidate rules in outputs/crsp/k_choice.csv, written by hand on 2026-11-03.
Writes outputs/crsp/residualization_scores.csv and outputs/crsp/decorrelation_choice.csv.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from residual_reversion.config import CFG, OUT_DIR
from residual_reversion.decorrelation import one_se_choice, score_residualizations
from residual_reversion.universe import load_panel

KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200]
t0 = time.time()
panel = load_panel()
scores = score_residualizations(panel, KS)
scores.to_csv(OUT_DIR / "residualization_scores.csv", index=False)
print(f"scored {scores.date.nunique()} blocks in {time.time() - t0:.0f}s", flush=True)

train = scores[(scores.date <= CFG.train_end)]
rows = []
for horizon in ("daily", "5-day"):
    for metric in ("excess_corr2", "resid_share"):
        sel = one_se_choice(train[train.horizon == horizon], KS, metric)
        rows.append({"horizon": horizon, "metric": metric, "best": sel["best"], "one_se_choice": sel["choice"]})
        print(horizon, metric, "best", sel["best"], "one-SE choice", sel["choice"])
pd.DataFrame(rows).to_csv(OUT_DIR / "decorrelation_choice.csv", index=False)
pd.set_option("display.width", 200)
print(scores.groupby(["horizon", "method"])[["excess_corr2", "resid_share"]].mean().round(5).to_string())
