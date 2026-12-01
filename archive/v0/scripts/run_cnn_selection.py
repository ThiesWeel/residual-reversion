"""Use the PoC CNN as a window selector and check what OU does out of sample on selected windows.

Every (stock, day) gets a CNN score from the 126-day residual window ending that day.
OU (plain AR(1), the v0 tables) is judged on the following h days. Rows are tagged by
how much the CNN could have seen of them:

  cnn_train   ticker in the CNN's train/val tickers and window centred before 2020-01-01
              (the CNN was fit on this ticker's price history over this period)
  unseen_data window starts after the last day of any CNN training window
  other       everything else (unseen tickers before 2020, or windows straddling the cutoff)

Writes outputs/cnn_scores.parquet and outputs/cnn_selection.csv.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ou_judge.cnn import CNN_WINDOW, THRESHOLD, TRAIN_CUTOFF, cnn_split, load_model, score_series
from ou_judge.config import CFG, OUT_DIR
from ou_judge.dataset import build_residuals, load_table

t0 = time.time()
res = build_residuals(CFG)
model, device = load_model()
dates = res.Y.index
scores = pd.DataFrame({tk: score_series(model, device, res.Y[tk].values) for tk in res.Y.columns}, index=dates)
scores.index.name, scores.columns.name = "date", "ticker"
long = scores.stack().rename("cnn").reset_index()
long.to_parquet(OUT_DIR / "cnn_scores.parquet", index=False)
print(f"scored {long['cnn'].notna().sum():,} windows in {time.time() - t0:.0f}s on {device}")

split = cnn_split()
seen_tickers = split["train"] | split["val"]
pos = pd.Series(np.arange(len(dates)), dates)
# last day of data any CNN training window used: mid < cutoff, window extends 63 days past mid
last_seen = dates[min(pos[dates[dates < TRAIN_CUTOFF][-1]] + CNN_WINDOW // 2, len(dates) - 1)]
print(f"CNN training data ends around {last_seen.date()}")


def tag(df):
    p = df["t_pos"].values
    mid = dates[np.maximum(p - CNN_WINDOW // 2, 0)]
    start = dates[np.maximum(p - CNN_WINDOW + 1, 0)]
    out = np.full(len(df), "other", dtype=object)
    out[df["ticker"].isin(seen_tickers).values & (mid < TRAIN_CUTOFF)] = "cnn_train"
    out[start > last_seen] = "unseen_data"
    return out


rows = []
for W in CFG.windows:
    for h in CFG.horizons:
        d = load_table(W, h)
        d = d[d["J_invalid"] == 0][["date", "ticker", "t_pos", "b_hat", "J_per_day", "y_bin"]]
        d = d.merge(long, on=["date", "ticker"], how="inner").dropna(subset=["cnn"])
        d["subset"] = tag(d)
        d["selected"] = d["cnn"] > THRESHOLD
        for sub in ("cnn_train", "other", "unseen_data", "all"):
            s = d if sub == "all" else d[d["subset"] == sub]
            if len(s) == 0:
                continue
            row = {"W": W, "h": h, "subset": sub, "n": len(s), "selected_share": s["selected"].mean(),
                   "auc_cnn_for_J>0": roc_auc_score(s["y_bin"], s["cnn"]),
                   "rank_corr_cnn_J": s["cnn"].rank().corr(s["J_per_day"].rank())}
            for flag, g in s.groupby("selected"):
                k = "sel" if flag else "not"
                row[f"P_win_{k}"] = (g["J_per_day"] > 0).mean()
                row[f"mean_J_{k}"] = g["J_per_day"].mean()
                row[f"median_J_{k}"] = g["J_per_day"].median()
            rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(OUT_DIR / "cnn_selection.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False))
