"""Step 8, last part: does a temporal convolutional network beat the ridge baseline at market level?

Input: the last 126 days of daily market-state channels, all known at the close of day t:
  rho (the daily market reversal score of docs/label_definitions.md), market return and its absolute
  value, residual dispersion, top eigenvalue share, eigengap at k, k_rmt, VIX (0 before 2005 with
  a mask channel). Channels are standardized with training statistics.
Target while training: the mean of rho over the next 21 days, on every day (overlapping). Training
targets end by 2014-12-31, early stopping on 2015 to 2018.
Evaluation: the same month-end points and calendar-month labels as run_baselines.py, test 2019
onwards, R^2 against the training mean, 12-month block bootstrap, and the paired difference to ridge.
An ensemble of 5 seeds. Writes outputs/crsp/tcn.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torch import nn

from residual_reversion.config import OUT_DIR
from residual_reversion.data import load_vix
from residual_reversion.decorrelation import chosen_k
from residual_reversion.labels import stock_reversal_terms
from residual_reversion.universe import load_panel

SEQ, AHEAD, SEEDS = 126, 21, 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
panel = load_panel()
K = chosen_k()
res = pd.read_pickle(OUT_DIR / f"residuals_daily_k{K}.pkl")
dY, spec = res["dY"], res["spectrum"]
dates = dY.index
E = panel.eligible.values
terms = stock_reversal_terms(dY.values.astype(float), E, np.zeros(E.shape, dtype=np.int16))
with np.errstate(invalid="ignore"):
    rho = np.nanmean(terms, axis=1)
vix = load_vix(dates).where(lambda s: s.index <= pd.Timestamp("2025-10-09"))
mk = panel.market.values
X = pd.DataFrame({"rho": rho, "mkt": mk, "abs_mkt": np.abs(mk), "disp": dY.std(axis=1).values,
                  "lam1_share": (spec["lam1"] / spec["n_core"]).values,
                  "gap_k": (spec[f"lam{K}"] / spec[f"lam{K + 1}"]).values, "k_rmt": spec["k_rmt"].values,
                  "vix": vix.values}, index=dates)
X["vix_mask"] = X["vix"].notna().astype(float)
first = int(np.argmax(np.isfinite(X["rho"].values) & np.isfinite(X["lam1_share"].values)))
target = pd.Series(rho).rolling(AHEAD).mean().shift(-AHEAD).values   # mean of rho over t+1 .. t+21

train_end = dates.searchsorted(pd.Timestamp("2014-12-31"), side="right") - AHEAD
val_end = dates.searchsorted(pd.Timestamp("2018-12-31"), side="right") - AHEAD
mu, sd = X.iloc[first:train_end].mean(), X.iloc[first:train_end].std()
Z = ((X - mu) / sd).fillna(0.0).values.astype(np.float32)
Z[:, -1] = X["vix_mask"].values


def windows(idx):
    idx = np.asarray([i for i in idx if i - SEQ + 1 >= first])
    return torch.tensor(np.stack([Z[i - SEQ + 1:i + 1].T for i in idx])), idx


class TCN(nn.Module):
    def __init__(self, c_in, width=16, dilations=(1, 2, 4, 8, 16), dropout=0.2):
        super().__init__()
        layers, c = [], c_in
        for d in dilations:
            layers.append(CausalBlock(c, width, d, dropout))
            c = width
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        return self.head(self.net(x)[:, :, -1]).squeeze(-1)


class CausalBlock(nn.Module):
    def __init__(self, c_in, c_out, d, dropout):
        super().__init__()
        self.pad = 2 * d
        self.conv = nn.Conv1d(c_in, c_out, 3, dilation=d)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.conv(nn.functional.pad(x, (self.pad, 0)))
        return torch.relu(self.drop(torch.relu(y)) + self.skip(x))


ok = np.isfinite(target)
tr_idx = [i for i in range(first + SEQ, train_end) if ok[i]]
va_idx = [i for i in range(train_end + AHEAD, val_end) if ok[i]]
Xtr, tr_idx = windows(tr_idx)
Xva, va_idx = windows(va_idx)
ytr = torch.tensor(target[tr_idx], dtype=torch.float32)
yva = torch.tensor(target[va_idx], dtype=torch.float32)
y_mean = float(ytr.mean())

# month-end evaluation points, matching run_baselines.py: label of month m from the last day of m-1
labels = pd.read_parquet(OUT_DIR / "labels_market.parquet").set_index("month")["label"]
last_day = pd.Series(np.arange(len(dates)), dates).groupby(dates.to_period("M")).max()
ev = pd.DataFrame({"t": last_day.values}, index=last_day.index + 1).join(labels, how="inner")
ev = ev[ev.t - SEQ + 1 >= first]
Xev, _ = windows(ev.t.values)

preds = []
for seed in range(SEEDS):
    torch.manual_seed(seed)
    model = TCN(Z.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best, best_state, patience = np.inf, None, 0
    for epoch in range(200):
        model.train()
        perm = torch.randperm(len(Xtr))
        for b in range(0, len(perm), 256):
            j = perm[b:b + 256]
            loss = nn.functional.mse_loss(model(Xtr[j].to(dev)) + y_mean, ytr[j].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(model(Xva.to(dev)) + y_mean, yva.to(dev)).item()
        if v < best - 1e-7:
            best, best_state, patience = v, {k: x.clone() for k, x in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 20:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds.append(model(Xev.to(dev)).cpu().numpy() + y_mean)
    print(f"seed {seed}: stopped at epoch {epoch}, val mse {best:.3e}", flush=True)
ev["pred_tcn"] = np.mean(preds, axis=0)

base = pd.read_parquet(OUT_DIR / "baseline_preds.parquet").query("level == 'market'").set_index("month")
ev = ev.join(base[["pred_mean", "pred_ridge", "split"]], how="inner")
rng = np.random.default_rng(0)
rows = []
for sp in ("val", "test"):
    d = ev[ev.split == sp]
    b = d.pred_mean.iloc[0]
    def r2(x, col):
        return 1 - np.sum((x.label - x[col]) ** 2) / np.sum((x.label - b) ** 2)
    months = np.arange(len(d))
    boots = []
    for _ in range(2000):
        pick = np.concatenate([months[s:s + 12] for s in rng.integers(0, max(1, len(d) - 11), max(1, len(d) // 12))])
        x = d.iloc[pick]
        boots.append((r2(x, "pred_tcn"), r2(x, "pred_tcn") - r2(x, "pred_ridge")))
    boots = np.array(boots)
    rows.append({"split": sp, "n": len(d), "r2_tcn": r2(d, "pred_tcn"), "r2_ridge": r2(d, "pred_ridge"),
                 "r2_tcn_lo": np.percentile(boots[:, 0], 2.5), "r2_tcn_hi": np.percentile(boots[:, 0], 97.5),
                 "gain_over_ridge": r2(d, "pred_tcn") - r2(d, "pred_ridge"),
                 "gain_lo": np.percentile(boots[:, 1], 2.5), "gain_hi": np.percentile(boots[:, 1], 97.5)})
out = pd.DataFrame(rows)
out.to_csv(OUT_DIR / "tcn.csv", index=False)
ev.to_parquet(OUT_DIR / "tcn_preds.parquet")
print(out.round(4).to_string(index=False))
