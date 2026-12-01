"""4d: positive control for the beyond-window check. Can it see reversion where there is some?

Written by Claude, on your PoC. Windows are simulated from an AR(1) level with known phi (0.80,
0.90, 0.95, 0.98, and 1.0, the random walk), 126 days plus H = 21 days after, with the daily noise
scale and the drift of your Fama-French portfolio log indices (medians over the portfolios). Each
goes through exactly the measurement of narrative/poc_beyond_window.py: your detrend and AR(1) fit
and label (poc_lib.diagnostics, which reproduces compute_window_diagnostics), your CNN's score,
and OU against the random walk on the 21 days after the window (poc_lib.beyond).

Reported per phi: how often OU beats the random walk after the window, the mean gain, and the
in-window label and CNN score. Over all phi together: whether the label and the CNN score rank the
windows by their true reversion (rank correlation with -phi, AUC for phi <= 0.95 against phi = 1)
and by their gain after the window.

  python narrative/poc_positive_control.py
Writes results/narrative/poc_positive_control.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import poc_lib as pl

OUT = HERE.parent / "results" / "narrative"
PHIS = (0.80, 0.90, 0.95, 0.98, 1.0)
H = 21


def noise_scale():
    """Median daily sd and mean of the increments of your FF portfolio log indices."""
    sd, mu = [], []
    for _, X in pl.ff_portfolio_series():
        inc = np.diff(X.values)
        sd.append(inc.std())
        mu.append(inc.mean())
    return float(np.median(sd)), float(np.median(mu))


def simulate(phi: float, windows: int, sd: float, drift: float, seed: int, n: int = pl.N_WIN) -> np.ndarray:
    """Levels drift * t + x_t, x an AR(1) with coefficient phi and innovation sd, started stationary."""
    rng = np.random.default_rng(seed)
    T = n + H
    e = rng.standard_normal((windows, T)) * sd
    x = np.zeros((windows, T))
    x[:, 0] = e[:, 0] / np.sqrt(1 - phi ** 2) if phi < 1 else 0.0
    for t in range(1, T):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x + drift * np.arange(T)[None, :] + rng.normal(0, 1, (windows, 1))   # plus a random level


def measure(paths: np.ndarray, n: int = pl.N_WIN) -> pd.DataFrame:
    Wm = paths[:, :n]
    d = pl.diagnostics(Wm)
    b = pl.beyond(paths[:, n - 1:], d, n)
    return pd.DataFrame({"label": d["label"], "cnn": pl.cnn_scores(Wm), "honest_label": pl.honest_label(Wm),
                         **{f"{k}_h{H}": v for k, v in b.items()}})


def main(windows: int = 10000):
    OUT.mkdir(parents=True, exist_ok=True)
    sd, drift = noise_scale()
    parts = []
    for i, phi in enumerate(PHIS):
        m = measure(simulate(phi, windows, sd, drift, seed=500 + i))
        parts.append(m.assign(phi=phi))
    t = pd.concat(parts, ignore_index=True)
    rows = []
    for phi, g in t.groupby("phi"):
        r = {"phi": phi, "n_windows": len(g), "noise_sd": sd, "drift": drift,
             "mean_label": g.label.mean(), "share_label_admissible": (g.label > pl.THRESHOLD).mean(),
             "mean_cnn": g.cnn.mean(), "share_cnn_admissible": (g.cnn > pl.THRESHOLD).mean()}
        for k in ("label_rel_mae", "label_skill", "d2a_rel_mae", "d2a_skill", "d2b_rel_mae", "d2b_skill"):
            c = f"{k}_h{H}"
            r[f"mean_{k}"] = g[c].mean()
            r[f"share_ou_better_{k}"] = (g[c] > 0).mean()
        r["spearman_cnn_beyond_within_phi"] = spearmanr(g.cnn, g[f"label_rel_mae_h{H}"])[0]
        rows.append(r)
    res = pd.DataFrame(rows)
    target = f"label_rel_mae_h{H}"
    mr = t.phi < 1
    pooled = {"phi": "all", "n_windows": len(t)}
    for by in ("label", "cnn", "honest_label"):
        pooled[f"spearman_{by}_vs_minus_phi"] = spearmanr(t[by], -t.phi)[0]
        pooled[f"auc_{by}_phi_le_095_vs_rw"] = roc_auc_score((t.phi <= 0.95)[(t.phi <= 0.95) | (t.phi == 1)],
                                                             t[by][(t.phi <= 0.95) | (t.phi == 1)])
        pooled[f"spearman_{by}_vs_beyond"] = spearmanr(t[by], t[target])[0]
    pooled["share_ou_better_label_rel_mae_reverting"] = (t[mr][target] > 0).mean()
    res = pd.concat([res, pd.DataFrame([pooled])], ignore_index=True)
    res.to_csv(OUT / "poc_positive_control.csv", index=False)
    print(res.round(4).T.to_string())


if __name__ == "__main__":
    main()
