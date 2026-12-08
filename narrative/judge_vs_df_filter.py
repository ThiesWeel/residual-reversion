"""The network judge against the Dickey-Fuller test as a window filter (research plan step 9 in docs/discussion.md).

Data: the 2019 to 2025 confirmation set of notebook 2, section 8 (61,440 real and 56,026 null windows). Judge
predictions and OU's error per window come from outputs/narrative/cnn_assess/search/late_preds_cnn_seed{0..4}.npz;
the 116 fit days of each window (field Wf, the spread) from
outputs/narrative/cnn_crsp/v2/explore/late_N126_H10_al_{real,sign_flip}.npz. The script first checks, window by
window, that the two sources align (same count, same stock order, OU's error |y - c_hat| recomputed from the window
file equal to the stored one, the gap equal to the last fit day's distance from the fit mean in units of sigma_pre)
and stops if they do not.

Scores per window, each oriented so that higher means a larger expected error of OU:
  R    the real-trained judge, mean over seeds 0 to 4 of each seed's standardized prediction (as late_inside.py),
  N    the null-trained judge, built the same way,
  DF   the Dickey-Fuller t-statistic (constant, no lags) on the 116 fit days; higher means less evidence of reversion.
On null windows the judges are the same trained models applied to the null's windows.

Measures, on real windows and on null windows: the Spearman correlation of each score with OU's error a; and OU's
closure ranking (the Spearman correlation of its predicted closure with the realised one) on the half of the windows
each score rates best (lowest score) and on all windows.

Decision rule, fixed before the run: the network beats the Dickey-Fuller test if
  DD = [rho(R, a) - rho(DF, a)] on real windows - [rho(R, a) - rho(DF, a)] on null windows
is above 0 with a 90% interval above 0, from 1,000 bootstrap draws of stocks (the same draw for real and null
windows, each window weighted by how often its stock was drawn). The plain real-window comparison
rho(R, a) - rho(DF, a) on real windows is reported with its interval as well, but does not decide. As a check of the
data, the paired test d = rho(R, a) - rho(N, a) on real windows must reproduce the published +0.0045.

  python narrative/judge_vs_df_filter.py
Writes results/narrative/judge_vs_df_filter.csv (aggregates only).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "outputs" / "narrative" / "cnn_assess" / "search"
WIN = ROOT / "outputs" / "narrative" / "cnn_crsp" / "v2" / "explore"
OUT = ROOT / "results" / "narrative" / "judge_vs_df_filter.csv"
SEEDS = range(5)
B = 1000
ARMS = {"real": "real", "null": "sign_flip"}


def z(v):
    v = v.astype(float)
    return (v - v.mean()) / v.std()


def df_tstat(Y: np.ndarray) -> np.ndarray:
    """Dickey-Fuller t-statistic (constant, no lags) of each row's levels, as in ou_gated.rolling_adf_p."""
    y0, y1 = Y[:, :-1], Y[:, 1:]
    n = y0.shape[1]
    d0, d1 = y0 - y0.mean(1, keepdims=True), y1 - y1.mean(1, keepdims=True)
    V00, C01, V11 = (d0 * d0).sum(1), (d0 * d1).sum(1), (d1 * d1).sum(1)
    phi = C01 / V00
    sse = np.maximum(V11 - phi * C01, 1e-300)
    return (phi - 1) / np.sqrt(sse / (n - 2) / V00)


def stop(msg):
    print("ALIGNMENT FAILED:", msg)
    sys.exit(1)


def load():
    P = [dict(np.load(PRED / f"late_preds_cnn_seed{s}.npz")) for s in SEEDS]
    D = {}
    for arm, tag in ARMS.items():
        W = np.load(WIN / f"late_N126_H10_al_{tag}.npz", allow_pickle=True)
        n = len(W["sid"])
        for s, p in zip(SEEDS, P):
            if len(p[f"{tag}_late_a"]) != n:
                stop(f"{arm}: seed {s} has {len(p[f'{tag}_late_a'])} windows, the window file {n}")
            if not np.array_equal(p[f"{tag}_late_sid"], W["sid"]):
                stop(f"{arm}: seed {s} stock order differs from the window file")
            a = np.abs(W["y"] - W["closure"])
            if not np.allclose(a, p[f"{tag}_late_a"], rtol=0, atol=1e-9):
                stop(f"{arm}: seed {s} OU error differs, max {np.max(np.abs(a - p[f'{tag}_late_a'])):.2e}")
        Wf = W["Wf"].astype(np.float64)
        gap = np.abs(Wf[:, -1] - Wf.mean(1)) / W["sig_pre"]
        if not np.allclose(gap, W["gap"], rtol=1e-3, atol=1e-4):
            stop(f"{arm}: the gap from Wf does not match the stored gap (max {np.max(np.abs(gap - W['gap'])):.2e})")
        D[arm] = {"sid": W["sid"], "a": np.abs(W["y"] - W["closure"]), "y": W["y"].astype(float),
                  "closure": W["closure"].astype(float), "DF": df_tstat(Wf),
                  "R": np.mean([z(p[f"real_model_on_{tag}_late"]) for p in P], 0),
                  "N": np.mean([z(p[f"sign_flip_model_on_{tag}_late"]) for p in P], 0)}
        print(f"{arm}: {n} windows, {len(np.unique(W['sid']))} stocks, aligned with all {len(P)} seeds")
    return D


class WSpearman:
    """Spearman correlation with integer window weights, equal to the plain one on the replicated sample (no ties)."""

    def __init__(self, x, y):
        self.ox, self.oy = np.argsort(x, kind="stable"), np.argsort(y, kind="stable")

    def __call__(self, w):
        rx, ry = np.empty(len(w)), np.empty(len(w))
        wx, wy = w[self.ox], w[self.oy]
        rx[self.ox] = np.cumsum(wx) - (wx - 1) / 2
        ry[self.oy] = np.cumsum(wy) - (wy - 1) / 2
        sw = w.sum()
        mx, my = (w * rx).sum() / sw, (w * ry).sum() / sw
        return (w * (rx - mx) * (ry - my)).sum() / np.sqrt((w * (rx - mx) ** 2).sum() * (w * (ry - my) ** 2).sum())


def rho(x, y):
    return spearmanr(x, y)[0]


def main(seed=0):
    D = load()
    point = {arm: {s: rho(D[arm][s], D[arm]["a"]) for s in ("R", "N", "DF")} for arm in ARMS}
    stats = {"DD": lambda r: (r["real"]["R"] - r["real"]["DF"]) - (r["null"]["R"] - r["null"]["DF"]),
             "real: rho(R,a) - rho(DF,a)": lambda r: r["real"]["R"] - r["real"]["DF"],
             "null: rho(R,a) - rho(DF,a)": lambda r: r["null"]["R"] - r["null"]["DF"],
             "real: d = rho(R,a) - rho(N,a)": lambda r: r["real"]["R"] - r["real"]["N"]}
    for k, f in stats.items():
        point.setdefault("diff", {})[k] = f(point)
    if abs(point["diff"]["real: d = rho(R,a) - rho(N,a)"] - 0.0045) > 0.0005:
        stop(f"d on real windows is {point['diff']['real: d = rho(R,a) - rho(N,a)']:+.4f}, not the published +0.0045")

    stocks = np.union1d(D["real"]["sid"], D["null"]["sid"])
    idx = {arm: np.searchsorted(stocks, D[arm]["sid"]) for arm in ARMS}
    ws = {arm: {s: WSpearman(D[arm][s], D[arm]["a"]) for s in ("R", "N", "DF")} for arm in ARMS}
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in stats}
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(stocks), len(stocks)), minlength=len(stocks)).astype(float)
        r = {arm: {s: ws[arm][s](cnt[idx[arm]]) for s in ("R", "N", "DF")} for arm in ARMS}
        for k, f in stats.items():
            boot[k].append(f(r))

    rows = []
    for arm in ARMS:
        for s in ("R", "N", "DF"):
            rows.append({"measure": f"rho(score, a), {arm} windows", "score": s, "value": point[arm][s]})
    for k in stats:
        v = np.array(boot[k])
        rows.append({"measure": k, "score": "", "value": point["diff"][k], "lo90": np.percentile(v, 5),
                     "hi90": np.percentile(v, 95), "draws": B})
    for arm in ARMS:
        c, y = D[arm]["closure"], D[arm]["y"]
        rows.append({"measure": f"closure ranking, all {arm} windows", "score": "", "value": rho(c, y)})
        for s in ("R", "N", "DF"):
            best = D[arm][s] <= np.median(D[arm][s])
            rows.append({"measure": f"closure ranking, best half of {arm} windows", "score": s,
                         "value": rho(c[best], y[best])})
    out = pd.DataFrame(rows)
    dd = out[out.measure == "DD"].iloc[0]
    verdict = "beats" if (dd.value > 0 and dd.lo90 > 0) else "does not beat"
    print(out.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print(f"\nDecision: the network {verdict} the Dickey-Fuller test (DD {dd.value:+.4f}, 90% {dd.lo90:+.4f} to "
          f"{dd.hi90:+.4f}).")
    return out


if __name__ == "__main__":
    main().to_csv(OUT, index=False, float_format="%.5f")
