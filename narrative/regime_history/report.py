"""R1 and R2 measures, reading rules and figure (DESIGN.md). 5 December 2026. Synthetic only.

  python narrative/regime_history/report.py
Reads outputs/narrative/regime_history/h_*.npz; writes results/narrative/regime_history/r1_summary.csv (R1 and R1b),
r1_spells.csv, r2_summary.csv, verdict.csv and results/narrative/evidence/E10_regime_history.png.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT / "narrative"), str(ROOT)]
import cnn2lib as c2  # noqa: E402
from run import HIST, NI, OUT, PLANTS, SEEDS, BLOCK  # noqa: E402

RES = ROOT / "results" / "narrative" / "regime_history"
FIG = ROOT / "results" / "narrative" / "evidence" / "E10_regime_history.png"


def load(plant: str, seed: int, tag: str = ""):
    parts = [OUT / f"h_{plant}_{seed}_{b}{tag}.npz" for b in range(len(HIST) // BLOCK)]
    if not all(p.exists() for p in parts):
        return None
    Z = [np.load(p, allow_pickle=True) for p in parts]
    out = {k: np.concatenate([z[k] for z in Z]) for k in ("phi", "mkt", "stock", "hist") if k in Z[0].files}
    assert list(out["hist"]) == HIST
    out.update({k: Z[0][k] for k in ("phi_oracle", "loadings", "industry")})
    return out


def r1(d) -> tuple:
    phi, orc = d["phi"], d["phi_oracle"]
    hl = c2.half_life(phi)
    scr = c2.screen(phi, "al")
    inter = scr.astype(float) @ scr.T.astype(float)
    size = scr.sum(1).astype(float)
    union = size[:, None] + size[None, :] - inter
    iu = np.triu_indices(len(phi), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = np.where(union[iu] > 0, inter[iu] / union[iu], 1.0)
    mean_phi = phi.mean(1)
    row = {"stock_sd_over_histories": float(phi.std(0, ddof=1).mean()), "fit_sampling_sd": float(orc.std(ddof=1)),
           "oracle_mean_phi": float(orc.mean()), "mean_phi_min": float(mean_phi.min()),
           "mean_phi_max": float(mean_phi.max()), "mean_phi_sd": float(mean_phi.std(ddof=1)),
           "median_half_life_min": float(np.median(hl, 1).min()), "median_half_life_max": float(np.median(hl, 1).max()),
           "oracle_median_half_life": float(np.median(c2.half_life(orc))),
           "screen_share_min": float(scr.mean(1).min()), "screen_share_max": float(scr.mean(1).max()),
           "oracle_screen_share": float(c2.screen(orc, "al").mean()), "screen_jaccard_mean": float(jac.mean()),
           "screen_jaccard_min": float(jac.min())}
    row["ratio"] = row["stock_sd_over_histories"] / row["fit_sampling_sd"]
    lo, hi = np.percentile(hl, [5, 95], axis=0)            # per stock, over the histories
    row["stock_half_life_p5_p95_days_median"] = float(np.median(hi - lo))
    row["stock_half_life_p5_p95_over_oracle_median"] = float(np.median((hi - lo) / c2.half_life(orc)))
    X = np.column_stack([[h[k] == t for h in HIST] for k in range(5) for t in "BC"]).astype(float)
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, mean_phi, rcond=None)
    r2 = 1 - np.sum((mean_phi - A @ coef) ** 2) / np.sum((mean_phi - mean_phi.mean()) ** 2)
    spells = {f"spell{k + 1}_{t}": float(c) for (k, t), c in zip(itertools.product(range(5), "BC"), coef[1:])}
    return row, {**spells, "r2": float(r2)}


def r2(d, seed: int = 0) -> dict:
    """Out of sample R2 of the history part of each stock's phi, folds grouped by history."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    phi = d["phi"]
    H, n = phi.shape
    Y = (phi - phi.mean(0)).ravel()
    st = d["stock"] - np.nanmean(d["stock"], 0)[None]
    sig = np.column_stack([np.repeat(d["mkt"], n, 0), st.reshape(H * n, -1)])
    sig = np.where(np.isfinite(sig), sig, 0.0)
    B0, ind = d["loadings"], d["industry"]
    stock_true = np.column_stack([B0[:, 0], ind, B0[np.arange(n), 1 + ind], B0[:, 1 + NI:]])
    types = np.array([[{"A": 0, "B": 1, "C": 2}[c] for c in h] for h in HIST])
    true = np.column_stack([np.repeat(types, n, 0), np.tile(stock_true, (H, 1))])
    onehot = np.column_stack([np.repeat((types[:, :, None] == np.array([1, 2])).reshape(H, -1), n, 0),
                              np.tile(stock_true, (H, 1))]).astype(float)
    fold_h = np.random.default_rng(seed).permutation(H) % 5
    fold = np.repeat(fold_h, n)
    out = {}
    raw = np.column_stack([np.repeat(d["mkt"], n, 0), d["stock"].reshape(H * n, -1)])     # added after the results
    raw = np.where(np.isfinite(raw), raw, 0.0)
    stock_rows = np.tile(stock_true, (H, 1))
    sig_load = np.column_stack([sig, stock_rows])
    ncat = sig.shape[1] + 1                                # the industry column of stock_true
    for name, Xs, cat in (("signals", sig, None), ("ceiling", true, [0, 1, 2, 3, 4, 6]),
                          ("signals_loadings", sig_load, [ncat]),       # added after the results (DESIGN.md)
                          ("signals_raw", raw, None)):
        for model in ("linear", "boosting"):
            pred = np.zeros_like(Y)
            for k in range(5):
                tr, te = fold != k, fold == k
                if model == "linear":
                    Xl = onehot if name == "ceiling" else Xs
                    pred[te] = LinearRegression().fit(Xl[tr], Y[tr]).predict(Xl[te])
                else:
                    mask = None if cat is None else np.isin(np.arange(Xs.shape[1]), cat)
                    g = HistGradientBoostingRegressor(random_state=0, categorical_features=mask)
                    pred[te] = g.fit(Xs[tr], Y[tr]).predict(Xs[te])
            out[f"{name}_{model}"] = float(1 - np.sum((Y - pred) ** 2) / np.sum((Y - Y.mean()) ** 2))
    out["history_part_sd"] = float(Y.std())
    return out


def figure(R1, R2):
    """(a) each stock's fitted half life over the 243 histories, planted market, seed 0; (b) the overlap of the
    screened stocks between pairs of histories; (c) R2's out of sample R2."""
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), gridspec_kw={"width_ratios": [2.2, 1, 1.1]})
    d = load("ou", 0)
    hl, hlo = c2.half_life(d["phi"]), c2.half_life(d["phi_oracle"])
    order = np.argsort(hlo)
    lo, hi = np.percentile(hl, [5, 95], axis=0)
    xs = np.arange(len(order))
    ax = axes[0]
    ax.vlines(xs, lo[order], hi[order], color=figstyle.TEXT2, lw=0.8, alpha=0.7, label="5th to 95th percentile over the histories")
    ax.plot(xs, hlo[order], "o", color=figstyle.REAL, ms=2.5, label="oracle (true residual)")
    ax.set_yscale("log")
    ax.set_xlabel("the 300 stocks, sorted by the oracle's half life")
    ax.set_ylabel("fitted half life (days)")
    ax.set_title("(a) each stock under 243 histories: its OU fit moves")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax = axes[1]
    jac = []
    for seed in SEEDS:
        q = load("ou", seed)
        scr = c2.screen(q["phi"], "al").astype(float)
        inter = scr @ scr.T
        size = scr.sum(1)
        iu = np.triu_indices(len(scr), 1)
        jac.append((inter / (size[:, None] + size[None, :] - inter))[iu])
    ax.hist(np.concatenate(jac), bins=40, color=figstyle.REAL)
    ax.set_xlabel("overlap of the screened stocks (Jaccard)")
    ax.set_ylabel("pairs of histories")
    ax.set_title("(b) the A&L screen picks other stocks")
    ax = axes[2]
    q = R2[R2.plant == "ou"]
    names = [("signals_boosting", "residualization\nsignals"),
             ("signals_raw_boosting", "signals, stock level raw\n(as the CRSP networks)"),
             ("signals_loadings_boosting", "signals and\nthe stock's loadings"),
             ("ceiling_boosting", "true history and\nthe stock's loadings")]
    for k, (col, lab) in enumerate(names):
        if col in q:
            v = q[col].to_numpy()
            ax.barh(k, v.mean(), color=figstyle.REAL, height=0.55)
            ax.plot([v.min(), v.max()], [k, k], color=figstyle.TEXT2, lw=1.5)
    ax.set_yticks(range(len(names)), [n[1] for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("out of sample R2")
    ax.set_title("(c) what predicts the move")
    fig.suptitle("The same stocks and shocks under 243 regime histories (synthetic, PCA k = 18, planted OU)")
    fig.text(0.01, 0.01, "Synthetic market: 300 stocks, 18 factors, OU share 0.3 with b = 0.9; 5 seeds in (b) and (c), "
             "seed 0 in (a); (c) bars are means over seeds, lines their range (narrative/regime_history/DESIGN.md).",
             color=figstyle.TEXT2, fontsize=8)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG, dpi=150)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    rows1, rows_sp, rows2 = [], [], []
    for plant in PLANTS:
        for seed in SEEDS:
            d = load(plant, seed)
            if d is None:
                continue
            a, b = r1(d)
            rows1.append({"plant": plant, "seed": seed, **a})
            rows_sp.append({"plant": plant, "seed": seed, **b})
            rows2.append({"plant": plant, "seed": seed, **r2(d)})
            print(plant, seed, "done", flush=True)
    for kk in (6, 50):                                    # R1b: other k, planted market, measures 1 to 3
        for seed in SEEDS:
            d = load("ou", seed, f"_k{kk}")
            if d is not None:
                a, _ = r1(d)
                rows1.append({"plant": f"ou_k{kk}", "seed": seed, **a})
    R1, SP, R2 = pd.DataFrame(rows1), pd.DataFrame(rows_sp), pd.DataFrame(rows2)
    R1.to_csv(RES / "r1_summary.csv", index=False)
    SP.to_csv(RES / "r1_spells.csv", index=False)
    R2.to_csv(RES / "r2_summary.csv", index=False)
    print(R1.round(4).to_string(index=False))
    print(SP.groupby("plant").mean().round(5).T.to_string())
    print(R2.round(4).to_string(index=False))
    v = []
    ou1, ou2 = R1[R1.plant == "ou"], R2[R2.plant == "ou"]
    if len(ou1):
        v.append({"reading": "R1: the history moves the OU fit (measure 1 at least a quarter of the sampling error, every seed)",
                  "holds": bool((ou1["ratio"] >= 0.25).all()), "values": ", ".join(f"{x:.3f}" for x in ou1["ratio"])})
    for kk in (6, 50):
        q = R1[R1.plant == f"ou_k{kk}"]
        if len(q):
            v.append({"reading": f"R1b, k = {kk}: the history moves the OU fit (same rule)",
                      "holds": bool((q["ratio"] >= 0.25).all()), "values": ", ".join(f"{x:.3f}" for x in q["ratio"])})
    if len(ou2):
        best_sig = ou2[["signals_linear", "signals_boosting"]].max(axis=1)
        best_ceil = ou2[["ceiling_linear", "ceiling_boosting"]].max(axis=1)
        v.append({"reading": "R2: the signals see the history (best R2 at least half the ceiling's)",
                  "holds": bool(best_sig.mean() >= 0.5 * best_ceil.mean()),
                  "values": f"signals {best_sig.mean():.3f}, ceiling {best_ceil.mean():.3f} (means over seeds)"})
    V = pd.DataFrame(v)
    V.to_csv(RES / "verdict.csv", index=False)
    print(V.to_string(index=False))
    if len(R1):
        figure(R1, R2)


if __name__ == "__main__":
    main()
