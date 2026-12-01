"""Does your CNN's score, or the in-window label, say anything about OU performance after the window?

Written by Claude, on your PoC (Desktop/Never give up/never_give_up, May 2026): the Fama-French
portfolio windows are rebuilt with your build_log_index and compute_window_diagnostics (via
narrative/poc_lib.py, checked to reproduce your ff_portfolio_windows.parquet exactly) and scored with
your best_model_phase3_C.pt. Only the public Fama-French portfolio data is used.

For every window (126 days, every 5 days, 381 portfolios, 1990 to 2026):
  * in window: your label (relative MAE gain of the one step AR(1) forecast over the random walk on
    the detrended window), and the CNN score;
  * beyond the window: the window's own fit (line, phi) frozen, one step forecasts over the next
    H = 5 and H = 21 days (poc_lib.beyond): the same label formula after the window ("label", the
    line carried forward), and in levels against the plain random walk with the line frozen ("d2a")
    or carried forward ("d2b");
  * your split: train, val, test (unseen portfolios after 2020) or unused.
The same is done on the sign flip null: the daily increments of each portfolio's log index get a
random sign (same sizes and timing, no reversion, no drift), then the same windows, CNN and metrics.

4e: windows sorted into deciles by CNN score and by in-window label, mean beyond-window gain per
decile with 90% intervals from a bootstrap over calendar months (windows overlap and portfolios move
together, so months are resampled, not windows), real and null in one figure.

  python narrative/poc_beyond_window.py
Writes outputs/narrative/poc_windows.parquet (per window, local only), and the aggregates
results/narrative/poc_beyond_window.csv, poc_beyond_deciles.csv and poc_beyond_deciles.png.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import poc_lib as pl

OUT = HERE.parent / "results" / "narrative"
HS = (5, 21)
MAIN = ("label_rel_mae", 21)          # the beyond-window metric of the figure


def window_table(ticker: str, X: pd.Series, split_sets, sample: str) -> pd.DataFrame:
    vals = X.values.astype(float)
    starts, Wm = pl.windows_of(vals, pl.N_WIN, pl.STEP)
    d = pl.diagnostics(Wm)
    end = X.index[starts + pl.N_WIN - 1]
    mid = X.index[np.minimum((2 * starts + pl.N_WIN) // 2, len(X) - 1)]
    t = pd.DataFrame({"ticker": ticker, "sample": sample, "window_end": end, "window_mid": mid,
                      "label": d["label"], "label_mse": d["label_mse"], "phi": d["phi"],
                      "trend_tstat": d["trend_tstat"], "cnn": pl.cnn_scores(Wm),
                      "honest_label": pl.honest_label(Wm)})
    t["split"] = pl.split_of(ticker, t.window_mid, split_sets)
    for H in HS:
        ok = starts + pl.N_WIN + H <= len(vals)
        F = vals[(starts[ok] + pl.N_WIN - 1)[:, None] + np.arange(H + 1)[None, :]]
        sub = {k: v[ok] for k, v in d.items()}
        for k, v in pl.beyond(F, sub, pl.N_WIN).items():
            col = np.full(len(starts), np.nan)
            col[ok] = v
            t[f"{k}_h{H}"] = col
    return t[d["ok"]]


def flipped(X: pd.Series, seed: int) -> pd.Series:
    inc = np.diff(X.values, prepend=0.0)
    sign = np.where(np.random.default_rng(seed).random(len(inc)) < 0.5, -1.0, 1.0)
    sign[0] = 1.0
    return pd.Series(np.cumsum(inc * sign), X.index)


def build(cache: Path) -> pd.DataFrame:
    sets = pl.poc_split_sets()
    parts = []
    for i, (ticker, X) in enumerate(pl.ff_portfolio_series()):
        parts.append(window_table(ticker, X, sets, "real"))
        parts.append(window_table(ticker, flipped(X, 20261129 + i), sets, "null"))
    t = pd.concat(parts, ignore_index=True)
    for c in t.columns:
        if t[c].dtype == np.float64:
            t[c] = t[c].astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(cache)
    return t


def deciles(t: pd.DataFrame, by: str, metric: str, n_boot: int = 300, seed: int = 0) -> pd.DataFrame:
    """Mean of metric per decile of `by`, with a bootstrap over calendar months of the window end."""
    t = t[np.isfinite(t[metric]) & np.isfinite(t[by])]
    dec = pd.qcut(t[by].rank(method="first"), 10, labels=False).values
    month = t.window_end.dt.to_period("M").astype(str).values
    g = pd.DataFrame({"m": month, "d": dec, "y": t[metric].values}).groupby(["m", "d"]).y.agg(["sum", "size"])
    S = g["sum"].unstack(fill_value=0.0)
    C = g["size"].unstack(fill_value=0)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(S), len(S)), minlength=len(S))
        boot.append((S.values * w[:, None]).sum(0) / (C.values * w[:, None]).sum(0))
    boot = np.array(boot)
    mean = S.values.sum(0) / C.values.sum(0)
    xmid = t.groupby(dec)[by].median().values
    return pd.DataFrame({"decile": np.arange(1, 11), "by_median": xmid, "mean": mean,
                         "lo": np.percentile(boot, 5, 0), "hi": np.percentile(boot, 95, 0),
                         "n": C.values.sum(0)})


def yearly_spearman(t: pd.DataFrame, a: str, b: str):
    """Rank correlation per calendar year (windows overlap within a year), then mean and its se."""
    r = []
    for _, g in t.groupby(t.window_end.dt.year):
        g = g[np.isfinite(g[a]) & np.isfinite(g[b])]
        if len(g) > 50:
            r.append(spearmanr(g[a], g[b])[0])
    r = np.array(r)
    return spearmanr(t[a], t[b], nan_policy="omit")[0], r.mean(), r.std(ddof=1) / np.sqrt(len(r))


def summary(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample in ("real", "sign_flip"):
        for split in ("all", "test"):
            s = t[t["sample"] == sample]
            s = s if split == "all" else s[s.split == "test"]
            for H in HS:
                for metric in ("label_rel_mae", "label_skill", "d2a_rel_mae", "d2a_skill", "d2b_rel_mae", "d2b_skill"):
                    col = f"{metric}_h{H}"
                    ok = s[np.isfinite(s[col])]
                    r = {"sample": sample, "split": split, "H": H, "metric": metric, "n_windows": len(ok),
                         "mean_beyond": ok[col].mean(), "share_ou_better": (ok[col] > 0).mean(),
                         "mean_beyond_cnn_admissible": ok[ok.cnn > pl.THRESHOLD][col].mean(),
                         "mean_beyond_cnn_not": ok[ok.cnn <= pl.THRESHOLD][col].mean(),
                         "mean_in_window_label": ok.label.mean(), "share_label_admissible": (ok.label > pl.THRESHOLD).mean()}
                    for by in ("cnn", "label", "honest_label"):
                        rho, ym, yse = yearly_spearman(ok, by, col)
                        r[f"spearman_{by}"], r[f"spearman_{by}_yearly_mean"], r[f"spearman_{by}_yearly_se"] = rho, ym, yse
                    r["spearman_cnn_label"] = spearmanr(ok.cnn, ok.label)[0]
                    rows.append(r)
    return pd.DataFrame(rows)


def figure(dec: pd.DataFrame, path: Path):
    import figstyle
    import matplotlib.pyplot as plt
    figstyle.style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, by, title in zip(axes, ("cnn", "label"), ("Sorted by CNN score", "Sorted by in-window label")):
        for sample, color, name in (("real", figstyle.REAL, "Fama-French portfolios"),
                                    ("sign_flip", figstyle.NULL, "sign flip null")):
            d = dec[(dec.by == by) & (dec["sample"] == sample)]
            ax.fill_between(d.decile, d.lo, d.hi, color=color, alpha=0.18, linewidth=0)
            ax.plot(d.decile, d["mean"], "-o", color=color, label=name)
        ax.axhline(0, color=figstyle.TEXT2, linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("decile (1 = lowest, 10 = highest)")
        ax.set_xticks(range(1, 11))
    axes[0].set_ylabel("OU gain over random walk after the window\n(relative MAE, next 21 days)")
    axes[1].legend(loc="best")
    fig.suptitle("Your CNN on the Fama-French portfolio windows: score inside the window against OU after it",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = pl.PRIVATE / "poc_windows.parquet"
    t = pd.read_parquet(cache) if cache.exists() and "--rebuild" not in sys.argv else build(cache)
    t["sample"] = t["sample"].replace("null", "sign_flip")      # "null" would be read back as missing
    print(f"{len(t):,} windows ({time.time() - t0:.0f}s)", flush=True)
    s = summary(t)
    s.to_csv(OUT / "poc_beyond_window.csv", index=False)
    metric, H = MAIN
    decs = []
    for sample in ("real", "sign_flip"):
        for by in ("cnn", "label"):
            d = deciles(t[t["sample"] == sample], by, f"{metric}_h{H}")
            decs.append(d.assign(sample=sample, by=by, metric=metric, H=H))
    dec = pd.concat(decs, ignore_index=True)
    dec.to_csv(OUT / "poc_beyond_deciles.csv", index=False)
    figure(dec, OUT / "poc_beyond_deciles.png")
    show = s[(s.metric == metric) & (s.H == H)]
    print(show[["sample", "split", "n_windows", "mean_in_window_label", "mean_beyond", "share_ou_better",
                "mean_beyond_cnn_admissible", "mean_beyond_cnn_not", "spearman_cnn", "spearman_label",
                "spearman_honest_label"]].round(4).to_string(index=False))
    print(dec.round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
