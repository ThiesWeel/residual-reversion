"""How much of the CNN's predictability, and of the null's advantage, is trend strength? (Claude)

From the stored predictions and windows of a run only (no training, except a linear regression for Baseline 2
without its trend feature). Per test window, trend strength on days 1 to 106: the absolute t-statistic of the
in-window slope (|t|, your trend_tstat) and the drift over the input days in daily sd units, |b| * 106 / sigma
(sigma the sd of the daily changes on days 1 to 106). Then, for V1 and V3, real and null:
  * per decile of |t|: the mean target, the CNN's mean prediction, the CNN's rank correlation with the target
    within the decile, and the share of windows where OU wins (target > 0);
  * the partial rank correlation of the CNN (and of Baseline 2 refitted without its trend feature) with the
    target, controlling for both trend measures, with the month bootstrap; real minus null;
  * the CNN's rank correlation by series kind (portfolios, stocks) and by test year, real and null.

  python narrative/cnn_oos/analysis.py [--config FILE]
Writes results/narrative/cnn_oos/trend_deciles.csv, trend_partial.csv, trend_breakdown.csv and
results/narrative/evidence/E1_oos_trend.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import cnn_cfg  # noqa: E402
import train as tr  # noqa: E402

VARIANTS = ("v1", "v3")


def _rank(x):
    return rankdata(x) / len(x)


def spearman(a, b):
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1]) if len(a) > 2 else np.nan


def partial_spearman(a, b, Z):
    """Rank correlation of a and b after removing a linear fit on the ranks of the columns of Z."""
    ra, rb = _rank(a), _rank(b)
    Zr = np.column_stack([np.ones(len(a))] + [_rank(z) for z in Z.T])
    res = lambda v: v - Zr @ np.linalg.lstsq(Zr, v, rcond=None)[0]
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def test_windows(sample, variant, private, windows_dir, cfg):
    """The stored test predictions of a variant and sample, joined with their windows' trend measures."""
    p = pd.read_parquet(private / f"pred_{variant}_{sample}.parquet")
    z = np.load(windows_dir / f"windows_{sample}.npz", allow_pickle=True)
    key = pd.DataFrame({"ticker": z["ticker"], "d107": pd.to_datetime(z["d107"]), "row": np.arange(len(z["ticker"]))})
    p["d107"] = pd.to_datetime(p["d107"])
    m = p.merge(key, on=["ticker", "d107"], how="left")
    rows = m.row.values
    X = z["X"][rows].astype(float)
    t = np.arange(X.shape[1], dtype=float)
    t -= t.mean()
    slope = X @ t / np.sum(t ** 2)
    sig = np.diff(X, axis=1).std(1)
    m["abs_tstat"] = z["trend_tstat_abs"][rows]
    m["drift_sd_units"] = np.abs(slope) * X.shape[1] / np.where(sig > 0, sig, np.nan)
    m["month"] = m.d107.dt.to_period("M").astype(str)
    m["year"] = m.d107.dt.year
    return m


def baseline2_without_trend(sample, variant, windows_dir, cfg):
    """Baseline 2 refitted on the training windows without its trend feature; predictions on the test windows."""
    from sklearn.linear_model import LinearRegression
    feats = [f for f in cfg["baseline2_features"] if f != "trend_tstat_abs"]
    tr.WINDOWS = windows_dir
    D = tr.load(sample)
    ok, y, _, _ = tr.variant_rows(D, variant)
    sp = tr.split(D)
    F = np.nan_to_num(np.column_stack([D[f] for f in feats]).astype(float))
    i_tr, i_te = np.flatnonzero(ok & (sp == "train")), np.flatnonzero(ok & (sp == "test"))
    lin = LinearRegression().fit(F[i_tr], y[i_tr])
    return pd.DataFrame({"ticker": D["ticker"][i_te], "d107": pd.to_datetime(D["d107"][i_te]),
                         "baseline2_no_trend": lin.predict(F[i_te])})


def boot_months(dfs: dict, stat, B, seed, level):
    """Point value and interval per sample of stat(df), and of real minus sign_flip, months drawn jointly."""
    months = sorted(set().union(*[set(d.month) for d in dfs.values()]))
    groups = {s: dict(tuple(d.groupby("month"))) for s, d in dfs.items()}
    rng = np.random.default_rng(seed)
    vals = {s: [] for s in dfs}
    for _ in range(B):
        draw = rng.choice(months, len(months))
        for s in dfs:
            vals[s].append(stat(pd.concat([groups[s][m] for m in draw if m in groups[s]], ignore_index=True)))
    a = 100 * (1 - level) / 2
    out = {}
    for s in dfs:
        out[s] = (stat(dfs[s]), *np.percentile(vals[s], [a, 100 - a]))
    d = np.array(vals["real"]) - np.array(vals["sign_flip"])
    out["real_minus_null"] = (out["real"][0] - out["sign_flip"][0], *np.percentile(d, [a, 100 - a]))
    return out


def main(cfg_path=cnn_cfg.BASE, B=None):
    cfg, _ = cnn_cfg.load(cfg_path)
    tr.apply_config(cfg)
    name, private, res = cnn_cfg.paths(cfg_path)
    B = B or cfg["bootstrap_draws"]
    dec_rows, part_rows, brk_rows = [], [], []
    data = {}
    for v in VARIANTS:
        dfs = {}
        for s, label in (("real", "real"), ("null", "sign_flip")):
            m = test_windows(s, v, private, private, cfg)
            b2 = baseline2_without_trend(s, v, private, cfg)
            m = m.merge(b2, on=["ticker", "d107"], how="left")
            m["decile"] = pd.qcut(m.abs_tstat.rank(method="first"), 10, labels=False) + 1
            dfs[label] = m
            for d, g in m.groupby("decile"):
                dec_rows.append({"variant": v, "sample": label, "decile": d, "windows": len(g),
                                 "abs_tstat_median": g.abs_tstat.median(), "drift_sd_units_median": g.drift_sd_units.median(),
                                 "mean_target": g.target.mean(), "mean_cnn": g.cnn.mean(), "share_ou_wins": (g.target > 0).mean(),
                                 "cnn_spearman_within": spearman(g.cnn.values, g.target.values)})
            for kind, g in m.groupby("kind"):
                brk_rows.append({"variant": v, "sample": label, "by": "kind", "group": kind, "windows": len(g),
                                 "cnn_spearman": spearman(g.cnn.values, g.target.values)})
            for yr, g in m.groupby("year"):
                brk_rows.append({"variant": v, "sample": label, "by": "year", "group": yr, "windows": len(g),
                                 "cnn_spearman": spearman(g.cnn.values, g.target.values)})
        data[v] = dfs
        Z = lambda d: d[["abs_tstat", "drift_sd_units"]].fillna(0).values
        stats = {"cnn_spearman": lambda d: spearman(d.cnn.values, d.target.values),
                 "cnn_partial_given_trend": lambda d: partial_spearman(d.cnn.values, d.target.values, Z(d)),
                 "trend_spearman": lambda d: spearman(-d.abs_tstat.values, d.target.values),
                 "baseline2_spearman": lambda d: spearman(d.baseline2_linear.values, d.target.values),
                 "baseline2_no_trend_partial_given_trend": lambda d: partial_spearman(d.baseline2_no_trend.values,
                                                                                     d.target.values, Z(d))}
        for k, f in stats.items():
            r = boot_months(dfs, f, B, cfg["bootstrap_seed"], cfg["interval_level"])
            for s, (val, lo, hi) in r.items():
                part_rows.append({"variant": v, "statistic": k, "sample": s, "value": val, "lo90": lo, "hi90": hi})
    res.mkdir(parents=True, exist_ok=True)
    dec, part, brk = pd.DataFrame(dec_rows), pd.DataFrame(part_rows), pd.DataFrame(brk_rows)
    dec.to_csv(res / "trend_deciles.csv", index=False)
    part.to_csv(res / "trend_partial.csv", index=False)
    brk.to_csv(res / "trend_breakdown.csv", index=False)
    figure(dec)
    pd.set_option("display.width", 220)
    print(dec.round(3).to_string(index=False))
    print(part.round(3).to_string(index=False))
    print(brk.round(3).to_string(index=False))


def figure(dec):
    import evidence_figs as ef
    plt = ef._plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, v in zip(axes, VARIANTS):
        for s, col in (("real", ef.REAL), ("sign_flip", ef.NULL)):
            g = dec[(dec.variant == v) & (dec["sample"] == s)]
            ax.plot(g.decile, g.mean_target, "o-", color=col, label=f"target ({'real' if s == 'real' else 'sign flip null'})")
            ax.plot(g.decile, g.mean_cnn, "s--", color=col, alpha=0.7, label=f"CNN prediction ({'real' if s == 'real' else 'null'})")
        ax.axhline(0, color=ef.GREY, linewidth=0.6)
        ax.set_xlabel("decile of trend strength |t| on days 1 to 106 (1 = weakest)")
        ax.set_title({"v1": "V1: in-window line", "v3": "V3: pre-window drift"}[v], loc="left", fontsize=10)
    axes[0].set_ylabel("mean relative MAE gain after the window")
    axes[0].legend(fontsize=7)
    fig.suptitle("V1: the gain after the window falls with in-window trend strength, real and null alike; V3 (no in-window line): it does not",
                 x=0.01, ha="left", fontsize=10.5)
    ef.save(fig, "E1_oos_trend")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cnn_cfg.BASE))
    ap.add_argument("--draws", type=int, default=None)
    a = ap.parse_args()
    main(a.config, a.draws)
