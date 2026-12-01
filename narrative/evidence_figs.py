"""Figures of the evidence notebooks (notebooks/evidence/). Written by Claude.

Every figure reads aggregate files in results/ only, has a title that states its conclusion, shows
intervals, and uses one colour for real data (figstyle.REAL) and one for the null (figstyle.NULL)
throughout. Each function draws one figure, saves it to results/narrative/evidence/<name>.png and
returns it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import figstyle

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NAR = RES / "narrative"
EVID = NAR / "evidence"
REAL, NULL, THIRD, FOURTH = figstyle.REAL, figstyle.NULL, figstyle.THIRD, figstyle.FOURTH
GREY = figstyle.TEXT2


class MissingInput(Exception):
    pass


def need(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise MissingInput(str(path.relative_to(ROOT)))
    return pd.read_csv(path)


def _plt():
    import matplotlib.pyplot as plt
    figstyle.style()
    return plt


def save(fig, name: str):
    EVID.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(EVID / f"{name}.png", dpi=130)
    return fig


def wilson(p, n, z=1.645):
    p, n = np.asarray(p, float), np.asarray(n, float)
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def boot_mean_ci(x, n=1000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(m, 5), np.percentile(m, 95)


# ── E1: the CNN filter (point 4) ──────────────────────────────────────────────

def e1_hero():
    d = need(NAR / "poc_q5_deciles.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    styles = {"real": (REAL, "-o", "Fama-French portfolios (real)"), "sign_flip": (NULL, "-o", "sign flip null"),
              "drift_preserving": (NULL, "--s", "drift preserving null")}
    for ax, by, title in zip(axes, ("cnn", "label"), ("sorted by your CNN's score", "sorted by the in-window label")):
        for sample, (c, ls, name) in styles.items():
            g = d[(d.kind == "ff") & (d["sample"] == sample) & (d.by == by)]
            ax.fill_between(g.decile, g.lo, g.hi, color=c, alpha=0.15, linewidth=0)
            ax.plot(g.decile, g["mean"], ls, color=c, label=name, markersize=5)
        ax.axhline(0, color=GREY, linewidth=0.8)
        pc = need(NAR / "poc_positive_control.csv")
        pc = pc[pc.phi != "all"].astype({"phi": float}).set_index("phi")
        for phi, ls in ((0.8, "-"), (0.9, "--")):
            ax.axhline(pc.loc[phi, "mean_label_rel_mae"], color=THIRD, linestyle=ls, linewidth=1.5,
                       label=f"simulated OU windows, phi {phi} (if OU worked)")
        ax.set_title(title)
        ax.set_xlabel("decile of the in-window score (1 = lowest)")
        ax.set_xticks(range(1, 11))
    axes[0].set_ylabel("OU gain over random walk, next 21 days\n(relative MAE; 90% interval)")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.suptitle("A higher in-window score goes with worse OU after the window, in real data and in both nulls",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E1_hero_deciles")


def e1_label_null():
    h = need(NAR / "poc_label_null_hist.csv")
    t = need(NAR / "poc_label_null.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    x = (h.bin_left + h.bin_right) / 2
    axes[0].plot(x, h.ff_portfolios, color=REAL, label="your FF portfolio windows")
    axes[0].plot(x, h.stocks, color=REAL, linestyle="--", label="your stock windows")
    axes[0].plot(x, h.random_walk_126, color=NULL, label="pure random walks")
    axes[0].axvline(0.03, color=GREY, linestyle=":", linewidth=1)
    axes[0].set_xlabel("in-window label (126 days)")
    axes[0].set_ylabel("density")
    axes[0].legend(fontsize=8)
    axes[0].set_title("label distributions")
    rows = t[t.setting.isin(["random walk", "PoC stock windows", "PoC Fama-French portfolio windows"])]
    names, vals, n, cols = [], [], [], []
    for _, r in rows.iterrows():
        names.append(f"random walk {int(r.window)}d" if r.setting == "random walk" else
                     ("your stocks 126d" if "stock" in r.setting else "your portfolios 126d"))
        vals.append(r["pass_rate_0.03"])
        n.append(r.n_windows)
        cols.append(NULL if r.setting == "random walk" else REAL)
    lo, hi = wilson(np.array(vals), np.array(n))
    yy = np.arange(len(vals))
    axes[1].barh(yy, vals, color=cols, height=0.6)
    axes[1].errorbar(vals, yy, xerr=[np.array(vals) - lo, hi - np.array(vals)], fmt="none", ecolor="#191919", capsize=3)
    axes[1].set_yticks(yy, names)
    axes[1].set_xlabel("share of windows above 0.03 (90% interval)")
    axes[1].set_title("pass rate")
    fig.suptitle("Your real windows score like pure random walks on the in-window label", x=0.01, ha="left", fontsize=11)
    return save(fig, "E1_label_null")


def e1_positive_control():
    p = need(NAR / "poc_positive_control.csv")
    p = p[p.phi != "all"].astype({"phi": float})
    s = need(NAR / "poc_q5_summary.csv")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    lo, hi = wilson(p.share_ou_better_label_rel_mae, p.n_windows)
    ax.errorbar(p.phi, p.share_ou_better_label_rel_mae, yerr=[p.share_ou_better_label_rel_mae - lo, hi - p.share_ou_better_label_rel_mae],
                fmt="-o", color=NULL, capsize=3, label="simulated AR(1) windows with known phi")
    real = s[(s.kind == "ff") & (s["sample"] == "real")].iloc[0]
    rl, rh = wilson(real.share_ou_better, real.windows)
    ax.axhspan(rl, rh, color=REAL, alpha=0.25, linewidth=0)
    ax.axhline(real.share_ou_better, color=REAL, label="your real portfolio windows")
    ax.set_xlabel("true phi of the simulated windows (1.0 = random walk)")
    ax.set_ylabel("share of windows where OU beats\nthe random walk after the window")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("The measurement sees reversion when it is there; your windows sit at the random walk end", loc="left")
    return save(fig, "E1_positive_control")


def e1_honest_label():
    hl = need(NAR / "poc_honest_label.csv")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    g = hl[(hl.metric == "label_rel_mae") & (hl.H == 21)]
    for k, (sample, c) in enumerate((("real", REAL), ("sign_flip", NULL))):
        r = g[g["sample"] == sample].iloc[0]
        for j, by in enumerate(("label", "honest_label")):
            m, se = r[f"spearman_{by}_yearly_mean"], r[f"spearman_{by}_yearly_se"]
            ax.errorbar(j + (k - 0.5) * 0.2, m, yerr=1.645 * se, fmt="o", color=c, capsize=3,
                        label=("real portfolio windows" if sample == "real" else "sign flip null") if j == 0 else None)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_xticks([0, 1], ["your in-window label", "honest label\n(fit on 100 days, scored on the last 26)"])
    ax.set_ylabel("rank correlation with OU gain after\nthe window (H 21; mean over years, 90% interval)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("An honest label ranks the future no better on real data than on the null", loc="left")
    return save(fig, "E1_honest_label")


def e1_stocks():
    d = need(NAR / "poc_q5_deciles.csv")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for sample, (c, ls, name) in {"real": (REAL, "-o", "your stock windows (real)"), "sign_flip": (NULL, "-o", "sign flip null"),
                                  "drift_preserving": (NULL, "--s", "drift preserving null")}.items():
        g = d[(d.kind == "stocks") & (d["sample"] == sample) & (d.by == "cnn")]
        ax.fill_between(g.decile, g.lo, g.hi, color=c, alpha=0.15, linewidth=0)
        ax.plot(g.decile, g["mean"], ls, color=c, label=name, markersize=5)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("decile of your CNN's score (1 = lowest)")
    ax.set_ylabel("OU gain after the window\n(relative MAE, 21 days; 90% interval)")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("On your stock windows the same pattern: a higher score, a worse OU after the window", loc="left")
    return save(fig, "E1_stocks")


# ── E2: OU against the null (obstacle 2) ──────────────────────────────────────

def e2_hero():
    g = need(NAR / "q6_null_grid.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, fit in zip(axes, ("no detrending", "detrended (D1 c, D2 a)")):
        s = g[g.fit == fit].reset_index(drop=True)
        lab = [f"W{w} H{h}" for w, h in zip(s.W, s.H)]
        x = np.arange(len(s))
        ax.errorbar(x, s.real_pooled - s.sign_flip_pooled, yerr=s.sign_flip_pooled_spread / 2 + 1e-12, fmt="o", color=REAL,
                    capsize=2, label="real minus sign flip null (bar: spread of 2 null draws)")
        ax.plot(x, s.real_pooled - s.block_flip5_pooled, "s", color=NULL, label="real minus block sign flip (5 day blocks)",
                markersize=5, mfc="white")
        ax.plot(x, s.real_pooled - s.block_flip21_pooled, "^", color=NULL, label="real minus block sign flip (21 day blocks)",
                markersize=5)
        ax.axhline(0, color=GREY, linewidth=0.8)
        if fit.startswith("detrended"):
            pw = need(NAR / "power_curve.csv")
            pw = pw[(pw.source == "synthetic") & (pw.fit == "d1c_d2a")].set_index("pi")
            i60 = int(np.flatnonzero(((s.W == 60) & (s.H == 5)).values)[0])
            for pi, mk in ((0.2, "v"), (0.4, "^")):
                ax.plot(i60, pw.loc[pi, "pooled_excess_mean"], mk, color=THIRD, markersize=9,
                        label=f"planted OU, share {pi} in 20% of stocks (if OU worked)")
            ax.legend(fontsize=7, loc="lower left")
        ax.set_xticks(x, lab, rotation=90, fontsize=7)
        ax.set_title(fit)
    axes[0].set_ylabel("pooled OU skill: real minus null")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("OU matches the null at short windows; it falls behind at long windows and horizons, more when detrended",
                 x=0.01, ha="left", fontsize=10)
    return save(fig, "E2_hero_grid")


def e2_autocorr():
    a = need(NAR / "q6_autocorrelation.csv")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    periods = ["all", "1999-2006", "2007-2014", "2015-2018", "2019-2025"]
    colors = [REAL, "#6a4ce2", "#00b894", "#f2a600", "#ee7fac"]
    for k, (p, c) in enumerate(zip(periods, colors)):
        s = a[a.period == p]
        ax.errorbar(s.lag + (k - 2) * 0.08, s.autocorr, yerr=[s.autocorr - s.lo90, s.hi90 - s.autocorr], fmt="o-" if p == "all" else "o",
                    color=c, capsize=2, label=p, markersize=4 if p != "all" else 6)
    ax.axhline(0, color=NULL, linewidth=1.2, label="sign flip null (zero by construction)")
    ax.set_xlabel("lag (days)")
    ax.set_ylabel("autocorrelation of daily residual\nreturns (pooled; 90% interval)")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Daily residual returns show slight reversal at lags 1 and 2, not continuation", loc="left")
    return save(fig, "E2_autocorr")


def e2_gated():
    q = need(NAR / "q7_gated.csv")
    q = q[q.period == "all"]
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    gates = ["none", "admissible", "adf", "both"]
    for ax, col, title in zip(axes, ("pass_rate", "pooled_skill"), ("share of windows passing the gate", "pooled OU skill on passing windows")):
        for j, fit in enumerate(("no detrending", "detrended (D1 c, D2 a)")):
            for k, (kind, c) in enumerate((("real", REAL), ("sign_flip", NULL))):
                s = q[(q.fit == fit) & (q.kind == kind)].set_index("gate").reindex(gates)
                x = np.arange(4) + (2 * j + k - 1.5) * 0.18
                err = s.pooled_skill_range / 2 if col == "pooled_skill" else None
                ax.errorbar(x, s[col], yerr=err, fmt="o" if j == 0 else "s", color=c, capsize=2,
                            label=f"{kind.replace('_', ' ')}, {fit.split(' (')[0]}")
        ax.set_xticks(np.arange(4), gates)
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    fig.suptitle("Restricting OU to windows that look mean reverting does not make real data beat the null",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E2_gated")


def e2_methods():
    m = need(NAR / "ou_by_method.csv")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for j, fit in enumerate(("no detrending", "detrended (D1 c, D2 a)")):
        s = m[m.fit == fit].reset_index(drop=True)
        x = np.arange(len(s)) + (j - 0.5) * 0.25
        ax.plot(x, s.real_pooled, "o" if j == 0 else "s", color=REAL, label=f"real, {fit.split(' (')[0]}")
        ax.errorbar(x, s.null_mean, yerr=[s.null_mean - s.null_min, s.null_max - s.null_mean], fmt="o" if j == 0 else "s",
                    color=NULL, capsize=2, label=f"sign flip null, {fit.split(' (')[0]} (range of 3 draws)", mfc="white")
    ax.set_xticks(np.arange(len(s)), s.method)
    ax.set_ylabel("pooled OU skill (W 60, H 5)")
    ax.legend(fontsize=7)
    ax.set_title("OU does not beat the null under any residualization tried", loc="left")
    return save(fig, "E2_methods")


def e2_power():
    p = need(NAR / "power_curve.csv")
    q = need(NAR / "power_pca.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    syn = p[(p.source == "synthetic") & (p.fit == "d1c_d2a")].sort_values("pi")
    lo, hi = wilson(syn.pooled_detect_rate, syn.sims)
    axes[0].errorbar(syn.pi, syn.pooled_detect_rate, yerr=[syn.pooled_detect_rate - lo, hi - syn.pooled_detect_rate], fmt="-o",
                     color=REAL, capsize=2, label="CRSP size, true residual")
    for resid, ls in (("true", "--o"), ("pca", "-s")):
        s = q[(q.kind == "constant") & (q.residual == resid)].sort_values("pi")
        lo, hi = wilson(s.pooled_detect_rate, s.sims)
        axes[0].errorbar(s.pi, s.pooled_detect_rate, yerr=[s.pooled_detect_rate - lo, hi - s.pooled_detect_rate], fmt=ls,
                         color=FOURTH if resid == "pca" else THIRD, capsize=2, label=f"smaller market, {resid} residual")
    axes[0].set_title("constant OU in 20% of stocks")
    for resid, ls in (("true", "--o"), ("pca", "-s")):
        s = q[(q.kind == "episodes") & (q.residual == resid)].sort_values("pi")
        lo, hi = wilson(s.pooled_detect_rate, s.sims)
        axes[1].errorbar(s.pi, s.pooled_detect_rate, yerr=[s.pooled_detect_rate - lo, hi - s.pooled_detect_rate], fmt=ls,
                         color=FOURTH if resid == "pca" else THIRD, capsize=2, label=f"{resid} residual")
    axes[1].set_title("OU in episodes (on and off)")
    for ax in axes:
        ax.axhline(0.05, color=GREY, linestyle=":", linewidth=0.8)
        ax.set_xlabel("planted OU share of the residual variance")
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("detection probability of pooled skill\n(sign flip test, 5%; 90% interval)")
    fig.suptitle("Through the PCA pipeline planted OU must be large to be seen, and skill in episodes is rarely seen",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E2_power")


# ── E3: the residualization (point 6) ─────────────────────────────────────────

def e3_hero():
    s = need(NAR / "dependence_pairs_summary.csv")
    r2 = need(NAR / "resid_r2_crsp.csv")
    s = s[(s.period == "all") & (s.W == 60)]
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    between = s[s.fit == "d1c"].rank_corr_b.sort_values().values
    axes[0].plot(np.arange(len(between)), between, "o", color=REAL, markersize=3)
    axes[0].set_xlabel("the 120 pairs of the 16 residualizations, sorted")
    axes[0].set_ylabel("rank correlation of phi across stocks\n(detrended fit, W 60, mean over months)")
    axes[0].set_title("real data: per stock agreement between methods")
    r = r2[r2.stat == "rank_corr_phi"].copy()
    r["pair"] = r.a + " / " + r.b
    r["level"] = (r.after_burst + r.calm_before) / 2
    pairs = r.pair.unique()
    for k, (kind, c) in enumerate((("crsp real", REAL), ("crsp sign_flip", NULL))):
        g = r[r.data == kind].set_index("pair").reindex(pairs)
        axes[1].plot(g.level, np.arange(len(pairs)) + (k - 0.5) * 0.2, "o", color=c,
                     label="real" if kind == "crsp real" else "sign flip null")
    axes[1].set_yticks(np.arange(len(pairs)), pairs, fontsize=8)
    axes[1].set_xlabel("rank correlation of phi")
    axes[1].set_title("the same pairs on the null")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Residualizations disagree per stock, and the disagreement is as large on the sign flip null",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E3_hero_disagreement")


def e3_k_rules():
    sp = need(RES / "dependence_spectrum.csv")
    sp["date"] = pd.to_datetime(sp.date)
    m = sp.set_index("date")[["k_mp", "k_gap", "k_ah", "k_bai_ng", "k_onatski"]].resample("ME").median()
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    names = {"k_mp": "Marchenko Pastur", "k_gap": "largest eigengap", "k_ah": "Ahn Horenstein", "k_bai_ng": "Bai Ng", "k_onatski": "Onatski"}
    for col, c in zip(names, (REAL, FOURTH, THIRD, "#f2a600", "#ee7fac")):
        ax.plot(m.index, m[col], color=c, label=names[col], linewidth=1.5)
    ax.set_ylabel("number of factors k (monthly median)")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Counting rules disagree on k, from 1 to about 20, and stay apart over time", loc="left")
    return save(fig, "E3_k_rules")


def e3_decorrelation():
    sc = need(RES / "residualization_scores.csv")
    d = sc[(sc.horizon == "daily") & sc.method.str.fullmatch(r"pca\d+")].copy()
    d["k"] = d.method.str[3:].astype(int)
    rows = []
    for k, g in d.groupby("k"):
        m, lo, hi = boot_mean_ci(g.excess_corr2.values)
        rows.append((k, m, lo, hi))
    r = pd.DataFrame(rows, columns=["k", "m", "lo", "hi"]).sort_values("k")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(r.k, r.lo, r.hi, color=REAL, alpha=0.2, linewidth=0)
    ax.plot(r.k, r.m, "-o", color=REAL, markersize=4, label="real residuals (90% interval over months)")
    ax.set_xscale("log")
    ax.set_xlabel("number of PCA factors k (log scale)")
    ax.set_ylabel("excess squared correlation\nbetween residuals")
    ax.axvline(18, color=GREY, linestyle=":", linewidth=1)
    ax.legend(fontsize=8)
    ax.set_title("Decorrelation keeps improving up to k = 200: no turning point picks k", loc="left")
    return save(fig, "E3_decorrelation")


def e3_stress():
    r2 = need(NAR / "resid_r2_crsp.csv")
    r3 = need(NAR / "resid_r3_r2_synthetic.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, d, title in ((axes[0], r2, "CRSP: after a burst minus after calm"), (axes[1], r3, "synthetic with a planted regime change")):
        s = d[d.stat == "rank_corr_phi"]
        pairs = s[["a", "b"]].drop_duplicates().apply(lambda r: f"{r.a} / {r.b}", axis=1).tolist()
        for k, (kind, c) in enumerate((("real", REAL), ("sign_flip", NULL))):
            g = s[s.data.str.endswith(kind)].reset_index(drop=True)
            x = np.arange(len(g)) + (k - 0.5) * 0.25
            ax.errorbar(x, g["diff"], yerr=[g["diff"] - g.lo90, g.hi90 - g["diff"]], fmt="o", color=c, capsize=2,
                        label="real" if kind == "real" else "sign flip null")
        ax.axhline(0, color=GREY, linewidth=0.8)
        ax.set_xticks(np.arange(len(pairs)), pairs, rotation=60, fontsize=7, ha="right")
        ax.set_title(title)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("change in rank correlation of phi\n(90% interval, bootstrap over dates)")
    fig.suptitle("Methods do not disagree more after stress than the null does", x=0.01, ha="left", fontsize=11)
    return save(fig, "E3_stress")


# ── E4: detrending (point 5) ──────────────────────────────────────────────────

def e4_hero():
    m = need(NAR / "dependence_agreement_monthly.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, W in zip(axes, (60, 126)):
        for k, (kind, c) in enumerate((("between methods, detrended", REAL), ("same method, with and without detrending", FOURTH))):
            for j, col in enumerate(("rank_corr_b", "signal_same")):
                v = m[(m.W == W) & (m.kind == kind)][col]
                mean, lo, hi = boot_mean_ci(v.values)
                ax.bar(j + (k - 0.5) * 0.35, mean, width=0.33, color=c, label=kind if j == 0 else None)
                ax.errorbar(j + (k - 0.5) * 0.35, mean, yerr=[[mean - lo], [hi - mean]], color="#191919", capsize=3)
        ax.set_xticks([0, 1], ["rank correlation of phi", "share of same signals"])
        ax.set_title(f"window W = {W}")
    axes[0].set_ylabel("agreement (median over method pairs;\nmean over months, 90% interval)")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.suptitle("Detrending moves phi and the signals more than switching residualization does", x=0.01, ha="left", fontsize=11)
    return save(fig, "E4_hero_detrend_vs_method")


def e4_trends():
    t = need(NAR / "trend_t3_crsp.csv")
    q = need(NAR / "poc_q5_trend_test.csv")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9.5, 4))
    rows = []
    for W in (60, 126):
        r = t[(t.stat == "z_gamma") & (t.W == W) & (t["null"] == "sign_flip") & (t.data == "real")].iloc[0]
        rows.append((f"CRSP PCA residuals, W {W}", r, None))
    for kind, name in (("stocks", "your FF5 stock residuals"), ("ff", "your FF portfolios (excess returns)")):
        for W in (60, 126):
            r = q[(q.kind == kind) & (q.W == W) & (q["null"] == "sign_flip") & (q["sample"] == "real")].iloc[0]
            r2 = q[(q.kind == kind) & (q.W == W) & (q["null"] == "drift_preserving") & (q["sample"] == "real")].iloc[0]
            rows.append((f"{name}, W {W}", r, r2))
    for i, (name, r, r2) in enumerate(rows):
        ax.errorbar(r.share_above, i, xerr=[[r.share_above - r.lo90], [r.hi90 - r.share_above]], fmt="o", color=REAL, capsize=3,
                    label="real, against the sign flip null" if i == 0 else None)
        if r2 is not None:
            ax.errorbar(r2.share_above, i + 0.25, xerr=[[r2.share_above - r2.lo90], [r2.hi90 - r2.share_above]], fmt="s", color=REAL,
                        mfc="white", capsize=3, label="real, against a null that keeps the drift" if i == 2 else None)
    ax.axvline(0.05, color=NULL, linewidth=1.5, label="either null (5% by construction)")
    ax.set_yticks(np.arange(len(rows)), [r[0] for r in rows])
    ax.set_xlabel("share of windows whose trend exceeds the null's 95th percentile (90% interval)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2)
    fig.suptitle("Trends beyond noise appear only on the Fama-French portfolios, and their drift explains them",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E4_trends_poc_vs_crsp")


def e4_t2():
    t = need(NAR / "trend_t2_phi.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    fits = ["none", "trend", "demeaned"]
    s = t[t.data == "calibrated/positive/oracle"].set_index("fit").reindex(fits)
    axes[0].bar(np.arange(3), s.bias, color=REAL, yerr=1.645 * s.sd_phi / np.sqrt(s.windows), capsize=3)
    axes[0].set_xticks(np.arange(3), ["no trend", "fitted trend", "demeaned returns"])
    axes[0].set_ylabel("bias of phi (true 0.9, W 60)")
    axes[0].set_title("bias on true OU spreads")
    r = t[t.data == "pure random walk"].set_index("fit").reindex(fits)
    lo, hi = wilson(r.share_admissible, r.windows)
    axes[1].bar(np.arange(3), r.share_admissible, color=NULL, yerr=[r.share_admissible - lo, hi - r.share_admissible], capsize=3)
    axes[1].set_xticks(np.arange(3), ["no trend", "fitted trend", "demeaned returns"])
    axes[1].set_ylabel("share of random walk windows\nthat look mean reverting")
    axes[1].set_title("pass rate on pure random walks")
    fig.suptitle("A trend in the fit biases phi down and lets almost every random walk pass", x=0.01, ha="left", fontsize=11)
    return save(fig, "E4_t2")


def e4_t1():
    t = need(NAR / "trend_t1_drift_seeds.csv")
    cal = need(NAR / "trend_t6d_calibration.csv")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    s = t[t.factor_mean == "zero"]
    for k, (how, c) in enumerate((("true_factors", REAL), ("pca", FOURTH))):
        g = s[s.residualization == how].groupby("loading_drift").var_ratio_z_gamma
        m = g.mean().reindex(["off", "calibrated", "fast"]) - 1
        lo = g.quantile(0.05).reindex(m.index) - 1
        hi = g.quantile(0.95).reindex(m.index) - 1
        x = np.arange(3) + (k - 0.5) * 0.35
        ax.bar(x, m, width=0.33, color=c, label="loadings estimated, true factors" if how == "true_factors" else "pipeline (PCA)")
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor="#191919", capsize=3)
    ax.plot(np.arange(3), np.zeros(3), "D", color=NULL, markersize=7, label="oracle (true residual): zero by construction")
    ax.set_xticks(np.arange(3), ["no loading drift", f"calibrated ({cal.calibrated_loading_drift.iloc[0]:.3f} per day)", "twice calibrated"])
    ax.set_ylabel("excess variance of the trend slope\nover the oracle (5 seeds, 90% range)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Estimating the residualization alone creates spurious trends, more with drifting loadings", loc="left")
    return save(fig, "E4_t1")


def e4_t6c():
    f = need(NAR / "trend_t6c_fingerprint.csv")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    terms = ["cum_mkt", "beta_x_cum_mkt"]
    for k, (kind, c) in enumerate((("real", REAL), ("sign_flip", NULL))):
        s = f[(f.kind == kind) & (f.spec == "market")].set_index("term").reindex(terms)
        x = np.arange(2) + (k - 0.5) * 0.25
        ax.errorbar(x, s.coef, yerr=[s.coef - s.lo95, s.hi95 - s.coef], fmt="o", color=c, capsize=3,
                    label=f"{kind.replace('_', ' ')} (explains {100 * s.share_drift_variance_explained.iloc[0]:.2f}% of drift variance)")
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_xticks([0, 1], ["cumulative market return", "(prior beta - 1) x cumulative market"])
    ax.set_ylabel("effect on 60 day residual drift\n(95% interval, clustered by window)")
    ax.legend(fontsize=8)
    ax.set_title("Leakage leaves a clear fingerprint, but it explains a tiny part of the drift", loc="left")
    return save(fig, "E4_t6c")


# ── E5: operating conditions ──────────────────────────────────────────────────

def e5_hero():
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = []
    i = 0
    for fit, suf in (("no detrending", ""), ("detrended, D2 a", "_d1c_d2a"), ("detrended, D2 b", "_d1c_d2b")):
        for model in ("c", "gbdt_c"):
            for k, (kind, c) in enumerate((("real", REAL), ("null", NULL))):
                tag = f"pca18{'_null' if kind == 'null' else ''}{suf}"
                m = need(NAR / f"env_models_{tag}.csv").set_index("model").loc[model]
                x = i + (k - 0.5) * 0.3
                ax.errorbar(x, m.gain_vs_b_pct, yerr=[[m.gain_vs_b_pct - m.gain_lo_pct], [m.gain_hi_pct - m.gain_vs_b_pct]],
                            fmt="o", color=c, capsize=3, label=("real" if kind == "real" else "sign flip null") if i == 0 else None)
            labels.append(f"{'logistic' if model == 'c' else 'boosting'}\n{fit}")
            i += 1
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_xticks(range(len(labels)), labels, fontsize=7)
    ax.set_ylabel("log loss gain of operating conditions\nover OU internal, % (90% interval)")
    ax.legend(fontsize=8)
    ax.set_title("The operating conditions add as much on the sign flip null as on real data", loc="left")
    return save(fig, "E5_hero_gain")


def e5_univariate():
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, (kind, c) in enumerate((("", REAL), ("_null", NULL))):
        u = need(NAR / f"env_univariate_pca18{kind}_d1c_d2a.csv")
        x = np.arange(len(u)) + (k - 0.5) * 0.25
        ax.plot(x, u.auc_val, "o", color=c, label="real" if not kind else "sign flip null")
    ax.axhline(0.5, color=GREY, linewidth=0.8)
    ax.set_xticks(np.arange(len(u)), u.feature, rotation=60, fontsize=7, ha="right")
    ax.set_ylabel("validation AUC of |z| (detrended)")
    ax.legend(fontsize=8)
    ax.set_title("No single operating condition separates failing from working episodes", loc="left")
    return save(fig, "E5_univariate")


# ── E7: the route ─────────────────────────────────────────────────────────────

def e7_pairs_layer():
    p = need(NAR / "pairs_reversal_check.csv")
    p = p[p.train_size == 504].sort_values("lgb_all_auc")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2, 1]})
    y = np.arange(len(p))
    axes[0].plot(p.lgb_all_auc, y, "o", color=REAL, label="your LightGBM layer (mean fold AUC)")
    axes[0].plot(p.momentum_1d_auc, y, "s", color=NULL, label="'tomorrow moves like today'")
    axes[0].plot(p.hedged_reversal_1d_auc, y, "^", color=THIRD, label="one day reversal on the tradable return")
    axes[0].axvline(0.5, color=GREY, linewidth=0.8)
    axes[0].set_yticks(y, p.pair, fontsize=7)
    axes[0].set_xlabel("AUC, next day direction (504 day training)")
    axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    axes[1].barh(y, p.beta_share, color=FOURTH)
    axes[1].set_yticks(y, [])
    axes[1].set_xlabel("share of target variance from\nthe hedge ratio's daily change")
    fig.suptitle("The pairs layer's AUC is mostly the rolling hedge ratio, which a one line rule matches",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E7_pairs_layer")


def e7_coint():
    c = need(NAR / "route" / "coint_screen_counts.csv")
    s = need(NAR / "route" / "coint_summary.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    lo, hi = wilson(c.share, c.pairs_screened)
    axes[0].barh(np.arange(len(c)), c.share, color=REAL, xerr=[c.share - lo, hi - c.share], capsize=3)
    axes[0].set_yticks(np.arange(len(c)), c.test)
    axes[0].set_xlabel("share of the 295 pairs passing (90% interval)")
    axes[0].set_title("static screen")
    axes[1].barh(np.arange(len(s)), s.frac_valid, color=REAL)
    axes[1].set_yticks(np.arange(len(s)), s.pair, fontsize=7)
    axes[1].set_xlabel("share of rolling windows with valid cointegration")
    axes[1].set_title("rolling validity")
    fig.suptitle("Cointegration rarely holds, and where it does, only part of the time", x=0.01, ha="left", fontsize=11)
    return save(fig, "E7_coint")


def e7_hmm():
    s = need(NAR / "route" / "hmm_summary.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    bases = ["ar1_garch", "ar1_trend_garch", "ar1_localmean_garch", "rw_garch", "best_ar"]
    for ax, metric in zip(axes, ("log_score", "crps")):
        for k, (variant, c) in enumerate((("a", REAL), ("b", FOURTH))):
            g = s[(s.metric == metric) & (s.variant == variant) & (s.step == 63) & (s.hmm == "hmm")].set_index("baseline").reindex(bases)
            x = np.arange(len(bases)) + (k - 0.5) * 0.25
            ax.errorbar(x, g.share_hmm_better_bh, yerr=[g.share_hmm_better_bh - g.share_lo90, g.share_hi90 - g.share_hmm_better_bh],
                        fmt="o", color=c, capsize=3, label=f"hedge ratio {'1' if variant == 'a' else 'Engle Granger'}")
        ax.set_xticks(np.arange(len(bases)), ["AR(1)+GARCH", "+ trend", "+ local mean", "random walk", "best AR"], fontsize=8)
        ax.set_title(metric.replace("_", " "))
    axes[0].set_ylabel("share of the 44 pairs where the HMM is\nsignificantly better (BH 10%; 90% interval)")
    axes[0].legend(fontsize=8)
    fig.suptitle("How often your level HMM beats each single regime baseline across 44 distinct pairs", x=0.01, ha="left", fontsize=11)
    return save(fig, "E7_hmm")


# ── E6: heterogeneity ─────────────────────────────────────────────────────────

def e6_endpoints():
    sets = [("crsp_primary_endpoints.csv", "CRSP, detrended"), ("crsp_none_primary_endpoints.csv", "CRSP, no detrending"),
            ("pairs_primary_endpoints.csv", "your pairs, your GMM features")]
    data = [(need(NAR / "heterogeneity" / f), t) for f, t in sets]
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    for ax, (e, title) in zip(axes, data):
        y = np.arange(len(e))
        pos = e.positive_after_holm.values.astype(bool)
        ax.axvspan(-1.645, 1.645, color=NULL, alpha=0.15, linewidth=0, label="null: 90% band")
        ax.axvline(0, color=NULL, linewidth=1)
        ax.plot(e.z[~pos], y[~pos], "o", color=REAL, mfc="white", label="real, not positive after Holm")
        if pos.any():
            ax.plot(e.z[pos], y[pos], "o", color=REAL, label="real, positive after Holm")
        if title.startswith("CRSP"):
            sims = need(NAR / "heterogeneity" / "synthetic_h6_sims.csv")
            ref, hit = sims[sims.delta == 0], sims[sims.delta == 1.0]
            zc = [(hit[k].mean() - ref[k].mean()) / ref[k].std() if k in sims and ref[k].std() > 0 else np.nan
                  for k in e.endpoint]
            ax.plot(np.clip(zc, -4, 6), y, "D", color=THIRD, markersize=5, label="planted group effect, H6 (if it existed)")
        ax.set_yticks(y, [x.split("_", 1)[0] + " " + x.split("_", 1)[1].replace("_", " ") for x in e.endpoint], fontsize=7)
        ax.set_title(title)
        ax.set_xlabel("z against 19 sign flip draws")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("No heterogeneity endpoint stands out on CRSP; on your pairs a weak global signal does",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E6_endpoints")


def e6_control():
    d = need(NAR / "heterogeneity" / "synthetic_h6_detection.csv").sort_values("delta")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.9))
    x = np.arange(len(d))
    for col, c, name in (("P6_knn200_minus_ridge_detect", REAL, "P6: nearest neighbours beat the global model"),
                         ("P4_median_I2_stock_detect", FOURTH, "P4: spread of effects across stocks"),
                         ("P7_ridge_r2_detect", THIRD, "P7: the pooled (global) model")):
        lo, hi = wilson(d[col], d.sims)
        ax.errorbar(x, d[col], yerr=[d[col] - lo, hi - d[col]], fmt="-o", color=c, capsize=3, label=name)
    ax.axhline(0.05, color=GREY, linestyle=":", linewidth=0.8)
    ax.set_xticks(x, [f"{dl:g}\n(R2 {r:.3f})" for dl, r in zip(d.delta, d.per_group_r2_cond)], fontsize=8)
    ax.set_xlabel("planted strength delta (measured per group R squared of y on the condition)")
    ax.set_ylabel("detection rate (90% interval)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("A cancelling group effect: nearest neighbours see it, the pooled model never does", loc="left")
    return save(fig, "E6_control")


def e7_hmm3():
    """Rerun 3 (split sample, clean screen): the share of pairs where the HMM is significantly better, per baseline."""
    s = need(NAR / "route" / "hmm3_summary.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    bases = ["ar1_garch", "ar1_tgarch", "ar1_trend_garch", "ar1_localmean_garch", "rw_garch", "best_ar"]
    labels = ["AR(1)+GARCH", "Student t\nAR(1)+GARCH", "+ trend", "+ local mean", "random walk", "best AR"]
    for ax, metric in zip(axes, ("log_score", "crps")):
        for k, (variant, c) in enumerate((("a", REAL), ("b", FOURTH))):
            g = s[(s.metric == metric) & (s.variant == variant) & (s.hmm == "hmm")].set_index("baseline").reindex(bases)
            x = np.arange(len(bases)) + (k - 0.5) * 0.25
            ax.errorbar(x, g.share_hmm_better_bh, yerr=[g.share_hmm_better_bh - g.share_lo90, g.share_hi90 - g.share_hmm_better_bh],
                        fmt="o", color=c, capsize=3, label=f"hedge ratio {'1' if variant == 'a' else 'from 2006 to 2014'}")
        ax.axhline(0.5, color=NULL, linestyle="--", linewidth=1, label="the rule's threshold (half the pairs)")
        ax.axvspan(0.6, 1.4, color=NULL, alpha=0.08, linewidth=0)
        ax.set_xticks(np.arange(len(bases)), labels, fontsize=8)
        ax.set_title(metric.replace("_", " "))
    axes[0].set_ylabel("share of the 43 clean pairs where the HMM is\nsignificantly better (BH 10%; 90% interval)")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Pairs chosen without look-ahead: the HMM beats Gaussian baselines, but never a single regime Student t model",
                 x=0.01, ha="left", fontsize=10.5)
    return save(fig, "E7_hmm3")


def e1_oos():
    """The CNN on the out-of-sample target (narrative/cnn_oos): rank correlation with the target on test, real and null."""
    m = need(NAR / "cnn_oos" / "metrics.csv")
    m = m[m.metric == "spearman"]
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    models = ["cnn", "baseline1", "baseline2"]
    labels = ["CNN", "Baseline 1\nin-window gain", "Baseline 2\nyour 4 features"]
    titles = {"v1": "V1: no filter (main)", "v2": "V2: trend filter", "v3": "V3: pre-window drift"}
    for ax, v in zip(axes, ("v1", "v2", "v3")):
        for k, (sample, col, lab) in enumerate((("real", REAL, "real windows"), ("sign_flip", NULL, "sign flip null"))):
            g = m[(m.variant == v) & (m["sample"] == sample)].set_index("model").reindex(models)
            x = np.arange(3) + (k - 0.5) * 0.25
            ax.errorbar(x, g.value, yerr=[g.value - g.lo90, g.hi90 - g.value], fmt="o", color=col, capsize=3, label=lab)
        ax.axhline(0, color=GREY, linewidth=0.8)
        ax.set_xticks(np.arange(3), labels, fontsize=8)
        n = int(m[(m.variant == v) & (m["sample"] == "real")].test_windows.iloc[0])
        ax.set_title(f"{titles[v]} ({n:,} test windows)", fontsize=9, loc="left")
    axes[0].set_ylabel("rank correlation with the gain after the\nwindow, test set (90% interval over months)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Trained on the out-of-sample target, the CNN learns something, but more on spreads without reversion",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E1_oos")


def e1_oos_trend():
    """The out-of-sample target and the CNN's prediction per decile of in-window trend strength (narrative/cnn_oos/analysis.py)."""
    import sys
    dec = need(NAR / "cnn_oos" / "trend_deciles.csv")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "cnn_oos"))
    import analysis
    analysis.figure(dec)
    import matplotlib.pyplot as plt
    return plt.gcf()
