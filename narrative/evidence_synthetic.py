"""E0's figures: the synthetic market, recovery of the residual, planted signal in and out, the nulls,
and power (Claude). Synthetic data only.

The light figures (decomposition, nulls) are computed here when the notebook runs; the pipeline runs
come from narrative/e0_synthetic.py (results/narrative/e0_recovery.csv, e0_vr.csv) and the power
checks from power_check.py and power_pca.py (power_curve.csv, power_pca.csv).
"""
import numpy as np
import pandas as pd

from evidence_figs import FOURTH, GREY, NAR, NULL, REAL, THIRD, _plt, need, save, wilson

SHARE_COL = {0.0: GREY, 0.2: THIRD, 0.4: FOURTH}


def decomposition_parts(pi=0.4, b=0.9, T=750, N=30, seed=5):
    """Exact split of each stock's return into factor, random walk and OU parts.

    simulate_market draws the same random numbers for any ou_share, so with ou_share = 0 the
    residual is sd * z (the random walk noise alone); with ou_share = pi it is
    sd * (sqrt(1 - pi) z + diff(o)). Hence RW part = sqrt(1 - pi) * u0 and OU part = u - RW part."""
    from residual_reversion.synthetic import simulate_market
    m = simulate_market(T=T, N=N, ou_share=pi, b=b, seed=seed)
    m0 = simulate_market(T=T, N=N, ou_share=0.0, b=b, seed=seed)
    u, u0 = m.idio.values, m0.idio.values
    factor = m.panel.ret.values - m.panel.rf.values[:, None] - u
    rw = np.sqrt(1 - pi) * u0
    ou = u - rw
    return m.panel.ret.index, factor, rw, ou


def e0_decomposition(stocks=(0, 1, 2), pi=0.4, b=0.9):
    _, factor, rw, ou = decomposition_parts(pi, b)
    idx = np.arange(len(factor))
    plt = _plt()
    fig, axes = plt.subplots(1, len(stocks), figsize=(13, 3.8), sharey=True)
    for ax, j in zip(axes, stocks):
        ax.plot(idx, np.cumsum(factor[:, j]), color=GREY, linewidth=1, label="factor part (cumulative)")
        ax.plot(idx, np.cumsum(rw[:, j]), color=REAL, linewidth=1, label="random walk part w")
        ax.plot(idx, np.cumsum(ou[:, j]), color=FOURTH, linewidth=1.2, label="OU part o")
        ax.set_title(f"synthetic stock {j + 1}", loc="left", fontsize=10)
        ax.set_xlabel("synthetic trading day")
    axes[0].set_ylabel("cumulative log return")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Three synthetic stocks split into their parts (OU share {pi}, b = {b}): only the purple part reverts",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E0_decomposition")


def e0_recovery():
    r = need(NAR / "e0_recovery.csv")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, col, lab in (("fixed", REAL, "fixed loadings"), ("drifting", FOURTH, "loadings drifting at the CRSP rate")):
        g = r[r.loadings == name].sort_values("k")
        ax.plot(g.k, g.corr_median, "o-", color=col, label=lab + " (median stock)")
        ax.fill_between(g.k, g.corr_q10, g.corr_q90, color=col, alpha=0.15, linewidth=0)
    ax.axvline(r.k_true.iloc[0], color=GREY, linestyle="--", linewidth=1, label=f"true number of factors ({r.k_true.iloc[0]})")
    ax.set_xlabel("number of PCA factors k")
    ax.set_ylabel("correlation of estimated with\ntrue residual return, per stock")
    ax.set_ylim(None, 1.0)
    ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("The pipeline recovers the residual well over a wide range of k: it peaks below the true k and falls with too many factors",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E0_recovery")


def e0_vr():
    v = need(NAR / "e0_vr.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    for s, g in v.groupby("ou_share"):
        col = SHARE_COL.get(round(s, 2), REAL)
        axes[0].plot(g.q, g.vr_theory, "--", color=col, linewidth=1.2)
        axes[0].plot(g.q, g.vr_true, "o-", color=col, markersize=4, linewidth=1, label=f"OU share {s}: true residual")
        axes[0].plot(g.q, g.vr_pipeline, "s:", color=col, markersize=4, linewidth=1, label=f"OU share {s}: pipeline residual")
    axes[0].axhline(1, color=GREY, linewidth=0.6)
    axes[0].set_xlabel("horizon q (days)")
    axes[0].set_ylabel("variance ratio VR(q)")
    axes[0].set_title("dashed: theory", loc="left", fontsize=9)
    axes[0].legend(fontsize=7, ncol=1)
    base = v[v.ou_share == 0].set_index("q")
    for s, g in v[v.ou_share > 0].groupby("ou_share"):
        g = g.set_index("q")
        kept = (base.vr_pipeline - g.vr_pipeline) / (base.vr_true - g.vr_true)
        axes[1].plot(kept.index, kept.values, "o-", color=SHARE_COL.get(round(s, 2), REAL), label=f"OU share {s}")
    axes[1].axhline(1, color=GREY, linewidth=0.6)
    axes[1].set_ylim(0, 1.3)
    axes[1].set_xlabel("horizon q (days)")
    axes[1].set_ylabel("share of the planted VR drop that\nthe pipeline residual keeps")
    axes[1].legend(fontsize=8)
    fig.suptitle("Planted reversion in, measured reversion out: the pipeline residual keeps about 90% of the planted VR drop", x=0.01, ha="left", fontsize=11)
    return save(fig, "E0_vr")


def null_versions(pi=0.4, b=0.9, T=2520, seed=3, block=21, draws=20):
    """One synthetic residual with planted OU, and `draws` versions of each null."""
    from residual_reversion.synthetic import simulate_market
    import ou_null_diagnosis as ond
    u = simulate_market(T=T, N=1, ou_share=pi, b=b, n_industries=1, n_style=0, seed=seed).idio.values
    rng = np.random.default_rng(seed + 1)
    flips = [u * np.where(rng.random(u.shape) < 0.5, -1.0, 1.0) for _ in range(draws)]
    boots = [ond.block_bootstrap(u, block, seed + 2 + i) for i in range(draws)]
    return u[:, 0], {"sign flip": [f[:, 0] for f in flips], f"block bootstrap ({block} day blocks)": [x[:, 0] for x in boots]}


def _acf(x, lags):
    x = x - x.mean()
    return np.array([float(np.dot(x[:-k], x[k:]) / np.dot(x, x)) for k in lags])


def e0_nulls(pi=0.4, b=0.9):
    from residual_reversion.reversion import variance_ratios
    u, nulls = null_versions(pi, b)
    plt = _plt()
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    lags, qs = np.arange(1, 11), [1, 2, 5, 10, 20, 40, 60]
    theory = [(1 - pi) + pi * (1 - b ** q) / (q * (1 - b)) for q in qs]
    axes[2].plot(qs, theory, "--", color=GREY, linewidth=1, label="theory, planted OU")
    axes[1].plot(lags, -pi * (1 - b) / 2 * b ** (lags - 1), "--", color=GREY, linewidth=1)
    axes[0].plot(np.cumsum(u[:500]), color=REAL, linewidth=1.2, label="planted OU (share 0.4)")
    axes[1].plot(lags, _acf(u, lags), "o-", color=REAL, markersize=3)
    axes[2].plot(qs, variance_ratios(u[:, None], qs), "o-", color=REAL, markersize=3, label="planted OU")
    axes[3].plot(pd.Series(u).rolling(63).std().values[63:1000] * np.sqrt(252), color=REAL, linewidth=2.2,
                 label="planted OU")
    for (name, xs), col in zip(nulls.items(), (NULL, THIRD)):
        axes[0].plot(np.cumsum(xs[0][:500]), color=col, linewidth=1, label=f"{name} (one draw)")
        ac = np.array([_acf(x, lags) for x in xs])
        vr = np.array([variance_ratios(x[:, None], qs) for x in xs])
        for ax, arr, xv in ((axes[1], ac, lags), (axes[2], vr, qs)):
            ax.plot(xv, arr.mean(0), "o-", color=col, markersize=3, label=f"{name}, mean of {len(xs)} draws")
            ax.fill_between(xv, np.percentile(arr, 5, 0), np.percentile(arr, 95, 0), color=col, alpha=0.15, linewidth=0)
        axes[3].plot(pd.Series(xs[0]).rolling(63).std().values[63:1000] * np.sqrt(252), color=col, linewidth=1, label=name)
    axes[0].set_xlabel("day"); axes[0].set_ylabel("cumulative residual (log)"); axes[0].legend(fontsize=7)
    axes[1].axhline(0, color=GREY, linewidth=0.6); axes[1].set_xlabel("lag (days)"); axes[1].set_ylabel("autocorrelation of daily moves")
    axes[2].axhline(1, color=GREY, linewidth=0.6); axes[2].set_xlabel("horizon q (days)"); axes[2].set_ylabel("variance ratio VR(q)")
    axes[2].legend(fontsize=6.5)
    axes[3].set_xlabel("day"); axes[3].set_ylabel("63 day volatility (annualised)"); axes[3].legend(fontsize=7)
    fig.suptitle("One synthetic series with planted OU and its nulls: the sign flip removes the reversion and keeps the "
                 "volatility; 21 day blocks keep most of a fast OU", x=0.01, ha="left", fontsize=10.5)
    return save(fig, "E0_nulls")


def e0_power():
    c = need(NAR / "power_curve.csv")
    c = c[(c.source == "synthetic") & (c.fit == "d1c_d2a")]
    p = need(NAR / "power_pca.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    lo, hi = wilson(c.pooled_detect_rate, c.sims)
    axes[0].errorbar(c.pi, c.pooled_detect_rate, yerr=[c.pooled_detect_rate - lo, hi - c.pooled_detect_rate], fmt="o-",
                     color=REAL, capsize=3, label="true residual, CRSP size (27 years, 370 stocks, 30 simulations)")
    axes[0].set_title("power_check.py", loc="left", fontsize=9)
    for (kind, res), col, ls in ((("constant", "true"), REAL, "-"), (("constant", "pca"), FOURTH, "-"),
                                 (("episodes", "true"), REAL, ":"), (("episodes", "pca"), FOURTH, ":")):
        g = p[(p.kind == kind) & (p.residual == res)]
        lo, hi = wilson(g.pooled_detect_rate, g.sims)
        axes[1].errorbar(g.pi + (0.008 if res == "pca" else 0), g.pooled_detect_rate,
                         yerr=[g.pooled_detect_rate - lo, hi - g.pooled_detect_rate], fmt="o" + ls, color=col, capsize=3,
                         label=f"{kind}, {'pipeline (PCA) residual' if res == 'pca' else 'true residual'}")
    axes[1].set_title("power_pca.py (10 years, 300 stocks, 10 simulations per level)", loc="left", fontsize=9)
    for ax in axes:
        ax.axhline(0.05, color=NULL, linestyle="--", linewidth=1, label="false alarm rate of the test (5%)")
        ax.set_xlabel("planted OU share in 20% of stocks")
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("share of simulations where the test\nsays real beats the null (90% interval)")
    fig.suptitle("Power: how often the pooled skill test detects planted OU, by strength", x=0.01, ha="left", fontsize=11)
    return save(fig, "E0_power")


def e0_power_regime():
    """Power against OU that switches on in stress (narrative/power_regime), against the constant case at the
    same time average share; unconditional and conditional (top 15% residual volatility days) pooled skill."""
    s = need(NAR / "power_regime" / "summary.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    titles = {"true": "true residual, CRSP size (6,791 days, 370 stocks)",
              "pca": "through the PCA pipeline (2,520 days, 300 stocks, 13 factors)"}
    series = (("switching", "pooled", REAL, "-", "switching: OU only in stress, all days"),
              ("switching", "pooled_cond", REAL, "--", "switching: high volatility days only"),
              ("constant", "pooled", FOURTH, "-", "constant OU, same time average share: all days"),
              ("constant", "pooled_cond", FOURTH, "--", "constant OU: high volatility days only"))
    for ax, arm in zip(axes, ("true", "pca")):
        g0 = s[(s.arm == arm) & (s.kind == "switching") & (s.pi_stress == 0)]
        for j, (kind, st, col, ls, lab) in enumerate(series):
            g = s[(s.arm == arm) & (s.kind == kind)]
            if kind == "constant":
                g = pd.concat([g0, g]).assign(kind="constant")     # the no OU case (GARCH) as the common start
            g = g.sort_values("avg_share")
            y = g[f"{st}_detect"]
            ax.errorbar(g.avg_share + (j - 1.5) * 0.0015, y, yerr=[y - g[f"{st}_lo90"], g[f"{st}_hi90"] - y], fmt="o" + ls,
                        color=col, capsize=3, label=lab, markersize=5)
        ax.axhline(0.05, color=NULL, linestyle=":", linewidth=1, label="nominal false alarm rate (5%)")
        ax.set_title(titles[arm], loc="left", fontsize=9)
        ax.set_xlabel("time average OU share in 20% of stocks (0.15 x share in stress)")
        top = ax.secondary_xaxis("top", functions=(lambda x: x / 0.15, lambda x: x * 0.15))
        top.set_xlabel("OU share in stress (switching)", fontsize=8, color=GREY)
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("share of simulations where the test\nsays real beats the null (90% interval)")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Power against reversion that switches on in stress (stress on 15% of days, GARCH variance)",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E0_power_regime")


def null_stats(pi=0.4, b=0.9) -> dict:
    """The numbers behind e0_nulls (same series and draws): lag one to three autocorrelation, VR(20),
    and how far each null's 63 day volatility path is from the planted series'."""
    from residual_reversion.reversion import variance_ratios
    u, nulls = null_versions(pi, b)
    lags = np.array([1, 2, 3])
    vol = pd.Series(u).rolling(63).std().values[63:]
    out = {"real_ac13": float(_acf(u, lags).mean()), "real_vr20": float(variance_ratios(u[:, None], [20])[0]),
           "theory_vr20": (1 - pi) + pi * (1 - b ** 20) / (20 * (1 - b))}
    for key, xs in zip(("flip", "boot"), nulls.values()):
        out[f"{key}_ac13"] = float(np.mean([_acf(x, lags).mean() for x in xs]))
        out[f"{key}_vr20"] = float(np.mean([variance_ratios(x[:, None], [20])[0] for x in xs]))
        out[f"{key}_vol_gap"] = float(np.mean([np.nanmax(np.abs(pd.Series(x).rolling(63).std().values[63:] - vol)) / vol.mean()
                                               for x in xs]))
    return out
