"""Build results/: the aggregate tables and figures the README quotes.

Everything here is read from OUT_DIR, which the run_* scripts fill. Only aggregate
statistics are copied (no per-stock rows), so results/ can be published; the CRSP data
and the per-stock intermediate files stay in OUT_DIR, which is not versioned.
"""
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import OUT_DIR, RESULTS_DIR
from .plotting import AXIS, INK2, MUTED, SERIES, label_end, use_style, zero_line

TABLES = {
    # file in OUT_DIR                     written by
    "k_choice.csv": "by hand, from run_choose_residualization.py",
    "reversion_replication.csv": "run_reversion_replication.py",
    "reversal_summary.csv": "run_reversal_test.py",
    "ceiling.csv": "run_ceiling.py",
    "baselines.csv": "run_baselines.py",
    "tcn.csv": "run_tcn.py",
    "reliability_params.csv": "run_reliability.py",
    "reliability_models.csv": "run_reliability.py",
    "reliability_turnover_variants.csv": "run_reliability.py",
    "reliability_trading.csv": "run_reliability.py",
    "placebo.csv": "run_placebo.py",
    "residualization_scores.csv": "run_choose_residualization.py",
    "dependence_methods.csv": "run_residualization_dependence.py",
    "dependence_pairs.csv": "run_residualization_dependence.py",
    "dependence_vr.csv": "run_residualization_dependence.py",
    "dependence_spectrum.csv": "run_residualization_dependence.py",
    "onatski_dynamic.csv": "run_onatski_dynamic.py",
    "onatski_dynamic_methods.csv": "run_onatski_dynamic.py",
}
REVERSAL_RUN = "one group | PCA residual k=18 | stop-win 5%"


def vr_excess(rep: pd.DataFrame, returns: str = "vol-standardized") -> pd.DataFrame:
    """Variance ratio of each panel's shuffle null minus the panel's own, by horizon q."""
    m = rep[rep.returns == returns].groupby(["panel", "q"]).VR.mean().unstack("panel")
    return pd.DataFrame({p: m[f"{p} null"] - m[p] for p in ("daily", "balanced")})


def fig_vr_excess(path):
    ex = vr_excess(pd.read_csv(OUT_DIR / "reversion_replication.csv"))
    fig, ax = plt.subplots(figsize=(7, 4))
    names = {"daily": "Point-in-time top 25%", "balanced": "Balanced 659 survivors"}
    for color, (col, name) in zip(SERIES, names.items()):
        ax.plot(ex.index, ex[col], color=color, marker="o", label=name)
        label_end(ax, ex.index[-1], ex[col].iloc[-1], name)
    zero_line(ax)
    ax.set_xlim(0, 80)
    ax.set_xlabel("horizon q (trading days)")
    ax.set_ylabel("VR(q) excess over shuffle null")
    ax.set_title("Residual reversion builds for 5 to 20 days, then stops")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_reversal(path):
    bt = pd.read_parquet(OUT_DIR / "reversal_daily.parquet").loc[REVERSAL_RUN]
    fig, ax = plt.subplots(figsize=(7, 4))
    for color, (col, name) in zip(SERIES, {"gross": "before costs", "net": "after 5 bp per trade"}.items()):
        cum = np.log1p(bt[col]).cumsum()
        ax.plot(cum.index, cum.values, color=color, lw=1.5, label=name)
    zero_line(ax)
    ax.axvline(pd.Timestamp("2015-01-01"), color=AXIS, lw=1, ls="--")
    ax.annotate("validation and test start (2015)", (pd.Timestamp("2015-03-01"), 1.0), fontsize=8, color=MUTED)
    ax.set_ylabel("cumulative log return")
    ax.set_title("Residual reversal book: the edge shrinks and costs absorb it")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_reliability(path):
    st = pd.read_parquet(OUT_DIR / "reliability_states.parquet").loc["market"]
    t = st.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, st.L, color=MUTED, lw=0.8, label="monthly label L")
    ax.fill_between(t, st.filt - st.filt_sd, st.filt + st.filt_sd, color=SERIES[0], alpha=0.18, lw=0)
    ax.plot(t, st.filt, color=SERIES[0], lw=2, label="filtered state, ±1 sd")
    zero_line(ax)
    ax.set_ylabel("market reversal strength")
    ax.set_title("Monthly market reversal strength and its Kalman state")
    ax.set_ylim(-0.075, 0.07)
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def breakeven_costs(summary: pd.DataFrame) -> pd.DataFrame:
    """Cost per unit of turnover (bp) at which the net return of a reversal run is zero, by period.

    Net = gross - turnover * cost, so break-even cost = gross annual return / annual turnover.
    """
    g = summary[summary.costs == "0 bp"].copy()
    g["breakeven_bp"] = g.ann_return / g.turnover_per_year * 1e4
    return g[["grouping", "signal", "stop_win", "period", "ann_return", "turnover_per_year", "breakeven_bp"]] \
        .rename(columns={"ann_return": "gross_ann_return"}).reset_index(drop=True)


def fig_ceiling_vs_achieved(path):
    """The ceiling at each level next to what the models reach on the test split (2019 to 2025)."""
    c = pd.read_csv(OUT_DIR / "ceiling.csv").query("label == 'reversal strength'").set_index("level")
    b = pd.read_csv(OUT_DIR / "baselines.csv").query("split == 'test'").set_index(["level", "model"])
    t = pd.read_csv(OUT_DIR / "tcn.csv").set_index("split").loc["test"]
    levels = ["market", "cluster", "stock"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(levels))
    ax.bar(x, [c.loc[lv, "R2_max"] for lv in levels], width=0.6, color=SERIES[0], alpha=0.25,
           label="ceiling $R^2_{max}$ (95% interval)")
    ax.errorbar(x + 0.22, [c.loc[lv, "R2_max"] for lv in levels],
                yerr=[[c.loc[lv, "R2_max"] - c.loc[lv, "R2_max_lo"] for lv in levels],
                      [c.loc[lv, "R2_max_hi"] - c.loc[lv, "R2_max"] for lv in levels]],
                fmt="none", ecolor=SERIES[0], elinewidth=1.5, capsize=4)
    models = [("ridge", "ridge", SERIES[1], -0.18), ("lgbm", "LightGBM", SERIES[2], -0.04)]
    for key, name, color, dx in models:
        lv = [l for l in levels if (l, key) in b.index]
        xs = np.array([levels.index(l) for l in lv]) + dx
        r = np.array([b.loc[(l, key), "r2"] for l in lv])
        lo = np.array([b.loc[(l, key), "r2_lo"] for l in lv])
        hi = np.array([b.loc[(l, key), "r2_hi"] for l in lv])
        ax.errorbar(xs, r, yerr=[r - lo, hi - r], fmt="o", color=color, ms=7, elinewidth=1.5, capsize=3,
                    label=f"{name}, test $R^2$")
    ax.errorbar([0.10], [t.r2_tcn], yerr=[[t.r2_tcn - t.r2_tcn_lo], [t.r2_tcn_hi - t.r2_tcn]], fmt="o",
                color=SERIES[3], ms=7, elinewidth=1.5, capsize=3, label="TCN, test $R^2$")
    ax.annotate("not modelled:\ninterval\nincludes zero", (1.93, 0.02), ha="center", fontsize=8, color=MUTED)
    zero_line(ax)
    ax.set_xticks(x, levels)
    ax.set_ylabel("$R^2$ for next month's reversal strength")
    ax.set_title("The ceiling is low, and models reach only part of it")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_results():
    RESULTS_DIR.mkdir(exist_ok=True)
    missing = [f for f in TABLES if not (OUT_DIR / f).exists()]
    for f in TABLES:
        if f not in missing:
            shutil.copy2(OUT_DIR / f, RESULTS_DIR / f)
    pd.DataFrame([{"file": f, "written_by": w, "present": f not in missing} for f, w in TABLES.items()]) \
        .to_csv(RESULTS_DIR / "manifest.csv", index=False)
    use_style()
    fig_vr_excess(RESULTS_DIR / "vr_excess.png")
    fig_reversal(RESULTS_DIR / "reversal_cumulative.png")
    fig_reliability(RESULTS_DIR / "reliability_state.png")
    fig_ceiling_vs_achieved(RESULTS_DIR / "ceiling_vs_achieved.png")
    if (OUT_DIR / "reversal_summary.csv").exists():
        breakeven_costs(pd.read_csv(OUT_DIR / "reversal_summary.csv")).to_csv(RESULTS_DIR / "breakeven.csv", index=False)
    return missing
