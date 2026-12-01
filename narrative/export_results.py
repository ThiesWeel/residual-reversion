"""Export the aggregates of the phase 2 and phase 3 runs to results/narrative/.

Written by Claude. Only aggregate tables leave outputs/: statistics pooled over stocks per period,
model scores, counts and means. No per stock rows, nothing from which a CRSP return could be
rebuilt. The sources are listed in results/narrative/MANIFEST.csv.

  skill_diagnostics_<fit>.csv   environment/e8 (Claude): OU skill real against the sign flip null
  env_models_<tag>.csv, env_univariate_<tag>.csv, env_meta_<tag>.csv
                                environment/e2 and e6 (Claude, on your idea): the operating conditions check
  env_episodes_summary.csv      episodes per tag and period: count, share failing, median length
  dependence_methods_detrended.csv, dependence_methods_summary.csv, dependence_pairs_summary.csv
                                narrative/run_dependence_detrended.py
  power_curve.csv, power_curve.png
                                narrative/power_check.py
  python narrative/export_results.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from residual_reversion.config import OUT_DIR

OUT = HERE.parent / "results" / "narrative"
ENV = OUT_DIR / "environment"
NAR = OUT_DIR / "narrative"
FITS = ("", "_d1c_d2a", "_d1c_d2b", "_d1a_d2a")
TAGS = [f"pca18{n}{f}" for f in ("", "_d1c_d2a", "_d1c_d2b") for n in ("", "_null")]
PERIODS = [("1999-2006", "2006-12-31"), ("2007-2014", "2014-12-31"), ("2015-2018", "2018-12-31"), ("2019-2025", "2099-12-31")]
manifest = []


def period(dates: pd.Series) -> np.ndarray:
    return np.select([dates <= pd.Timestamp(e) for _, e in PERIODS], [p for p, _ in PERIODS], "")


def copy(src: Path, name: str, what: str):
    if not src.exists():
        print(f"missing: {src}")
        return
    shutil.copy2(src, OUT / name)
    manifest.append({"file": name, "source": src.relative_to(OUT_DIR.parent).as_posix(), "what": what})


def environment():
    for f in FITS:
        copy(ENV / f"skill_diagnostics_pca18{f}.csv", f"skill_diagnostics{f or '_none'}.csv",
             "e8: pooled skill by period, persistence, median skill, share positive; real and null (one flip)")
    for t in TAGS:
        for kind, what in (("models", "e6: nested models, validation AUC and log loss gain"),
                           ("univariate", "e6: univariate AUC of each |z|"), ("meta", "e2: threshold, counts")):
            copy(ENV / f"{kind}_{t}.csv", f"env_{kind}_{t}.csv", what)
    rows = []
    for t in TAGS:
        p = ENV / f"episodes_{t}.parquet"
        if not p.exists():
            continue
        e = pd.read_parquet(p, columns=["start", "length", "failed"])
        e["period"] = period(e.start)
        for per, g in [("all", e)] + list(e.groupby("period")):
            rows.append({"tag": t, "period": per, "episodes": len(g), "share_failed": g.failed.mean(),
                         "median_length": g.length.median(), "mean_length": g.length.mean()})
    pd.DataFrame(rows).to_csv(OUT / "env_episodes_summary.csv", index=False)
    manifest.append({"file": "env_episodes_summary.csv", "source": "outputs/crsp/environment/episodes_*.parquet",
                     "what": "episodes per tag and period (counted, no per stock rows)"})


def dependence():
    m = NAR / "dependence_methods_detrended.csv"
    if not m.exists():
        print(f"missing: {m}")
        return
    copy(m, "dependence_methods_detrended.csv", "per month, W, method and fit: cross section aggregates")
    d = pd.read_csv(m, parse_dates=["date"])
    d["period"] = period(d.date)
    cols = ["share_admissible", "median_half_life", "ou_beats_rw", "ou_rel_mse", "ou_beats_rw_admissible",
            "signal_pnl_mean", "signal_hit", "median_abs_trend"]
    s = pd.concat([d.assign(period="all"), d]).groupby(["W", "fit", "method", "period"])[cols].mean()
    s["months"] = pd.concat([d.assign(period="all"), d]).groupby(["W", "fit", "method", "period"]).size()
    s.reset_index().to_csv(OUT / "dependence_methods_summary.csv", index=False)
    manifest.append({"file": "dependence_methods_summary.csv", "source": "outputs/crsp/narrative/dependence_methods_detrended.csv",
                     "what": "means over months by W, fit, method and period"})
    p = pd.read_csv(NAR / "dependence_pairs_detrended.csv", parse_dates=["date"])
    monthly = (p.assign(kind=np.where(p.fit == "d1c", "between methods, detrended", "same method, with and without detrending"))
                .groupby(["date", "W", "kind"])[["rank_corr_b", "signal_same"]].median().reset_index())
    monthly.to_csv(OUT / "dependence_agreement_monthly.csv", index=False)
    manifest.append({"file": "dependence_agreement_monthly.csv", "source": "outputs/crsp/narrative/dependence_pairs_detrended.csv",
                     "what": "per month: median agreement over method pairs, between methods and with against without detrending"})
    p["period"] = period(p.date)
    cols = ["rank_corr_b", "jaccard_admissible", "signal_same", "signal_opposite"]
    both = pd.concat([p.assign(period="all"), p])
    s = both.groupby(["W", "fit", "a", "b", "period"])[cols].mean()
    s["months"] = both.groupby(["W", "fit", "a", "b", "period"]).size()
    s.reset_index().to_csv(OUT / "dependence_pairs_summary.csv", index=False)
    manifest.append({"file": "dependence_pairs_summary.csv", "source": "outputs/crsp/narrative/dependence_pairs_detrended.csv",
                     "what": "agreement between residualizations (and with and without detrending), means over months"})


def power():
    sims = sorted(NAR.glob("power_summary_*.csv"))
    crsp = sorted(NAR.glob("power_crsp_*.csv"))
    if not crsp:
        print("missing: power runs")
        return
    rows = [pd.read_csv(f).assign(source="synthetic") for f in sims]
    c = pd.concat([pd.read_csv(f) for f in crsp], ignore_index=True)
    keep = ["fit", "W", "H", "L", "flips", "stock_days", "T", "N", "mean_eligible_per_day"]
    for s in ("pooled", "persistence", "median_skill", "share_pos"):
        keep += [f"{s}_{k}" for k in ("real", "null_mean", "null_sd", "excess", "z", "p")]
    rows.append(c[[k for k in keep if k in c]].assign(source="crsp"))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "power_curve.csv", index=False)
    manifest.append({"file": "power_curve.csv", "source": "outputs/crsp/narrative/power_summary_*.csv, power_crsp_*.csv",
                     "what": "detection rate per planted strength (synthetic) and the same test on CRSP"})
    if sims:
        power_figure(out, OUT / "power_curve.png")


def power_figure(t: pd.DataFrame, path: Path):
    import figstyle
    import matplotlib.pyplot as plt
    figstyle.style()
    syn, crsp = t[t.source == "synthetic"], t[t.source == "crsp"]
    names = {"d1c_d2a": ("detrended, trend not carried (D2 a)", figstyle.REAL),
             "d1c_d2b": ("detrended, trend carried (D2 b)", figstyle.FOURTH),
             "none": ("no detrending", figstyle.THIRD)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, s, title in zip(axes, ("pooled", "persistence"), ("Pooled skill", "Persistence of a stock's skill")):
        for fit, (label, color) in names.items():
            g = syn[(syn.fit == fit) & (syn.W == 60)].sort_values("pi")
            if g.empty:
                continue
            ax.plot(g["pooled_z_mean"], g[f"{s}_detect_rate"], "-o", color=color, label=label)
            cz = crsp[(crsp.fit == fit) & (crsp.W == 60)]["pooled_z"]
            if len(cz):
                ax.axvline(cz.iloc[0], color=color, linewidth=1.2, linestyle="--")
        ax.axhline(0.05, color=figstyle.TEXT2, linewidth=0.8, linestyle=":")
        ax.set_title(title)
        ax.set_xlabel("planted strength: pooled skill excess over the null (z)")
    axes[0].set_ylabel("detection probability (sign flip test, 5%)")
    axes[0].text(0.02, 0.07, "false positive rate", color=figstyle.TEXT2, fontsize=8, transform=axes[0].get_yaxis_transform())
    axes[1].legend(loc="upper center", fontsize=8)
    fig.suptitle("Power check: synthetic markets with planted OU (points) and CRSP (dashed lines), W = 60, H = 5",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


WRITERS = {   # files written directly to results/narrative/ by other scripts (all aggregates)
    "pairs_reversal_check": "narrative/pairs_reversal_check.py", "poc_beyond": "narrative/poc_beyond_window.py",
    "poc_label_invariance": "narrative/poc_label_invariance.py", "poc_label_null": "narrative/poc_label_null.py",
    "poc_positive_control": "narrative/poc_positive_control.py", "poc_honest_label": "narrative/poc_honest_label.py",
    "trend_": "narrative/trend_analysis.py", "resid_": "narrative/residualization_consistency.py",
}


def other_files():
    for f in sorted(OUT.glob("*.*")):
        for prefix, script in WRITERS.items():
            if f.name.startswith(prefix):
                manifest.append({"file": f.name, "source": script, "what": "written by the script (see its docstring)"})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    environment()
    dependence()
    power()
    other_files()
    old = OUT / "MANIFEST.csv"
    prev = pd.read_csv(old) if old.exists() else pd.DataFrame()
    pd.concat([prev, pd.DataFrame(manifest)]).drop_duplicates("file", keep="last").to_csv(old, index=False)
    print(pd.DataFrame(manifest)[["file"]].to_string(index=False))


if __name__ == "__main__":
    main()
