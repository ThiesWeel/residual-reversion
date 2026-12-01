"""Target 2 (DESIGN.md, "Target 2"), step 2: evaluate the CRSP trainings. Claude, 1 December 2026.

  python narrative/cnn_crsp/report_t2.py
Reads outputs/narrative/cnn_crsp/v2/t2_pred_{real,sign_flip}.parquet (private). Writes aggregates only:
results/narrative/cnn_crsp/v2/t2_metrics.csv, t2_differences.csv, t2_verdict.csv, and the figure
results/narrative/evidence/E1_cnn_target2.png. Intervals: 90%, 2,000 bootstrap resamples of the calendar months of the
test windows' first scored day (seed 0), real and null drawn with the same months.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cnn2lib as c2  # noqa: E402
import report2 as r2  # noqa: E402  (spearman, partial, ci)

B, SEED = 2000, 0
FIG = HERE.parents[1] / "results" / "narrative" / "evidence" / "E1_cnn_target2.png"
PRED = {"cnn": "CNN (volatility aware)", "closure": "closure baseline", "baseline2_linear": "four window features"}


def metrics(p: dict) -> dict:
    y = p["target"]
    Z = np.column_stack([p["tabs"], np.nan_to_num(p["drift_sd"])])
    out = {f"{k}_spearman": r2.spearman(p[k], y) for k in PRED}
    out["cnn_partial_trend"] = r2.partial(p["cnn"], y, Z)
    out["closure_partial_trend"] = r2.partial(p["closure"], y, Z)
    out["mean_y"], out["share_y_pos"] = float(y.mean()), float((y > 0).mean())
    return out


def main():
    cols = ["target", "cnn", "closure", "baseline2_linear", "tabs", "drift_sd"]
    S = {}
    for s in ("real", "sign_flip"):
        p = pd.read_parquet(c2.PRIVATE / f"t2_pred_{s}.parquet")
        S[s] = {**{c: p[c].to_numpy(float) for c in cols},
                "month": pd.to_datetime(p.dscore).dt.to_period("M").astype(str).to_numpy(),
                "stocks": p.sid.nunique()}
    point = {s: metrics(S[s]) for s in S}
    months = sorted(set(S["real"]["month"]) | set(S["sign_flip"]["month"]))
    idx = {s: {m: np.flatnonzero(S[s]["month"] == m) for m in months} for s in S}
    rng = np.random.default_rng(SEED)
    boot = {s: [] for s in S}
    for _ in range(B):
        draw = rng.choice(months, len(months))
        for s in S:
            i = np.concatenate([idx[s][m] for m in draw])
            boot[s].append(metrics({c: S[s][c][i] for c in cols}))
    boot = {s: pd.DataFrame(v) for s, v in boot.items()}
    met = []
    for s in S:
        for k, v in point[s].items():
            lo, hi = r2.ci(boot[s][k])
            met.append({"sample": s, "metric": k, "value": v, "lo90": lo, "hi90": hi,
                        "test_windows": len(S[s]["target"]), "test_stocks": S[s]["stocks"], "months": len(set(S[s]["month"]))})
    diff = []

    def add(name, sa, ka, sb, kb):
        d = boot[sa][ka].values - boot[sb][kb].values
        lo, hi = r2.ci(d)
        diff.append({"comparison": name, "value": point[sa][ka] - point[sb][kb], "lo90": lo, "hi90": hi})

    add("cnn real minus null (spearman)", "real", "cnn_spearman", "sign_flip", "cnn_spearman")
    add("cnn real minus null (partial given trend)", "real", "cnn_partial_trend", "sign_flip", "cnn_partial_trend")
    add("cnn minus closure, real (spearman)", "real", "cnn_spearman", "real", "closure_spearman")
    add("cnn minus closure, null (spearman)", "sign_flip", "cnn_spearman", "sign_flip", "closure_spearman")
    add("cnn minus four features, real (spearman)", "real", "cnn_spearman", "real", "baseline2_linear_spearman")
    add("cnn minus four features, null (spearman)", "sign_flip", "cnn_spearman", "sign_flip", "baseline2_linear_spearman")
    add("closure real minus null (spearman)", "real", "closure_spearman", "sign_flip", "closure_spearman")
    add("closure real minus null (partial given trend)", "real", "closure_partial_trend", "sign_flip", "closure_partial_trend")
    add("four features real minus null (spearman)", "real", "baseline2_linear_spearman", "sign_flip", "baseline2_linear_spearman")
    D = pd.DataFrame(diff).set_index("comparison")
    v = {"beats_closure": D.loc["cnn minus closure, real (spearman)", "lo90"] > 0,
         "beats_four_features": D.loc["cnn minus four features, real (spearman)", "lo90"] > 0,
         "beats_null": D.loc["cnn real minus null (spearman)", "lo90"] > 0,
         "beats_null_given_trend": D.loc["cnn real minus null (partial given trend)", "lo90"] > 0}
    v["counts"] = all(v.values())
    c2.RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(met).to_csv(c2.RES / "t2_metrics.csv", index=False)
    D.reset_index().to_csv(c2.RES / "t2_differences.csv", index=False)
    pd.DataFrame([v]).to_csv(c2.RES / "t2_verdict.csv", index=False)
    figure(pd.DataFrame(met), D)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(met).round(4).to_string(index=False))
    print(D.round(4).to_string())
    print(v)


def figure(met: pd.DataFrame, D: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#1f2328", "#59636e", "#d8dee4"
    col = {"real": "#2a6fdb", "sign_flip": "#d9822b"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    names = list(PRED)
    for k, (s, lab) in enumerate((("real", "real CRSP"), ("sign_flip", "sign flip null"))):
        for i, n in enumerate(names):
            r = met[(met["sample"] == s) & (met.metric == f"{n}_spearman")].iloc[0]
            x = i + (k - 0.5) * 0.28
            a1.plot([x, x], [r.lo90, r.hi90], color=col[s], lw=2, solid_capstyle="round")
            a1.plot(x, r.value, "o", ms=8, color=col[s], mec="white", mew=1.5, label=lab if i == 0 else None)
    a1.set_xticks(range(len(names)), [PRED[n] for n in names], fontsize=9, color=ink)
    a1.set_ylabel("rank correlation with the target", color=muted)
    a1.set_title("Test windows (from 2019)", loc="left", fontsize=11, color=ink)
    a1.legend(frameon=False, fontsize=9, loc="lower left")
    rows = ["cnn real minus null (spearman)", "cnn real minus null (partial given trend)", "cnn minus closure, real (spearman)",
            "cnn minus closure, null (spearman)", "cnn minus four features, real (spearman)", "closure real minus null (spearman)"]
    labels = ["CNN: real minus null", "CNN: real minus null, given trend", "CNN minus closure, real",
              "CNN minus closure, null", "CNN minus four features, real", "closure: real minus null"]
    for j, (r, lab) in enumerate(zip(rows, labels)):
        d = D.loc[r]
        y = len(rows) - 1 - j
        a2.plot([d.lo90, d.hi90], [y, y], color=ink, lw=2, solid_capstyle="round")
        a2.plot(d.value, y, "o", ms=8, color=ink, mec="white", mew=1.5)
    a2.axvline(0, color=muted, lw=1)
    a2.set_yticks(range(len(rows)), labels[::-1], fontsize=9, color=ink)
    a2.set_xlabel("difference in rank correlation (90% interval, months bootstrap)", color=muted)
    a2.set_title("Differences", loc="left", fontsize=11, color=ink)
    for a in (a1, a2):
        a.grid(color=grid, lw=0.8)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(grid)
        a.tick_params(colors=muted)
    fig.suptitle("CNN on CRSP residual spreads, target 2 (closure over 10 days)", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
