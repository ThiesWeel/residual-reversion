"""Figure of the CNN on residual spreads: results/narrative/evidence/E1_crsp.png (aggregates only). Claude, 30 Nov 2026.

Left: rank correlation of each model's prediction with the target on the test windows, real against each null
(CRSP, V1). Right: the CNN's real minus null difference, raw and given trend strength, for CRSP V1, CRSP V3 and
the Yahoo demo V1; 90% month bootstrap intervals.

  python narrative/cnn_crsp/figure.py
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cnnlib as cl  # noqa: E402
import figstyle as fs  # noqa: E402

COL = {"real": fs.REAL, "sign_flip": fs.NULL, "drift": fs.THIRD, "block": fs.FOURTH}
LAB = {"real": "real residual spreads", "sign_flip": "sign flip null", "drift": "drift preserving null",
       "block": "5 day block sign flip null"}


def main():
    import matplotlib.pyplot as plt
    fs.style()
    m = pd.read_csv(cl.RES / "crsp" / "metrics.csv")
    m = m[(m.variant == "v1") & (m.metric == "spearman")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    models = ["cnn", "baseline1", "baseline2"]
    names = {"cnn": "CNN", "baseline1": "Baseline 1\n(in-window gain)", "baseline2": "Baseline 2\n(4 features, linear)"}
    samples = [s for s in ("real", "sign_flip", "drift", "block") if s in set(m["sample"])]
    w = 0.8 / len(samples)
    for j, s in enumerate(samples):
        g = m[m["sample"] == s].set_index("model").loc[models]
        x = [i + (j - (len(samples) - 1) / 2) * w for i in range(len(models))]
        ax.errorbar(x, g.value, yerr=[g.value - g.lo90, g.hi90 - g.value], fmt="o", color=COL[s], capsize=3, label=LAB[s])
    ax.axhline(0, color=fs.TEXT2, linewidth=0.8)
    ax.set_xticks(range(len(models)), [names[k] for k in models])
    ax.set_ylabel("rank correlation with the OU gain\non days 107 to 126 (test, 90% interval)")
    ax.set_title("CRSP residual spreads, V1: every model, real against the nulls", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    ax = axes[1]
    rows = []
    for src, v, lab in (("crsp", "v1", "CRSP, V1"), ("crsp", "v3", "CRSP, V3"), ("demo", "v1", "Yahoo demo, V1")):
        f = cl.RES / src / "differences.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d = d[d.variant == v]
        for nl in ("sign_flip", "drift", "block"):
            for kind, name in (("", "raw"), ("_partial_trend", "given trend")):
                r = d[d.comparison == f"cnn_real_minus_{nl}{kind}"]
                if len(r):
                    rows.append({"case": lab, "null": nl, "kind": name, **r.iloc[0][["value", "lo90", "hi90"]].to_dict()})
    r = pd.DataFrame(rows)
    labels = []
    for i, (key, g) in enumerate(r.groupby(["case", "null"], sort=False)):
        labels.append(f"{key[0]}\nminus {LAB[key[1]].replace(' null', '')}")
        for k, (kind, mk) in enumerate((("raw", "o"), ("given trend", "s"))):
            q = g[g.kind == kind]
            if len(q):
                q = q.iloc[0]
                ax.errorbar(q.value, i + (k - 0.5) * 0.3, xerr=[[q.value - q.lo90], [q.hi90 - q.value]], fmt=mk,
                            color=COL[key[1]], mfc="white" if kind == "given trend" else COL[key[1]], capsize=3,
                            label=("raw" if kind == "raw" else "given trend strength") if i == 0 else None)
    ax.axvline(0, color=fs.TEXT2, linewidth=0.8)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("CNN rank correlation, real minus null (90% interval)")
    ax.set_title("The rule's conditions 2 and 3: above 0 means real beats the null", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("The out-of-sample CNN on residual spreads (test stocks, 2019 to 2025)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    out = cl.ROOT / "results" / "narrative" / "evidence" / "E1_crsp.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
