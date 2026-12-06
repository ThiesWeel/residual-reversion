"""Summaries, the decision rule and the figure of the assessment runs (DESIGN.md). 4 December 2026.

  python narrative/cnn_assess/report.py
Reads results/narrative/cnn_assess/cv_*.json and the private test period predictions; writes (aggregates only)
results/narrative/cnn_assess/cv_summary.csv, verdict.csv, test_summary.csv and results/narrative/evidence/E8_assess_ou.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT / "narrative"), str(ROOT)]
from report2 import ci, spearman  # noqa: E402

PRIV = ROOT / "outputs" / "narrative" / "cnn_assess"
RES = ROOT / "results" / "narrative" / "cnn_assess"
FIG = ROOT / "results" / "narrative" / "evidence" / "E8_assess_ou.png"
ARCHS, SETS = ("cnn", "tcn"), ("base", "A", "B", "C", "all")
LABEL = {"base": "base", "A": "+ outside", "B": "+ residualization", "C": "+ OU fit", "all": "all"}
T90_4, B_DRAWS = 2.1318, 2000


def summ(x):
    x = np.asarray(x, float)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - T90_4 * se, m + T90_4 * se


def load_cv():
    out = {}
    for a in ARCHS:
        for s in SETS:
            f = RES / f"cv_{a}_{s}.json"
            if f.exists():
                r = json.loads(f.read_text())
                if len(r["folds"]) == 5:
                    out[(a, s)] = pd.DataFrame(r["folds"])
    return out


def cv_table(cv):
    rows = []
    for (a, s), F in cv.items():
        rmn = F["real_rho"] - F["sign_flip_rho"]
        q = {"arch": a, "set": s}
        for name, v in (("real_rho", F["real_rho"]), ("null_rho", F["sign_flip_rho"]), ("real_minus_null", rmn),
                        ("real_minus_null_given_trend", F["real_rho_given_trend"] - F["sign_flip_rho_given_trend"]),
                        ("linear_c_real_minus_null", F["real_linear_c_rho"] - F["sign_flip_linear_c_rho"])):
            q[name], q[name + "_lo90"], q[name + "_hi90"] = summ(v)
        if s != "base" and (a, "base") in cv:
            B = cv[(a, "base")]
            d = rmn - (B["real_rho"] - B["sign_flip_rho"])
            q["minus_base"], q["minus_base_lo90"], q["minus_base_hi90"] = summ(d)
        rows.append(q)
    return pd.DataFrame(rows)


def verdict(T):
    rows = []
    for a in ARCHS:
        r = T[(T.arch == a) & (T.set == "all")]
        if not len(r):
            continue
        r = r.iloc[0]
        finds, adds = bool(r["real_minus_null_lo90"] > 0), bool(r.get("minus_base_lo90", np.nan) > 0)
        rows.append({"arch": a, "finds_something": finds, "signals_add_it": adds, "counts": finds and adds})
    return pd.DataFrame(rows)


def test_table():
    rows = []
    for a in ARCHS:
        P = {}
        for s in ("base", "all"):
            for smp in ("real", "sign_flip"):
                f = PRIV / f"test_{a}_{s}_{smp}.npz"
                if f.exists():
                    P[(s, smp)] = dict(np.load(f, allow_pickle=True))
        if len(P) < 4:
            continue
        month = {smp: pd.to_datetime(P[("base", smp)]["dscore"]).to_period("M").astype(str).to_numpy()
                 for smp in ("real", "sign_flip")}
        months = sorted(set(month["real"]) | set(month["sign_flip"]))
        idx = {smp: {m: np.flatnonzero(month[smp] == m) for m in months} for smp in month}

        def stats(i):
            o = {}
            for smp in ("real", "sign_flip"):
                j = np.concatenate([idx[smp][m] for m in i])
                for s in ("base", "all"):
                    o[(s, smp)] = spearman(P[(s, smp)]["pred"][j], P[(s, smp)]["a"][j])
                o[("linear_c", smp)] = spearman(P[("base", smp)]["linear_c"][j], P[("base", smp)]["a"][j])
            return o

        point = stats(months)
        rng = np.random.default_rng(0)
        boot = [stats(rng.choice(months, len(months))) for _ in range(B_DRAWS)]
        bt = lambda f: ci([f(b) for b in boot])
        for s in ("base", "all", "linear_c"):
            rows.append({"arch": a, "set": s, "real_rho": point[(s, "real")], "null_rho": point[(s, "sign_flip")],
                         "real_minus_null": point[(s, "real")] - point[(s, "sign_flip")],
                         **dict(zip(("real_minus_null_lo90", "real_minus_null_hi90"),
                                    bt(lambda b: b[(s, "real")] - b[(s, "sign_flip")])))})
        dd = lambda b: (b[("all", "real")] - b[("all", "sign_flip")]) - (b[("base", "real")] - b[("base", "sign_flip")])
        rows.append({"arch": a, "set": "all_minus_base", "real_minus_null": dd(point),
                     **dict(zip(("real_minus_null_lo90", "real_minus_null_hi90"), bt(dd)))})
    return pd.DataFrame(rows)


def figure(T):
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, a in zip(axes, ARCHS):
        sub = T[T.arch == a].set_index("set")
        ys = [s for s in SETS if s in sub.index]
        for k, s in enumerate(ys):
            r = sub.loc[s]
            ax.plot([r["real_minus_null_lo90"], r["real_minus_null_hi90"]], [k, k], color=figstyle.TEXT2, lw=2)
            ax.plot(r["real_minus_null"], k, "o", color=figstyle.REAL, ms=8)
        ax.axvline(0, color=figstyle.TEXT2, lw=0.9, ls="--")
        ax.set_yticks(range(len(ys)), [LABEL[s] for s in ys])
        ax.invert_yaxis()
        ax.set_title(a.upper())
        ax.set_xlabel("real minus null rank correlation with OU's error")
    fig.suptitle("Do the networks judge OU's error better on real data than on the null? (5 folds, 90% intervals)")
    fig.text(0.01, 0.01, "CRSP, development data to 2018; sign flip null (narrative/cnn_assess/DESIGN.md).",
             color=figstyle.TEXT2, fontsize=8)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG, dpi=150)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    cv = load_cv()
    T = cv_table(cv)
    T.to_csv(RES / "cv_summary.csv", index=False)
    V = verdict(T)
    V.to_csv(RES / "verdict.csv", index=False)
    pd.set_option("display.width", 200)
    cols = ["arch", "set", "real_rho", "null_rho", "real_minus_null", "real_minus_null_lo90", "real_minus_null_hi90",
            "minus_base", "minus_base_lo90", "minus_base_hi90"]
    print(T[[c for c in cols if c in T]].round(4).to_string(index=False))
    print(V.to_string(index=False))
    X = test_table()
    if len(X):
        X.to_csv(RES / "test_summary.csv", index=False)
        print(X.round(4).to_string(index=False))
    if len(T):
        figure(T)


if __name__ == "__main__":
    main()
