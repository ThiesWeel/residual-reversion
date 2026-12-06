"""Summaries, the decision rules and the figure of the follow up (DESIGN.md, "Follow up"). 5 December 2026.

  python narrative/cnn_assess/report_more.py
Reads results/narrative/cnn_assess/cv_*.json, the private test period predictions and more_<SAMPLE>.npz; writes
(aggregates only) results/narrative/cnn_assess/more_cv_summary.csv, more_verdict.csv, more_test_summary.csv,
check_reading.csv and results/narrative/evidence/E9_assess_more.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT / "narrative"), str(ROOT)]
from report import summ  # noqa: E402
from report2 import ci, spearman  # noqa: E402

PRIV = ROOT / "outputs" / "narrative" / "cnn_assess"
RES = ROOT / "results" / "narrative" / "cnn_assess"
FIG = ROOT / "results" / "narrative" / "evidence" / "E9_assess_more.png"
ARCHS, SAMPLES, B_DRAWS = ("cnn", "tcn"), ("real", "sign_flip"), 2000
ROWS = [("a", "base"), ("a", "all"), ("a", "D"), ("a", "allD"), ("a", "allE"), ("a_roll", "base"), ("a_roll", "all")]
SUF = {"a": "", "a_roll": "_roll"}
LABEL = {("a", "all"): "all (R3)", ("a", "D"): "base + track record", ("a", "allD"): "all + track record",
         ("a_roll", "base"): "rolling target, base", ("a_roll", "all"): "rolling target, all",
         ("a", "allE"): "all + industry and beta"}


def load_cv():
    out = {}
    for a in ARCHS:
        for t, s in ROWS:
            f = RES / f"cv_{a}_{s}{SUF[t]}.json"
            if f.exists():
                r = json.loads(f.read_text())
                if len(r["folds"]) == 5:
                    out[(a, t, s)] = pd.DataFrame(r["folds"])
    return out


def cv_table(cv):
    rmn = lambda F: F["real_rho"] - F["sign_flip_rho"]
    rows = []
    for (a, t, s), F in cv.items():
        q = {"arch": a, "target": t, "set": s}
        for name, v in (("real_rho", F["real_rho"]), ("null_rho", F["sign_flip_rho"]), ("real_minus_null", rmn(F)),
                        ("real_minus_null_given_trend", F["real_rho_given_trend"] - F["sign_flip_rho_given_trend"]),
                        ("linear_c_real_minus_null", F["real_linear_c_rho"] - F["sign_flip_linear_c_rho"])):
            q[name], q[name + "_lo90"], q[name + "_hi90"] = summ(v)
        for ref in ("base", "all"):
            if s not in ("base", ref) and (a, t, ref) in cv and not (ref == "all" and s == "D"):
                q[f"minus_{ref}"], q[f"minus_{ref}_lo90"], q[f"minus_{ref}_hi90"] = summ(rmn(F) - rmn(cv[(a, t, ref)]))
        rows.append(q)
    return pd.DataFrame(rows)


def verdict(T):
    rows = []
    for a in ARCHS:
        for part, t, s, ref in (("1 track record", "a", "allD", "minus_all"), ("2 rolling target", "a_roll", "all", "minus_base"),
                                ("4 industry and beta", "a", "allE", "minus_all")):
            r = T[(T.arch == a) & (T.target == t) & (T.set == s)]
            if not len(r) or ref + "_lo90" not in r:
                continue
            r = r.iloc[0]
            finds, adds = bool(r["real_minus_null_lo90"] > 0), bool(r[ref + "_lo90"] > 0)
            rows.append({"part": part, "arch": a, "finds_something": finds, "signals_add_it": adds,
                         "counts": finds and adds})
    return pd.DataFrame(rows)


def months_of(P, key):
    return {smp: pd.to_datetime(P[(key, smp)]["dscore"]).to_period("M").astype(str).to_numpy() for smp in SAMPLES}


def test_pair(a, t, s_new, s_ref):
    """Test period rank correlations of two sets with one target, and their real minus null difference, with a
    2,000 draw bootstrap over months."""
    P = {}
    for s, tt in ((s_new, t), (s_ref, t)):
        for smp in SAMPLES:
            f = PRIV / f"test_{a}_{s}_{smp}{SUF[tt]}.npz"
            if not f.exists():
                return []
            P[(s, smp)] = dict(np.load(f, allow_pickle=True))
    month = months_of(P, s_new)
    months = sorted(set(month["real"]) | set(month["sign_flip"]))
    idx = {smp: {m: np.flatnonzero(month[smp] == m) for m in months} for smp in SAMPLES}

    def stats(ms):
        o = {}
        for smp in SAMPLES:
            j = np.concatenate([idx[smp][m] for m in ms])
            for s in (s_new, s_ref):
                o[(s, smp)] = spearman(P[(s, smp)]["pred"][j], P[(s, smp)]["a"][j])
        return o

    point = stats(months)
    rng = np.random.default_rng(0)
    boot = [stats(rng.choice(months, len(months))) for _ in range(B_DRAWS)]
    bt = lambda f: dict(zip(("lo90", "hi90"), ci([f(b) for b in boot])))
    out = []
    for s in (s_new, s_ref):
        f = lambda b: b[(s, "real")] - b[(s, "sign_flip")]
        out.append({"arch": a, "target": t, "set": s, "real_rho": point[(s, "real")],
                    "null_rho": point[(s, "sign_flip")], "real_minus_null": f(point),
                    **{f"real_minus_null_{k}": v for k, v in bt(f).items()}})
    dd = lambda b: (b[(s_new, "real")] - b[(s_new, "sign_flip")]) - (b[(s_ref, "real")] - b[(s_ref, "sign_flip")])
    out.append({"arch": a, "target": t, "set": f"{s_new}_minus_{s_ref}", "real_minus_null": dd(point),
                **{f"real_minus_null_{k}": v for k, v in bt(dd).items()}})
    return out


def test_table():
    rows = []
    for a in ARCHS:
        rows += test_pair(a, "a", "allD", "all") + test_pair(a, "a_roll", "all", "base") + test_pair(a, "a", "allE", "all")
    return pd.DataFrame(rows)


def check_reading():
    """Part 3: what goes with a (development windows, over R3's folds) and with the networks' test predictions."""
    sys.path.insert(0, str(HERE))
    import run
    fold = run.folds()
    rows = []
    for smp in SAMPLES:
        W = np.load(PRIV / f"win_{smp}.npz", allow_pickle=True)
        Q = np.load(PRIV / f"more_{smp}.npz", allow_pickle=True)
        a, closure, vol20, size = W["a"], W["closure"], Q["vol20"], Q["size_next"]
        dev = np.flatnonzero(W["dev"])
        fk = np.array([fold.get(int(x), -1) for x in W["sid"][dev]])
        for name, v in (("size_next", size), ("vol20", vol20), ("closure", closure)):
            r = [spearman(v[dev[fk == k]], a[dev[fk == k]]) for k in range(5)]
            m, lo, hi = summ(r)
            rows.append({"what": f"a with {name}", "sample": smp, "rho": m, "lo90": lo, "hi90": hi})
        te = np.flatnonzero(W["part"] == "test")
        for arch in ARCHS:
            for s in ("base", "all"):
                f = PRIV / f"test_{arch}_{s}_{smp}.npz"
                if not f.exists():
                    continue
                p = np.load(f, allow_pickle=True)["pred"]
                assert len(p) == len(te)
                for name, v in (("vol20", vol20), ("closure", closure)):
                    rows.append({"what": f"{arch} {s} prediction with {name} (test)", "sample": smp,
                                 "rho": spearman(p, v[te])})
    return pd.DataFrame(rows)


def figure(T):
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.style()
    keys = [("a", "all"), ("a", "allD"), ("a", "D"), ("a_roll", "base"), ("a_roll", "all"), ("a", "allE")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, a in zip(axes, ARCHS):
        ys = [k for k in keys if len(T[(T.arch == a) & (T.target == k[0]) & (T.set == k[1])])]
        for i, (t, s) in enumerate(ys):
            r = T[(T.arch == a) & (T.target == t) & (T.set == s)].iloc[0]
            ax.plot([r["real_minus_null_lo90"], r["real_minus_null_hi90"]], [i, i], color=figstyle.TEXT2, lw=2)
            ax.plot(r["real_minus_null"], i, "o", color=figstyle.REAL, ms=8)
        ax.axvline(0, color=figstyle.TEXT2, lw=0.9, ls="--")
        ax.set_yticks(range(len(ys)), [LABEL[k] for k in ys])
        ax.invert_yaxis()
        ax.set_title(a.upper())
        ax.set_xlabel("real minus null rank correlation with OU's error")
    fig.suptitle("OU's track record, a rolling target, the stock's industry and beta: real minus null (5 folds, 90% intervals)")
    fig.text(0.01, 0.01, "CRSP, development data to 2018; sign flip null (narrative/cnn_assess/DESIGN.md, Follow up).",
             color=figstyle.TEXT2, fontsize=8)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG, dpi=150)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    T = cv_table(load_cv())
    if len(T):
        T.to_csv(RES / "more_cv_summary.csv", index=False)
        cols = ["arch", "target", "set", "real_rho", "null_rho", "real_minus_null", "real_minus_null_lo90",
                "real_minus_null_hi90", "minus_base", "minus_base_lo90", "minus_base_hi90", "minus_all",
                "minus_all_lo90", "minus_all_hi90"]
        print(T[[c for c in cols if c in T]].round(4).to_string(index=False))
        V = verdict(T)
        V.to_csv(RES / "more_verdict.csv", index=False)
        print(V.to_string(index=False))
        figure(T)
    X = test_table()
    if len(X):
        X.to_csv(RES / "more_test_summary.csv", index=False)
        print(X.round(4).to_string(index=False))
    C = check_reading()
    C.to_csv(RES / "check_reading.csv", index=False)
    print(C.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
