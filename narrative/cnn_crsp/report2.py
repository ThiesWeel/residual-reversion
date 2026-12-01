"""Evaluate the second CNN design (DESIGN.md): metrics, month bootstrap, differences, the decision rule, counts and
pass rates. Written by Claude, 1 December 2026.

  python narrative/cnn_crsp/report2.py
Reads outputs/narrative/cnn_crsp/v2/pred_<run>_<sample>.parquet and meta_*.npz; writes aggregates only to
results/narrative/cnn_crsp/v2/: metrics.csv, differences.csv, verdict.csv, counts.csv, pass_rates.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cnn2lib as c2  # noqa: E402

B, SEED, LEVEL = 2000, 0, 0.90
RUNS = ("r1", "r2", "r3", "r4", "r5")
NAMES = {"r1": "H 5, volatility aware (primary)", "r2": "H 5, shape only", "r3": "H 5, without market",
         "r4": "H 5, plus context", "r5": "H 10, volatility aware", "r1_al": "H 5, volatility aware, A&L screen (r1's models)"}
COLS = ["target", "cnn", "baseline1", "baseline2_linear", "baseline2_logistic", "tabs", "drift_sd"]


def _r(x):
    return rankdata(x)


def spearman(a, b):
    return float(np.corrcoef(_r(a), _r(b))[0, 1]) if len(a) > 2 else np.nan


def auc(score, lab):
    n1 = lab.sum()
    n0 = len(lab) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = _r(score)
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def partial(a, b, Z):
    ra, rb = _r(a), _r(b)
    Zr = np.column_stack([np.ones(len(a))] + [_r(z) for z in Z.T])
    res = lambda v: v - Zr @ np.linalg.lstsq(Zr, v, rcond=None)[0]
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def metrics(p: dict) -> dict:
    y = p["target"]
    lab = y > 0
    return {"cnn_spearman": spearman(p["cnn"], y), "baseline1_spearman": spearman(p["baseline1"], y),
            "baseline2_spearman": spearman(p["baseline2_linear"], y), "cnn_auc": auc(p["cnn"], lab),
            "baseline1_auc": auc(p["baseline1"], lab), "baseline2_auc": auc(p["baseline2_logistic"], lab),
            "cnn_partial_trend": partial(p["cnn"], y, np.column_stack([p["tabs"], np.nan_to_num(p["drift_sd"])])),
            "share_y_pos": float(lab.mean()), "mean_y": float(y.mean())}


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    a = 100 * (1 - LEVEL) / 2
    return (float(np.percentile(x, a)), float(np.percentile(x, 100 - a))) if len(x) else (np.nan, np.nan)


def load_subsets() -> dict:
    """(subset, sample) -> {column: array, 'month': array}."""
    S = {}
    for r in RUNS:
        for s in ("real", "sign_flip"):
            f = c2.PRIVATE / f"pred_{r}_{s}.parquet"
            if not f.exists():
                continue
            p = pd.read_parquet(f)
            m = pd.to_datetime(p.dscore).dt.to_period("M").astype(str).to_numpy()
            full = {c: p[c].to_numpy(float) for c in COLS}
            hl = p.hl10.to_numpy(bool)
            S[(r, s)] = {**{c: v[hl] for c, v in full.items()}, "month": m[hl]}
            if r == "r1":
                S[("r1_al", s)] = {**full, "month": m}
    return S


def main():
    c2.RES.mkdir(parents=True, exist_ok=True)
    S = load_subsets()
    keys = list(S)
    point = {k: metrics(S[k]) for k in keys}
    months = sorted(set().union(*[set(S[k]["month"]) for k in keys]))
    idx = {k: {m: np.flatnonzero(S[k]["month"] == m) for m in months} for k in keys}
    rng = np.random.default_rng(SEED)
    boot = {k: [] for k in keys}
    for _ in range(B):
        draw = rng.choice(months, len(months))
        for k in keys:
            i = np.concatenate([idx[k][m] for m in draw])
            boot[k].append(metrics({c: S[k][c][i] for c in COLS}))
    boot = {k: pd.DataFrame(v) for k, v in boot.items()}
    met = []
    for (sub, s) in keys:
        for name, val in point[(sub, s)].items():
            lo, hi = ci(boot[(sub, s)][name])
            met.append({"subset": sub, "description": NAMES[sub], "sample": s, "metric": name, "value": val, "lo90": lo,
                        "hi90": hi, "test_windows": len(S[(sub, s)]["target"]),
                        "test_stocks": None, "months": len(set(S[(sub, s)]["month"]))})
    diff = []

    def add(name, sub, a, sa, b, sb, metric_a, metric_b=None, sub_b=None):
        metric_b = metric_b or metric_a
        sub_b = sub_b or sub
        if (sub, sa) not in boot or (sub_b, sb) not in boot:
            return
        d = boot[(sub, sa)][metric_a].values - boot[(sub_b, sb)][metric_b].values
        lo, hi = ci(d)
        diff.append({"subset": sub, "comparison": name, "value": point[(sub, sa)][metric_a] - point[(sub_b, sb)][metric_b],
                     "lo90": lo, "hi90": hi})

    subs = sorted({k[0] for k in keys}, key=lambda x: list(NAMES).index(x))
    for sub in subs:
        add("cnn_minus_baseline1 (real, spearman)", sub, "cnn", "real", "baseline1", "real", "cnn_spearman", "baseline1_spearman")
        add("cnn_minus_baseline2 (real, spearman)", sub, "cnn", "real", "baseline2", "real", "cnn_spearman", "baseline2_spearman")
        add("real_minus_null (cnn spearman)", sub, "cnn", "real", "cnn", "sign_flip", "cnn_spearman")
        add("real_minus_null (cnn partial given trend)", sub, "cnn", "real", "cnn", "sign_flip", "cnn_partial_trend")
        add("real_minus_null (cnn auc)", sub, "cnn", "real", "cnn", "sign_flip", "cnn_auc")
        add("real_minus_null (baseline2 spearman)", sub, "b2", "real", "b2", "sign_flip", "baseline2_spearman")
        if sub not in ("r1", "r1_al"):
            for s in ("real", "sign_flip"):
                add(f"minus_primary ({s}, cnn spearman)", sub, "cnn", s, "cnn", s, "cnn_spearman", sub_b="r1")
            if ("r1", "real") in boot and (sub, "real") in boot and (sub, "sign_flip") in boot and ("r1", "sign_flip") in boot:
                d = (boot[(sub, "real")]["cnn_spearman"].values - boot[(sub, "sign_flip")]["cnn_spearman"].values) - \
                    (boot[("r1", "real")]["cnn_spearman"].values - boot[("r1", "sign_flip")]["cnn_spearman"].values)
                v = (point[(sub, "real")]["cnn_spearman"] - point[(sub, "sign_flip")]["cnn_spearman"]) - \
                    (point[("r1", "real")]["cnn_spearman"] - point[("r1", "sign_flip")]["cnn_spearman"])
                lo, hi = ci(d)
                diff.append({"subset": sub, "comparison": "real_minus_null, minus the primary's", "value": v, "lo90": lo, "hi90": hi})
    D = pd.DataFrame(diff)
    get = lambda sub, comp: D[(D.subset == sub) & (D.comparison == comp)].iloc[0]
    verdict = []
    for sub in subs:
        try:
            c1a, c1b = get(sub, "cnn_minus_baseline1 (real, spearman)"), get(sub, "cnn_minus_baseline2 (real, spearman)")
            c2_, c3 = get(sub, "real_minus_null (cnn spearman)"), get(sub, "real_minus_null (cnn partial given trend)")
        except IndexError:
            continue
        row = {"subset": sub, "description": NAMES[sub], "beats_baseline1": c1a.lo90 > 0, "beats_baseline2": c1b.lo90 > 0,
               "beats_null": c2_.lo90 > 0, "beats_null_given_trend": c3.lo90 > 0}
        row["all_three"] = all(row[k] for k in ("beats_baseline1", "beats_baseline2", "beats_null", "beats_null_given_trend"))
        row["is_the_decision"] = sub == "r1"
        verdict.append(row)
    counts = []
    for r in RUNS:
        for s in ("real", "sign_flip"):
            f = c2.RES / f"train_{r}_{s}.json"
            if f.exists():
                info = json.loads(f.read_text(encoding="utf-8"))
                for part, c in info["counts"].items():
                    counts.append({"run": r, "sample": s, "part": part, **c, "epochs_run": len(info["history"]),
                                   "clip_lo": info["clip"][0], "clip_hi": info["clip"][1], "seconds": info["seconds"],
                                   "ctx_missing_share": info.get("ctx_missing_share")})
    rates = []
    for H in (5, 10):
        for s in ("real", "sign_flip"):
            f = c2.PRIVATE / f"meta_{s}_H{H}.npz"
            if not f.exists():
                continue
            m = np.load(f, allow_pickle=True)
            ok = m["ok"]
            base = ok & m["jump_ok"]
            for part in ("all", "train", "val", "test"):
                sel = np.ones(len(ok), bool) if part == "all" else (m["part"] == part)
                rates.append({"H": H, "sample": s, "part": part, "windows": int((ok & sel).sum()),
                              "jump_filter_pass": float(m["jump_ok"][ok & sel].mean()),
                              "hl10_pass": float(m["hl10"][base & sel].mean()), "al_pass": float(m["al"][base & sel].mean()),
                              "hl10_windows": int((base & sel & m["hl10"]).sum()), "al_windows": int((base & sel & m["al"]).sum())})
    for name, rows in (("metrics", met), ("differences", diff), ("verdict", verdict), ("counts", counts), ("pass_rates", rates)):
        pd.DataFrame(rows).to_csv(c2.RES / f"{name}.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(met).pivot_table(index=["subset", "metric"], columns="sample", values="value").round(4).to_string())
    print(D.round(4).to_string(index=False))
    print(pd.DataFrame(verdict).to_string(index=False))


if __name__ == "__main__":
    main()
