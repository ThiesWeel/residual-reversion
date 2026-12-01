"""Evaluate the CNN on residual spreads: metrics, month bootstrap intervals, partial correlation, the rule (DESIGN.md).

Written by Claude, 30 November 2026. As cnn_oos/report.py (Spearman, R^2, AUC; 2,000 draws of test months, real
and null with the same months), plus the partial rank correlation given trend strength (|t| and drift in sd
units, as cnn_oos/analysis.py) and the three conditions of the decision rule against each null present.

  python narrative/cnn_crsp/report.py SOURCE
Writes results/narrative/cnn_crsp/<SOURCE>/metrics.csv, differences.csv, verdict.csv, counts.csv (aggregates only).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cnnlib as cl  # noqa: E402

B, SEED, LEVEL = 2000, 0, 0.90
MODELS = {"cnn": ("cnn", "cnn"), "baseline1": ("baseline1", "baseline1"),
          "baseline2": ("baseline2_linear", "baseline2_logistic")}
NULLS = ("sign_flip", "drift", "block")


def _r(x):
    return rankdata(x) / len(x)


def spearman(a, b):
    return float(np.corrcoef(_r(a), _r(b))[0, 1]) if len(a) > 2 else np.nan


def partial(a, b, Z):
    ra, rb = _r(a), _r(b)
    Zr = np.column_stack([np.ones(len(a))] + [_r(z) for z in Z.T])
    res = lambda v: v - Zr @ np.linalg.lstsq(Zr, v, rcond=None)[0]
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def metrics(p: dict) -> dict:
    y = p["target"]
    out = {}
    for m, (reg, cls) in MODELS.items():
        out[(m, "spearman")] = spearman(p[reg], y)
        out[(m, "r2")] = float(1 - np.sum((y - p[reg]) ** 2) / np.sum((y - y.mean()) ** 2))
        b = y > 0
        out[(m, "auc")] = float(roc_auc_score(b, p[cls])) if 0 < b.sum() < len(b) else np.nan
    Z = np.column_stack([p["trend_tstat_abs"], np.nan_to_num(p["drift_sd"])])
    out[("cnn", "partial_trend")] = partial(p["cnn"], y, Z)
    return out


def by_month(df: pd.DataFrame) -> dict:
    cols = ["target", "cnn", "baseline1", "baseline2_linear", "baseline2_logistic", "trend_tstat_abs", "drift_sd"]
    m = pd.to_datetime(df.d107).dt.to_period("M").astype(str)
    return {k: {c: g[c].to_numpy(float) for c in cols} for k, g in df.groupby(m)}


def boot(groups: dict) -> dict:
    months = sorted(set().union(*[set(g) for g in groups.values()]))
    rng = np.random.default_rng(SEED)
    rows = {s: [] for s in groups}
    for _ in range(B):
        draw = rng.choice(months, len(months))
        for s, g in groups.items():
            parts = [g[m] for m in draw if m in g]
            rows[s].append(metrics({c: np.concatenate([q[c] for q in parts]) for c in parts[0]}))
    return {s: pd.DataFrame(r) for s, r in rows.items()}


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    a = 100 * (1 - LEVEL) / 2
    return (float(np.percentile(x, a)), float(np.percentile(x, 100 - a))) if len(x) else (np.nan, np.nan)


def main(source: str):
    d, res = cl.PRIVATE / source, cl.RES / source
    res.mkdir(parents=True, exist_ok=True)
    met, diff, verdict, counts = [], [], [], []
    for v in ("v1", "v3"):
        preds = {s: pd.read_parquet(d / f"pred_{v}_{s}.parquet") for s in ("real",) + NULLS
                 if (d / f"pred_{v}_{s}.parquet").exists()}
        if "real" not in preds or "sign_flip" not in preds:
            continue
        for s in preds:
            info = json.loads((res / f"train_{v}_{s}.json").read_text(encoding="utf-8"))
            for part, c in info["counts"].items():
                counts.append({"variant": v, "sample": s, "part": part, **c})
        point = {s: metrics({c: p[c].to_numpy(float) for c in p.columns if c in
                             ("target", "cnn", "baseline1", "baseline2_linear", "baseline2_logistic", "trend_tstat_abs", "drift_sd")})
                 for s, p in preds.items()}
        bs = boot({s: by_month(p) for s, p in preds.items()})
        for s in preds:
            for (m, k), val in point[s].items():
                lo, hi = ci(bs[s][(m, k)])
                met.append({"variant": v, "sample": s, "model": m, "metric": k, "value": val, "lo90": lo, "hi90": hi,
                            "test_windows": len(preds[s]), "months": pd.to_datetime(preds[s].d107).dt.to_period("M").nunique()})
        comps = [("cnn_minus_baseline1", "cnn", "baseline1", "real", "real", "spearman"),
                 ("cnn_minus_baseline2", "cnn", "baseline2", "real", "real", "spearman")]
        for nl in NULLS:
            if nl in preds:
                comps += [(f"cnn_real_minus_{nl}", "cnn", "cnn", "real", nl, "spearman"),
                          (f"cnn_real_minus_{nl}_partial_trend", "cnn", "cnn", "real", nl, "partial_trend"),
                          (f"baseline2_real_minus_{nl}", "baseline2", "baseline2", "real", nl, "spearman")]
        checks = {}
        for name, a, b, sa, sb, k in comps:
            dd = bs[sa][(a, k)].values - bs[sb][(b, k)].values
            lo, hi = ci(dd)
            diff.append({"variant": v, "comparison": name, "metric": k, "value": point[sa][(a, k)] - point[sb][(b, k)],
                         "lo90": lo, "hi90": hi})
            checks[name] = lo > 0
        row = {"variant": v, "beats_baseline1": checks["cnn_minus_baseline1"], "beats_baseline2": checks["cnn_minus_baseline2"],
               "beats_sign_flip": checks["cnn_real_minus_sign_flip"],
               "beats_sign_flip_given_trend": checks["cnn_real_minus_sign_flip_partial_trend"]}
        row["cnn_counts"] = all(row[k] for k in ("beats_baseline1", "beats_baseline2", "beats_sign_flip", "beats_sign_flip_given_trend"))
        for nl in ("drift", "block"):
            if nl in preds:
                row[f"beats_{nl}"] = checks[f"cnn_real_minus_{nl}"]
                row[f"beats_{nl}_given_trend"] = checks[f"cnn_real_minus_{nl}_partial_trend"]
        verdict.append(row)
    for name, rows in (("metrics", met), ("differences", diff), ("verdict", verdict), ("counts", counts)):
        pd.DataFrame(rows).to_csv(res / f"{name}.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(met).round(4).to_string(index=False))
    print(pd.DataFrame(diff).round(4).to_string(index=False))
    print(pd.DataFrame(verdict).to_string(index=False))
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
