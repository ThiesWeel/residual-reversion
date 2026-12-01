"""The CNN on an out-of-sample target: test metrics with month bootstrap intervals, and the decision rule.

Written by Claude (DESIGN.md). Per variant, model and sample, on the test windows: Spearman rank
correlation and R^2 of the prediction with the primary target, AUC for target > 0, and the rank
correlation with the secondary (CRPS) target. 90% intervals from 2,000 bootstrap draws of the calendar
months of the windows' first target day; real and null use the same draws of months. The rule: the CNN
counts if its rank correlation beats Baseline 1 and Baseline 2 (interval of the difference above 0) and
its real rank correlation beats the null pipeline's (interval of the difference above 0).

  python narrative/cnn_oos/report.py
Writes results/narrative/cnn_oos/metrics.csv, differences.csv, verdict.csv, filter.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
PRIVATE = HERE.parents[1] / "outputs" / "narrative" / "cnn_oos"
RES = HERE.parents[1] / "results" / "narrative" / "cnn_oos"
MODELS = {"cnn": ("cnn", "cnn"), "baseline1": ("baseline1", "baseline1"),
          "baseline2": ("baseline2_linear", "baseline2_logistic")}
B = 2000
SEED, LEVEL, VARIANTS = 0, 0.90, ["v1", "v2", "v3"]


def apply_config(cfg: dict):
    """Every evaluation setting from the config (cnn_config.yaml); the rule is checked to be run 1's."""
    global B, SEED, LEVEL, VARIANTS
    import cnn_cfg
    cnn_cfg.check_locked(cfg)
    B, SEED, LEVEL, VARIANTS = cfg["bootstrap_draws"], cfg["bootstrap_seed"], cfg["interval_level"], list(cfg["variants"])


def spearman(x, y):
    if len(x) < 3:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def r2(pred, y):
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def auc(score, y):
    b = y > 0
    return float(roc_auc_score(b, score)) if 0 < b.sum() < len(b) else np.nan


def metrics(p: pd.DataFrame) -> dict:
    out = {}
    for m, (reg, cls) in MODELS.items():
        out[(m, "spearman")] = spearman(p[reg].values, p.target.values)
        out[(m, "r2")] = r2(p[reg].values, p.target.values)
        out[(m, "auc")] = auc(p[cls].values, p.target.values)
        out[(m, "spearman_crps_target")] = spearman(p[reg].values, p.target_crps.values)
    return out


def boot(preds: dict, seed: int | None = None) -> dict:
    """{sample: DataFrame of bootstrap metrics}, months drawn jointly for both samples."""
    months = sorted(set().union(*[set(pd.to_datetime(p.d107).dt.to_period("M").astype(str)) for p in preds.values()]))
    groups = {s: {m: g for m, g in p.groupby(pd.to_datetime(p.d107).dt.to_period("M").astype(str))} for s, p in preds.items()}
    rng = np.random.default_rng(SEED if seed is None else seed)
    rows = {s: [] for s in preds}
    for _ in range(B):
        draw = rng.choice(months, len(months))
        for s in preds:
            parts = [groups[s][m] for m in draw if m in groups[s]]
            rows[s].append(metrics(pd.concat(parts, ignore_index=True)))
    return {s: pd.DataFrame(r) for s, r in rows.items()}


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    a = 100 * (1 - LEVEL) / 2
    return (np.percentile(x, a), np.percentile(x, 100 - a)) if len(x) else (np.nan, np.nan)


def main(PRIVATE=PRIVATE, RES=RES):
    RES.mkdir(parents=True, exist_ok=True)
    met, diff, verdict = [], [], []
    for v in VARIANTS:
        preds = {s: pd.read_parquet(PRIVATE / f"pred_{v}_{s}.parquet") for s in ("real", "null")
                 if (PRIVATE / f"pred_{v}_{s}.parquet").exists()}
        if len(preds) < 2:
            continue
        point = {s: metrics(p) for s, p in preds.items()}
        bs = boot(preds)
        for s in preds:
            for (m, k), val in point[s].items():
                lo, hi = ci(bs[s][(m, k)])
                met.append({"variant": v, "sample": "sign_flip" if s == "null" else s, "model": m, "metric": k, "value": val, "lo90": lo, "hi90": hi,
                            "test_windows": len(preds[s]), "months": pd.to_datetime(preds[s].d107).dt.to_period("M").nunique()})
        checks = {}
        for name, a, b, sa, sb in (("cnn_minus_baseline1", "cnn", "baseline1", "real", "real"),
                                   ("cnn_minus_baseline2", "cnn", "baseline2", "real", "real"),
                                   ("cnn_real_minus_null", "cnn", "cnn", "real", "null"),
                                   ("baseline1_real_minus_null", "baseline1", "baseline1", "real", "null"),
                                   ("baseline2_real_minus_null", "baseline2", "baseline2", "real", "null")):
            for k in ("spearman", "r2", "auc"):
                d = bs[sa][(a, k)].values - bs[sb][(b, k)].values
                lo, hi = ci(d)
                diff.append({"variant": v, "comparison": name, "metric": k,
                             "value": point[sa][(a, k)] - point[sb][(b, k)], "lo90": lo, "hi90": hi})
                if k == "spearman":
                    checks[name] = lo > 0
        verdict.append({"variant": v, "beats_baseline1": checks["cnn_minus_baseline1"],
                        "beats_baseline2": checks["cnn_minus_baseline2"], "beats_null": checks["cnn_real_minus_null"],
                        "cnn_counts": bool(checks["cnn_minus_baseline1"] and checks["cnn_minus_baseline2"]
                                           and checks["cnn_real_minus_null"])})
    pd.DataFrame(met).to_csv(RES / "metrics.csv", index=False)
    pd.DataFrame(diff).to_csv(RES / "differences.csv", index=False)
    pd.DataFrame(verdict).to_csv(RES / "verdict.csv", index=False)
    # the V2 filter: share passing (real, null, matched random walks), among windows with history
    rows = []
    for s in ("real", "null"):
        f = PRIVATE / f"windows_{s}.npz"
        if not f.exists():
            continue
        D = np.load(f, allow_pickle=True)
        h = D["v2_has_history"]
        for kind in ("ff", "stocks"):
            k = h & (D["kind"] == kind)
            rows.append({"sample": "sign_flip" if s == "null" else s, "kind": kind, "windows_with_history": int(k.sum()),
                         "share_passing": float(D["v2_pass"][k].mean()),
                         "share_passing_matched_random_walks": float(D["v2_rw_pass"][k].mean())})
    pd.DataFrame(rows).to_csv(RES / "filter.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(met).round(4).to_string(index=False))
    print(pd.DataFrame(diff).round(4).to_string(index=False))
    print(pd.DataFrame(verdict).to_string(index=False))
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    import argparse
    import cnn_cfg
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cnn_cfg.BASE))
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    cfg, _ = cnn_cfg.load(a.config)
    apply_config(cfg)
    name, priv, res = cnn_cfg.paths(a.config)
    if a.name:
        priv, res = PRIVATE / a.name, RES / a.name
    main(priv, res)
