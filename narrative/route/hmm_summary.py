"""Step 3 statistics of HMM_DESIGN.md: per pair Diebold Mariano tests, BH across pairs, shares with
Wilson intervals, lift distributions, and the pre-registered "robust" and "drift following" rules.
Written by Claude. Reads the daily scores of run_hmm_step2.py; writes aggregates only to
results/narrative/route/hmm_*.csv.

  python narrative/route/hmm_summary.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hmm_lib as hl

PRIVATE = HERE.parents[1] / "outputs" / "narrative" / "hmm"
OUT = HERE.parents[1] / "results" / "narrative" / "route"
BASES = ("ar1_garch", "ar1_trend_garch", "ar1_localmean_garch", "rw_garch")
AR_BASES = ("ar1_garch", "ar1_trend_garch", "ar1_localmean_garch")


def pair_tests(d: pd.DataFrame) -> list:
    rows = []
    wide_ls = d.pivot_table(index="day", columns="model", values="ls")
    wide_cr = d.pivot_table(index="day", columns="model", values="crps")
    folds = d.drop_duplicates("day").set_index("day").fold
    for hmm in ("hmm", "hmm_corrected"):
        for base in BASES:
            for metric, wide, sign in (("log_score", wide_ls, 1), ("crps", wide_cr, -1)):
                if hmm not in wide or base not in wide:
                    continue
                diff = sign * (wide[hmm] - wide[base])          # positive = HMM better
                diff = diff[np.isfinite(diff)]
                if len(diff) < 30:
                    continue
                m, se, z, p = hl.dm_test(diff.values)
                rows.append({"hmm": hmm, "baseline": base, "metric": metric, "lift": m, "se": se, "dm_z": z, "p": p,
                             "days": len(diff), "folds": int(folds.reindex(diff.index).nunique())})
    # the best AR baseline per pair, chosen on the first half of the folds
    first = folds[folds <= folds.median()].index
    for metric, wide, sign in (("log_score", wide_ls, 1), ("crps", wide_cr, -1)):
        avail = [b for b in AR_BASES if b in wide]
        best = max(avail, key=lambda b: sign * wide.loc[wide.index.isin(first), b].mean())
        for hmm in ("hmm", "hmm_corrected"):
            diff = sign * (wide[hmm] - wide[best])
            diff = diff[np.isfinite(diff) & ~diff.index.isin(first)]       # evaluated on the second half only
            if len(diff) < 30:
                continue
            m, se, z, p = hl.dm_test(diff.values)
            rows.append({"hmm": hmm, "baseline": f"best_ar:{best}", "metric": metric, "lift": m, "se": se, "dm_z": z,
                         "p": p, "days": len(diff), "folds": int(folds.reindex(diff.index).nunique())})
    return rows


def summarize(per: pd.DataFrame) -> pd.DataFrame:
    out = []
    per = per.assign(base_kind=per.baseline.str.split(":").str[0])
    rng = np.random.default_rng(0)
    for (variant, step, hmm, base, metric), g in per.groupby(["variant", "step", "hmm", "base_kind", "metric"]):
        rej = hl.bh(g.p.values, 0.10)
        better = rej & (g.dm_z.values > 0)
        worse = rej & (g.dm_z.values < 0)
        lo, hi = hl.wilson(int(better.sum()), len(g))
        boot = [np.median(rng.choice(g.lift.values, len(g))) for _ in range(2000)]
        out.append({"variant": variant, "step": step, "hmm": hmm, "baseline": base, "metric": metric, "pairs": len(g),
                    "share_hmm_better_bh": better.mean(), "share_lo90": lo, "share_hi90": hi,
                    "share_hmm_worse_bh": worse.mean(), "median_lift": np.median(g.lift),
                    "median_lift_lo90": np.percentile(boot, 5), "median_lift_hi90": np.percentile(boot, 95),
                    **{f"lift_q{q}": np.percentile(g.lift, q) for q in (10, 25, 75, 90)}})
    return pd.DataFrame(out)


def verdicts(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (hmm, metric), g in s[s.step == 63].groupby(["hmm", "metric"]):
        g = g.set_index(["variant", "baseline"])
        crit1 = all(g.loc[(v, b), "median_lift_lo90"] > 0 for v in ("a", "b") for b in AR_BASES if (v, b) in g.index)
        crit2 = all(g.loc[(v, "best_ar"), "share_hmm_better_bh"] >= 1 / 3 for v in ("a", "b") if (v, "best_ar") in g.index)
        drift = {}
        for v in ("a", "b"):
            if (v, "ar1_garch") not in g.index:
                continue
            plain = g.loc[(v, "ar1_garch")]
            others = [g.loc[(v, b)] for b in ("ar1_trend_garch", "ar1_localmean_garch") if (v, b) in g.index]
            drift[v] = bool(plain.median_lift_lo90 > 0 and any(o.median_lift < 0.5 * plain.median_lift and o.median_lift_lo90 <= 0 <= o.median_lift_hi90
                                                                for o in others))
        rows.append({"hmm": hmm, "metric": metric, "robust_criterion_1": crit1, "robust_criterion_2": crit2,
                     "robust_criterion_3": "not evaluable: the screened pairs have no sector field",
                     "robust": bool(crit1 and crit2), "drift_following_variant_a": drift.get("a"),
                     "drift_following_variant_b": drift.get("b")})
    return pd.DataFrame(rows)


def replicate() -> pd.DataFrame:
    """The three original pairs, 63 day step, hedge ratio 1, against your stored results of 16 April 2026.
    Not an exact match by construction: fit_garch draws its starting values from an unseeded RNG."""
    rows = []
    for pair in ("EQR_ESS", "CPT_MAA", "COP_DVN"):
        f = PRIVATE / f"{pair}_a_s63.parquet"
        orig = hl.COINT / "results" / f"hmm_level_{pair}_20260416_2149.csv"
        if not f.exists() or not orig.exists():
            continue
        d = pd.read_parquet(f)
        o = pd.read_csv(orig)
        mine = d[d.model.isin(["hmm", "ar1_garch", "rw_garch"])].groupby(["fold", "model"]).ls.mean().unstack()
        m = o.set_index("fold")[["ls_hmm", "ls_ar1garch", "ls_rwgarch"]].join(mine, how="inner")
        for a, b in (("ls_hmm", "hmm"), ("ls_ar1garch", "ar1_garch"), ("ls_rwgarch", "rw_garch")):
            rows.append({"pair": pair, "model": b, "folds": len(m), "corr_fold_means": m[[a, b]].corr().iloc[0, 1],
                         "mean_original": m[a].mean(), "mean_rerun": m[b].mean(), "max_abs_diff": (m[a] - m[b]).abs().max()})
    return pd.DataFrame(rows)


def main():
    files = sorted(PRIVATE.glob("*.parquet"))
    per = []
    errors = 0
    for f in files:
        d = pd.read_parquet(f)
        errors += int((d.model == "error").sum())
        d = d[d.model != "error"]
        meta = d.iloc[0]
        for r in pair_tests(d):
            per.append({"pair": meta.pair, "variant": meta.variant, "step": int(meta.step), **r})
    per = pd.DataFrame(per)
    OUT.mkdir(parents=True, exist_ok=True)
    per.to_csv(OUT / "hmm_per_pair.csv", index=False)
    s = summarize(per)
    s.to_csv(OUT / "hmm_summary.csv", index=False)
    v = verdicts(s)
    v.to_csv(OUT / "hmm_verdicts.csv", index=False)
    r = replicate()
    r.to_csv(OUT / "hmm_replication.csv", index=False)
    print(r.round(4).to_string(index=False))
    print(f"{len(files)} task files, {errors} failed folds")
    print(s[(s.step == 63) & (s.hmm == "hmm")][["variant", "baseline", "metric", "share_hmm_better_bh", "share_lo90", "share_hi90",
                                                  "share_hmm_worse_bh", "median_lift", "median_lift_lo90", "median_lift_hi90"]].round(4).to_string(index=False))
    print(v.to_string(index=False))


if __name__ == "__main__":
    main()
