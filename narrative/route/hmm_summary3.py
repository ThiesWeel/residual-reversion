"""Rerun 3 statistics (HMM_DESIGN.md R3-8 to R3-10). Written by Claude.

The per pair Diebold Mariano tests, BH across pairs, Wilson shares and lift distributions of
hmm_summary.py (unchanged functions), with the Student t AR(1)+GARCH added as a baseline; then the
decision rule R3-9: a pair counts if the HMM (as coded) is significantly better in log score, after BH,
than both AR(1)+GARCH and the Student t AR(1)+GARCH; the claim survives in a variant if at least half of
the pairs count, overall if it survives in both variants.

  python narrative/route/hmm_summary3.py
Writes results/narrative/route/hmm3_per_pair.csv, hmm3_summary.csv, hmm3_rule.csv, hmm3_nu.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hmm_lib as hl  # noqa: E402
import hmm_summary as hs  # noqa: E402

PRIVATE = HERE.parents[1] / "outputs" / "narrative" / "hmm3"
OUT = HERE.parents[1] / "results" / "narrative" / "route"
MIN_PAIRS = 15
hs.BASES = hs.BASES + ("ar1_tgarch",)


def rule(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, g in per[(per.hmm == "hmm") & (per.metric == "log_score")].groupby("variant"):
        sig = {}
        for base in ("ar1_garch", "ar1_tgarch"):
            b = g[g.baseline == base].set_index("pair")
            rej = hl.bh(b.p.values, 0.10)
            sig[base] = pd.Series(rej & (b.dm_z.values > 0), b.index)
        both = sig["ar1_garch"] & sig["ar1_tgarch"].reindex(sig["ar1_garch"].index, fill_value=False)
        n = len(both)
        lo, hi = hl.wilson(int(both.sum()), n)
        rows.append({"variant": variant, "pairs": n, "pairs_counting": int(both.sum()), "share": both.mean(),
                     "share_lo90": lo, "share_hi90": hi, "better_than_ar1_garch": int(sig["ar1_garch"].sum()),
                     "better_than_ar1_tgarch": int(sig["ar1_tgarch"].sum()), "survives_in_variant": bool(both.mean() >= 0.5)})
    r = pd.DataFrame(rows)
    surv = r.survives_in_variant.sum()
    r["overall"] = ("too thin to conclude" if r.pairs.min() < MIN_PAIRS else
                    "survives" if surv == len(r) else "mixed" if surv >= 1 else "does not survive")
    return r


def main():
    per, nus, errors = [], [], 0
    for f in sorted(PRIVATE.glob("*.parquet")):
        d = pd.read_parquet(f)
        errors += int((d.model == "error").sum())
        d = d[d.model != "error"]
        meta = d.iloc[0]
        t = d[d.model == "ar1_tgarch"].drop_duplicates("fold")
        nus += [{"pair": meta.pair, "variant": meta.variant, "fold": r.fold, "nu": float(r.note.split("=")[1])}
                for r in t.itertuples() if str(r.note).startswith("nu=")]
        for r in hs.pair_tests(d):
            per.append({"pair": meta.pair, "variant": meta.variant, "step": int(meta.step), **r})
    per = pd.DataFrame(per)
    OUT.mkdir(parents=True, exist_ok=True)
    per.to_csv(OUT / "hmm3_per_pair.csv", index=False)
    s = hs.summarize(per)
    s.to_csv(OUT / "hmm3_summary.csv", index=False)
    r = rule(per)
    r.to_csv(OUT / "hmm3_rule.csv", index=False)
    nu = pd.DataFrame(nus)
    nu.groupby("variant").nu.describe().to_csv(OUT / "hmm3_nu.csv")
    pd.set_option("display.width", 220)
    print(f"{len(list(PRIVATE.glob('*.parquet')))} task files, {errors} failed folds")
    print(s[s.hmm == "hmm"][["variant", "baseline", "metric", "pairs", "share_hmm_better_bh", "share_lo90", "share_hi90",
                             "share_hmm_worse_bh", "median_lift", "median_lift_lo90", "median_lift_hi90"]].round(4).to_string(index=False))
    print(r.to_string(index=False))
    print(nu.groupby("variant").nu.describe().round(2))


if __name__ == "__main__":
    main()
