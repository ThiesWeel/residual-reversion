"""Tests for narrative/route/hmm_summary.py (written by Claude)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hmm_summary as hs


def _fake(lift=0.05, n_folds=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_folds):
        for d in range(21):
            day = 504 + 21 * f + d
            base = rng.standard_normal()
            for m in hs.BASES:
                rows.append({"fold": f, "day": day, "model": m, "ls": base + rng.standard_normal() * 0.1, "crps": 1.0})
            for m in ("hmm", "hmm_corrected"):
                rows.append({"fold": f, "day": day, "model": m, "ls": base + lift + rng.standard_normal() * 0.1, "crps": 0.9})
    return pd.DataFrame(rows)


def test_pair_tests_find_a_planted_lift_and_choose_the_best_on_the_first_half():
    r = pd.DataFrame(hs.pair_tests(_fake()))
    ls = r[(r.metric == "log_score") & (r.hmm == "hmm") & (r.baseline == "ar1_garch")].iloc[0]
    assert abs(ls.lift - 0.05) < 0.02 and ls.dm_z > 3
    best = r[r.baseline.str.startswith("best_ar")]
    assert len(best) == 4 and (best.days < 21 * 20).all()


def test_summary_and_verdicts():
    per = []
    for i in range(10):
        for v in ("a", "b"):
            for row in hs.pair_tests(_fake(seed=i)):
                per.append({"pair": f"P{i}", "variant": v, "step": 63, **row})
    s = hs.summarize(pd.DataFrame(per))
    assert (s[s.metric == "log_score"].share_hmm_better_bh > 0.8).all()
    v = hs.verdicts(s)
    assert v[(v.hmm == "hmm") & (v.metric == "log_score")].robust.iloc[0]
