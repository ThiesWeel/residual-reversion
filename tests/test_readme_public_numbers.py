"""Every number in the public README (README.md, 30 November 2026) matches its source (Claude).

The numbers come from narrative/evidence_numbers.py (computed from results files, as in the evidence notebooks)
or directly from results/*.csv. The README prints minus signs as the unicode minus. The HMM numbers on 42 pairs
come from the executed notebook notebooks/hmm_procedure/hmm_procedure.ipynb and are checked against its output.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "narrative"), str(ROOT)]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def num(nb, key):
    from evidence_numbers import numbers
    return numbers(nb)[key].replace("-", "−")


# (notebook, key, text in which {} is the value)
CHECKS = [
    ("E7", "coint_pass", "{} of 295 candidate pairs"), ("E7", "coint_valid_max", "at most {} of the time"),
    ("E7", "lgb_auc", "AUC of {} for the next"), ("E7", "beta_share", "but {} of that target"),
    ("E7", "mom_auc", "scored {}."),
    ("E1", "cnn_auc", "AUC {} (a logistic"), ("E1", "lr_auc", "baseline {})"),
    ("E1", "dec1_real", "from {} in the lowest"), ("E1", "dec10_real", "to {} in the highest"),
    ("E1", "oos_v1_r_cnn", "rank correlation {} on real data"), ("E1", "oos_v1_n_cnn", "{} on the null"),
    ("E1", "oos_v1_cp_r", "removed, {} against"), ("E1", "oos_v1_cp_n", "against {}, still below"),
    ("E3", "rank_median", "median rank correlation of only {}"), ("E3", "k_mp_med", "ranges from 1 to {}"),
    ("E4", "t3_60", "noise ({} beyond"), ("E4", "bias_trend", r"biases $\phi$ ({} against"),
    ("E4", "bias_none", "against {} without"), ("E4", "rw_trend", "makes {} of random walks"),
    ("E4", "rw_none", "reverting ({} without)"),
    ("E2", "gap252_det", "skill gap {} at 252 days"), ("E2", "adf_skill_real", "help ({} real"),
    ("E2", "adf_skill_null", "{} null)"),
    ("E6", "n_positive", "{} of 9 pre-registered"), ("E5", "gain_real", "real data ({}%)"),
    ("E5", "gain_null_lo", "interval ({}% to"), ("E5", "gain_null_hi", "to {}%)"),
    ("E0", "rec_true_fixed", "correlates {} with the true one"), ("E0", "vr_kept_04_20", "about {} of a planted"),
    ("E0", "pw_c_80", "OU share of about {} in a fifth of stocks is detected"), ("E0", "pw_p_80", "about {} through the PCA"),
    ("E0", "pw_p_ep_pca_06", "only {} of the time even at 0.6"), ("E0", "h6_r2", "$R^2$ of {} is detected"),
    ("E0", "h6_p6", "detected {} of the time."),
]


@pytest.mark.parametrize("nb,key,template", CHECKS, ids=[f"{c[0]}:{c[1]}" for c in CHECKS])
def test_public_readme_number(nb, key, template):
    text = template.format(num(nb, key))
    assert text in README, f"{nb} {key}: expected '{text}' in README.md"


def test_reversal_numbers():
    s = pd.read_csv(ROOT / "results" / "reversal_summary.csv")
    s = s[(s.grouping == "one group") & (s.signal == "PCA residual k=18") & s.stop_win].set_index(["period", "costs"]).ann_return
    assert round(s[("2000-2007", "0 bp")] * 100) == 11 and "about 11% a year before costs in 2000 to 2007" in README
    assert f"{s[('2013-2019', '0 bp')] * 100:.1f}% in 2013 to 2019" in README
    assert f"{s[('2020-2025', '0 bp')] * 100:.1f}% in 2020 to 2025" in README
    assert round(s[("2000-2007", "5 bp")] * 100) == 5 and "about +5% in 2000 to 2007" in README
    assert round(s[("2013-2019", "5 bp")] * 100) == -3 and round(s[("2020-2025", "5 bp")] * 100) == -3 and "about −3% from 2013" in README


def test_hmm_numbers_match_the_procedure_notebook():
    nb = json.loads((ROOT / "notebooks" / "hmm_procedure" / "hmm_procedure.ipynb").read_text(encoding="utf-8"))
    out = "".join("".join(o.get("data", {}).get("text/plain", [])) for c in nb["cells"] if c["cell_type"] == "code"
                  for o in c.get("outputs", []))
    assert "after the drop rules: the test set          42" in out
    assert "AR(1)+GARCH  log_score     42         0.524" in out and "in 52% of pairs" in README
    assert "Student t AR(1)+GARCH  log_score     42         0.000 -0.000  0.061" in out and "(0%, interval up to 6%)" in README
