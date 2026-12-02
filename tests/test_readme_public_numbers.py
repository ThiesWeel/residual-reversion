"""Every number in the public README (README.md, 2 December 2026) matches its source file.

Sources: the CNN and TCN study's aggregates in results/narrative/cnn_crsp/v2/ (exploration, test run, checks),
the HMM on CRSP in results/narrative/route/hmm_crsp_rule.csv, the evidence numbers (narrative/evidence_numbers.py,
computed from results files), the run settings in residual_reversion/config.py, and the executed HMM procedure
notebook for the 42 pairs. The README prints negative numbers with the unicode minus.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "narrative"), str(ROOT)]
README = (ROOT / "README.md").read_text(encoding="utf-8")
V2 = ROOT / "results" / "narrative" / "cnn_crsp" / "v2"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def s3(x):
    """Signed, 3 decimals, unicode minus: +0.059, −0.004."""
    return f"{x:+.3f}".replace("-", "−")


def interval(d):
    return f"{s3(d[1])} to {s3(d[2])}" if isinstance(d, list) else f"{s3(d['lo90'])} to {s3(d['hi90'])}"


def mean(d):
    return d[0] if isinstance(d, list) else d["mean"]


PICK = load(V2 / "explore" / "test_pick.json")
DIFF = PICK["differences"]
CNN_DEV = load(V2 / "explore" / "cnn_screen_al.json")["summary"]
TCN_DEV = load(V2 / "explore" / "tcn_screen_al.json")["summary"]
CHK = load(V2 / "checks" / "checks.json")
C = CHK["checks_12"]["cnn:screen_al"]["checks"]
ORIG, DAY1, DEMEAN = C["original"], C["from day M+1 (day 1 move left out)"], C["demeaned by date"]


def test_tldr_closure_baseline():
    d = DIFF["closure real minus null"]
    assert f"by {s3(mean(d))} in rank correlation on the test period from 2019 (90% interval {interval(d)})" in README
    assert f"against {s3(ORIG['closure']['real_minus_null']['mean'])} on the development data to 2018" in README


def test_test_period_setup():
    cfg = PICK["cfg"]
    assert f"{PICK['real_counts']['test']['stocks']} test stocks" in README
    assert f"Input: {cfg['N']} days of a residual spread" in README
    assert f"next $H = {cfg['H']}$ days" in README
    assert PICK["name"] == "screen_al" and cfg["arch"] == "cnn" and "a CNN with the Avellaneda Lee screen" in README


def test_exploration_pick_and_tcn():
    assert (f"beat OU by {s3(CNN_DEV['cnn_minus_closure_real']['mean'])} on real data and "
            f"{s3(CNN_DEV['cnn_minus_closure_null']['mean'])} on the null") in README
    assert (f"(the TCN with the same setup: {s3(TCN_DEV['cnn_minus_closure_real']['mean'])} and "
            f"{s3(TCN_DEV['cnn_minus_closure_null']['mean'])})") in README


def test_test_period_result():
    assert (f"it beat OU by {s3(mean(DIFF['cnn minus closure, real']))} on real data and "
            f"{s3(mean(DIFF['cnn minus closure, null']))} on the null") in README
    d = DIFF["cnn real minus null, given trend"]
    assert f"its real minus null is {s3(mean(d))} ({interval(d)})" in README
    assert PICK["verdict"]["counts"] is False and "**it does not count**" in README
    assert PICK["verdict"]["beats_null_given_trend"] is False


def test_check_day_one():
    m0, m1 = ORIG["model"]["real_minus_null"], DAY1["model"]["real_minus_null"]
    assert f"falls from {s3(m0['mean'])} to {s3(m1['mean'])} ({interval(m1)})" in README
    # the same for the OU closure baseline (for OU alike)
    assert s3(DAY1["closure"]["real_minus_null"]["mean"]) == s3(m1["mean"])


def test_check_demean():
    a, b = ORIG["model_minus_closure"], DEMEAN["model_minus_closure"]
    assert f"halves ({s3(a['real']['mean'])} to {s3(b['real']['mean'])})" in README
    assert 0.4 < b["real"]["mean"] / a["real"]["mean"] < 0.6
    assert 0.4 < b["sign_flip"]["mean"] / a["sign_flip"]["mean"] < 0.6          # on real and null alike
    assert f"real minus null is unchanged ({s3(DEMEAN['model']['real_minus_null']['mean'])})" in README


def test_check_attribution():
    corr = CHK["profile_correlations"]["cnn:screen_al:real vs cnn:screen_al:sign_flip"]
    assert f"correlate {corr:.2f}" in README
    A = CHK["attribution"]
    last5 = {k: sum(A[f"cnn:screen_al:{k}"]["by_lag"][:5]) / sum(A[f"cnn:screen_al:{k}"]["by_lag"]) for k in ("real", "sign_flip")}
    assert f"the last 5 days carry {last5['real']:.0%} of the attribution on real data and {last5['sign_flip']:.0%} on the null" in README


def test_hmm_crsp():
    r = pd.read_csv(ROOT / "results" / "narrative" / "route" / "hmm_crsp_rule.csv").iloc[0]
    n = int(r.stocks)
    assert f"on {n} CRSP residual spreads" in README
    assert f"in {int(r.better_than_ar1_garch)} of {n} stocks" in README
    assert f"in {int(r.better_than_ar1_tgarch)} of {n}." in README


def test_hmm_pairs_match_the_procedure_notebook():
    nb = json.loads((ROOT / "notebooks" / "hmm_procedure" / "hmm_procedure.ipynb").read_text(encoding="utf-8"))
    out = "".join("".join(o.get("data", {}).get("text/plain", [])) for c in nb["cells"] if c["cell_type"] == "code"
                  for o in c.get("outputs", []))
    assert "after the drop rules: the test set          42" in out and "On 42 stock pairs" in README
    assert "AR(1)+GARCH  log_score     42         0.524" in out and "52% and 0% (interval up to 6%)" in README
    assert "Student t AR(1)+GARCH  log_score     42         0.000 -0.000  0.061" in out


def num(nb, key):
    from evidence_numbers import numbers
    return numbers(nb)[key].replace("-", "−")


EVIDENCE = [
    ("E3", "k_mp_med", "with $k = {}$ factors"),
    ("E0", "pw_c_80", "a constant OU share of about {} in a fifth of stocks is detected 80% of the time"),
    ("E0", "pw_p_80", "and about {} through the PCA pipeline"),
    ("E2", "gap252_det", "(skill gap {} at 252 day windows"),
]


@pytest.mark.parametrize("nb,key,template", EVIDENCE, ids=[f"{c[0]}:{c[1]}" for c in EVIDENCE])
def test_evidence_number(nb, key, template):
    assert template.format(num(nb, key)) in README


def test_universe_and_split_settings():
    from residual_reversion import config
    src = (ROOT / "residual_reversion" / "config.py").read_text(encoding="utf-8")
    assert 'top: float = 0.25' in src and "the top 25% of US common stocks" in README
    assert 'start: str = "1999-' in src and "delisted stocks included, 1999 to 2025" in README
    assert 'val_end: str = "2018-12-31"' in src and "development to 2018, test from 2019" in README
    assert config is not None
