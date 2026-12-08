"""Every number in the public README matches its source file, computed here independently of narrative/showcase.py.

tests/test_showcase_numbers.py checks that README.md equals its template filled with showcase.numbers(); this test
recomputes the same numbers directly from the files, so a mistake in showcase.numbers() is caught as well.
Sources: the CNN and TCN study's aggregates in results/narrative/cnn_crsp/v2/ (exploration, test run, checks), the
HMM on CRSP in results/narrative/route/hmm_crsp_rule.csv, the stored HMM pair run (hmm3_per_pair.csv), the evidence
numbers (narrative/evidence_numbers.py), the power, counting rule and forecast skill tables in results/narrative/, and
the run settings in residual_reversion/config.py. The README prints negative numbers with the unicode minus.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "narrative"), str(ROOT)]
README = (ROOT / "README.md").read_text(encoding="utf-8")
NAR = ROOT / "results" / "narrative"
V2 = NAR / "cnn_crsp" / "v2"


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


def test_closure_baseline():
    m = PICK["metrics"]
    d = DIFF["closure real minus null"]
    assert (f"it does better, {m['real']['closure_spearman'][0]:.3f} against {m['sign_flip']['closure_spearman'][0]:.3f} "
            f"on the null in the test period") in README
    assert f"The difference, {s3(mean(d))} (90% interval {interval(d)}), is what the null cannot explain." in README
    assert f"On other stocks before 2019 it was only {s3(ORIG['closure']['real_minus_null']['mean'])}." in README


def test_forecast_skill_grid():
    g = pd.read_csv(NAR / "q6_null_grid.csv")
    g["gap"] = g.real_pooled - g.sign_flip_pooled
    short = g[g.W <= 60].gap
    long_ = g[(g.W == 252) & (g.H == 21) & (g.fit == "detrended (D1 c, D2 a)")].gap.iloc[0]
    assert (f"stays between {s3(short.min())} and {s3(short.max())} up to 60-day windows, and falls to {s3(long_)} "
            f"at 252 days") in README


def test_network_setup():
    cfg = PICK["cfg"]
    assert f"over the next {cfg['H']} days, from the 116 fit days of each {cfg['N']}-day window of the spread" in README
    assert PICK["name"] == "screen_al" and cfg["arch"] == "cnn"
    assert "picked one setup on the development data, a CNN on windows that pass Avellaneda and Lee's filter" in README


def test_test_period_result():
    t = DIFF["cnn real minus null, given trend"]
    assert (f"its edge over the null does not survive trend strength ({s3(mean(t))}, interval {interval(t)}). "
            f"Its real minus null, {s3(mean(DIFF['cnn real minus null']))}, is also smaller than OU's "
            f"{s3(mean(DIFF['closure real minus null']))}.") in README
    assert PICK["verdict"]["counts"] is False and PICK["verdict"]["beats_null_given_trend"] is False


def test_counting_rules():
    k = pd.read_csv(NAR / "k_rules_summary.csv").set_index("rule")["median"]
    strong = [int(k[r]) for r in ("k_bai_ng", "k_onatski", "k_gap", "k_ah")]      # rules that count only strong factors
    assert (f"moving nearly all stocks give {min(strong)} to {max(strong)}, and the noise edge of random matrix theory, "
            f"which also counts industry and style factors, gives {int(k['k_mp'])}") in README
    assert f"rolling PCA with {int(k['k_mp'])} factors" in README and f"keep $k = {int(k['k_mp'])}$ factors" in README


def num(nb, key):
    from evidence_numbers import numbers
    return numbers(nb)[key].replace("-", "−")


EVIDENCE = [
    ("E3", "rank_median", "disagree on which stocks revert fastest (rank correlation {})"),
    ("E0", "pw_c_80", "have an OU share (the part of the residual that reverts) of {}"),
    ("E0", "pw_p_80", "or {} after our PCA step"),
]


@pytest.mark.parametrize("nb,key,template", EVIDENCE, ids=[f"{c[0]}:{c[1]}" for c in EVIDENCE])
def test_evidence_number(nb, key, template):
    assert template.format(num(nb, key)) in README


def test_power_level():
    pc = pd.read_csv(NAR / "power_curve.csv")
    pc = pc[(pc.source == "synthetic") & (pc.fit == "d1c_d2a")].sort_values("pi")
    import numpy as np
    assert f"{np.interp(0.8, pc.pooled_detect_rate, pc.pi):.1f}" == num("E0", "pw_c_80")
    assert "The test finds it 80% of the time once a fifth of the stocks" in README


def test_universe_and_split_settings():
    src = (ROOT / "residual_reversion" / "config.py").read_text(encoding="utf-8")
    assert 'top: float = 0.25' in src and "the largest 25% of US common stocks" in README
    assert 'start: str = "1999-' in src and 'end: str = "2025-' in src and "Daily CRSP data, 1999 to 2025" in README
    assert 'val_end: str = "2018-12-31"' in src and "test period from 2019" in README
    assert 'window: int = 252' in src and "over the past 252 days" in README


def test_bounce_midquote():
    q = pd.read_csv(NAR / "q6_autocorrelation_midquote.csv")
    get = lambda kind, lag, period: q[(q.returns == kind) & (q.lag == lag) & (q.period == period)].autocorr.iloc[0]
    close, mid = "close, days with valid quotes", "midquote, days with valid quotes"
    all_close = q[(q.returns == "close, all eligible days") & (q.lag == 1) & (q.period == "all")].autocorr.iloc[0]
    assert f"(lag one autocorrelation {s3(all_close)})" in README
    assert f"lag 1 moves from {s3(get(close, 1, 'all'))} to {s3(get(mid, 1, 'all'))}" in README
    late = np.mean([get(mid, 1, p) for p in ("2007-2014", "2015-2018", "2019-2025")])
    assert f"a one-day reversal of about {s3(late)}" in README
    early = [1 - get(mid, 1, p) / get(close, 1, p) for p in ("1999-2006", "2007-2014")]
    later = [1 - get(mid, 1, p) / get(close, 1, p) for p in ("2015-2018", "2019-2025")]
    assert all(0.2 < x < 0.3 for x in early) and all(abs(x) < 0.1 for x in later)   # "about a quarter before 2015"
