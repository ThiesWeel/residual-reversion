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
README = (ROOT / "WRITEUP.md").read_text(encoding="utf-8")   # the full write-up, which was the README until 27 December 2026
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
    assert f"The difference, {s3(mean(d))}, the closure edge, is what the null cannot explain." in README
    assert f"Resampling test months gives a 90% interval of {interval(d)}" in README
    ci = pd.read_csv(NAR / "closure_stock_interval.csv").set_index("bootstrap")
    assert np.allclose(ci.gap, mean(d), atol=5e-4)
    st, both = ci.loc["stocks"], ci.loc["stocks and months"]
    assert f"and resampling stocks {s3(st.lo90)} to {s3(st.hi90)}, but resampling both gives {s3(both.lo90)} to {s3(both.hi90)}" in README
    assert both.lo90 < 0 < both.hi90                      # the rule fixed before the run (C1) applies
    assert "not distinguishable from 0 once stocks and months are both resampled" in README
    assert f"On other stocks before 2019 it was only {s3(ORIG['closure']['real_minus_null']['mean'])}." in README


def test_forecast_skill_grid():
    g = pd.read_csv(NAR / "q6_null_grid_19.csv")
    g["gap"] = g.real_pooled - g.null_mean
    short = g[g.W <= 60].gap
    long_ = g[(g.W == 252) & (g.H == 21) & (g.fit == "detrended (D1 c, D2 a)")].gap.iloc[0]
    assert (f"stays between {s3(short.min())} and {s3(short.max())} up to 60-day windows and falls to {s3(long_)} "
            f"at 252 days") in README
    above, below = int((g.p_above <= 0.05).sum()), int((g.p_below <= 0.05).sum())
    assert len(g) == 24 and (g.draws == 19).all()
    assert f"real is above all of them in {above} of 24 combinations" in README
    assert f"below all of them in {below}, including every 252-day fit" in README
    assert (g[g.W == 252].p_below <= 0.05).all()
    assert f"and in between in {24 - above - below}" in README
    raw, det = "no detrending", "detrended (D1 c, D2 a)"
    cells = lambda m: {(r.W, r.H, r.fit) for r in g[m].itertuples()}      # each cell the README names, by name
    assert cells(g.p_above <= 0.05) == {(30, 21, raw), (60, 21, raw), (60, 1, det)}
    assert "(30 and 60-day fits forecasting 21 days without a trend term, and 60-day fits forecasting 1 day with one)" in README
    assert cells(g.p_below <= 0.05) == ({(252, h, f) for h in (1, 5, 21) for f in (raw, det)}
                                        | {(126, 5, raw), (126, 5, det), (126, 21, det), (60, 5, raw)})
    assert ("(every 252-day fit, 126-day fits forecasting 5 days, or 21 days with a trend term, and 60-day fits "
            "forecasting 5 days without one)") in README
    old = pd.read_csv(NAR / "q6_null_grid.csv").set_index(["W", "H", "fit"])      # the first two draws reproduce it
    assert np.allclose(g.set_index(["W", "H", "fit"]).real_pooled, old.real_pooled.loc[g.set_index(["W", "H", "fit"]).index], atol=1e-6)


def test_intercept_null_check():
    d = pd.read_csv(NAR / "null_window_intercept.csv")
    none = d[d.variant == "none"].groupby("window").pooled_z.mean()
    true = pd.read_csv(NAR / "null_window_z.csv").query("residual == 'true'").groupby("window").pooled_z.mean()
    assert len(d) == 90
    assert f"Without it $z$ moves most of the way back, to ${none[60]:+.2f}$, ${none[116]:.2f}$ and ${none[160]:.2f}$" in README
    assert (none - true).abs()[[116, 160]].min() > 2 / np.sqrt(10)    # the rule fixed before the run: not the main cause
    assert "not all the way at 116 and 160 days, so the trailing mean is part of the cause, not all of it" in README
    assert f"against the true residual's ${true[60]:+.2f}$, ${true[116]:+.2f}$ and ${true[160]:+.2f}$" in README


def test_network_setup():
    cfg = PICK["cfg"]
    assert f"over the next {cfg['H']} days, from the 116 fit days of each {cfg['N']}-day window of the spread" in README
    assert PICK["name"] == "screen_al" and cfg["arch"] == "cnn"
    assert "we picked one setup, a CNN on windows that pass a screen adapted from Avellaneda and Lee" in README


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
    ("E0", "pw_c_80", "In a one-factor market of 370 stocks the true residual gets there at {}."),
    ("E0", "pw_p_80", "about {} after our PCA step"),
]


@pytest.mark.parametrize("nb,key,template", EVIDENCE, ids=[f"{c[0]}:{c[1]}" for c in EVIDENCE])
def test_evidence_number(nb, key, template):
    assert template.format(num(nb, key)) in README


def test_power_level():
    pc = pd.read_csv(NAR / "power_curve.csv")
    pc = pc[(pc.source == "synthetic") & (pc.fit == "d1c_d2a")].sort_values("pi")
    import numpy as np
    assert f"{np.interp(0.8, pc.pooled_detect_rate, pc.pi):.1f}" == num("E0", "pw_c_80")
    assert f"In a one-factor market of 370 stocks the true residual gets there at {num('E0', 'pw_c_80')}." in README
    pp = pd.read_csv(NAR / "power_pca.csv")
    pp = pp[pp.kind == "constant"]
    at80 = {r: np.interp(0.8, g.sort_values("pi").pooled_detect_rate, g.sort_values("pi").pi) for r, g in pp.groupby("residual")}
    assert f"of about {at80['true']:.2f} on the true residual, and about {at80['pca']:.1f} after our PCA step" in README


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


def test_dickey_fuller_size():
    d = pd.read_csv(NAR / "df_ttest_size.csv").set_index("moves")
    g = d.loc["gaussian"]
    assert f"On Gaussian random walks of 60 days it passes {100 * g.pass_rate_5pct:.1f}%" in README
    excess = 6.9 - 5.0                                   # the null's pass rate in README minus the nominal 5%
    asym = 100 * g.pass_rate_5pct - 5.0
    assert f"so {asym:.1f} of the {excess:.1f} extra percentage points come from the large-sample p-values and most of the other {excess - asym:.1f} most likely from the volatility clusters" in README


def test_judge_against_dickey_fuller():
    j = pd.read_csv(NAR / "judge_vs_df_filter.csv")
    get = lambda m, sc="": j[(j.measure == m) & (j.score.fillna("") == sc)].iloc[0]
    r, df = get("rho(score, a), real windows", "R").value, get("rho(score, a), real windows", "DF").value
    assert f"(rank correlation {r:.2f} against {abs(df):.2f})" in README
    dd = get("DD")
    assert f"Real lead minus null lead is {s3(dd.value)} (90% interval {s3(dd.lo90)} to {s3(dd.hi90)} when we resample stocks;" in README
    assert not (dd.value > 0 and dd.lo90 > 0) and "it does not beat the test" in README


def test_bounce_lagged_factors():
    b = pd.read_csv(NAR / "bounce_lagged_factors.csv")
    a = b[(b.residual == "regression sample, after") & (b.lag == 1) & (b.period == "all")].iloc[0]
    assert f"leaves lag 1 at {s3(a['autocorr'])} (90% interval {s3(a['lo90'])} to {s3(a['hi90'])};" in README
    assert a["hi90"] < 0                                    # the rule fixed before the run: the bounce survives


def test_judge_reads_ou_bet_and_selection():
    d = load(NAR / "cnn_assess" / "search" / "inside.json")
    real, null = (d[k]["share_of_output_explained"]["bet (closure, gap, phi)"] for k in ("base_real", "base_sign_flip"))
    assert f"which explain {real:.0%} of it on real data and {null:.0%} on the null" in README
    j = pd.read_csv(NAR / "judge_vs_df_filter.csv")
    best = lambda sc: j[(j.measure == "closure ranking, best half of real windows") & (j.score == sc)].value.iloc[0]
    every = j[j.measure == "closure ranking, all real windows"].value.iloc[0]
    assert (f"OU's closure ranking rises from {every:.3f} (all windows) to {best('R'):.3f} with the judge trained on real data" in README
            and f"and to {best('N'):.3f} with the one trained on the null" in README)



def test_dickey_fuller_power():
    d = pd.read_csv(NAR / "df_power.csv")
    get = lambda w, phi, col: d[(d.window == w) & np.isclose(d.phi, phi)][col].iloc[0]
    assert (f"$T(\\hat\\phi - 1) < {get(60, 0.9, 'bar_5pct'):.1f}$, that is when "
            f"$\\hat\\phi < {get(60, 0.9, 'phi_hat_bar'):.2f}$") in README
    assert f"$-{abs(get(60, 1.0, 'mean_T_bias')):.1f}$ on 60-day windows" in README
    assert round(1 / get(60, 0.9, "reject_rate")) == 5 and round(1 / get(60, 0.95, "reject_rate")) == 10
    assert "about 1 time in 5" in README and "about 1 time in 10" in README
    assert (f"With 116 and 160 days it detects the $\\phi = 0.9$ spread {get(116, 0.9, 'reject_rate'):.0%} and "
            f"{get(160, 0.9, 'reject_rate'):.0%} of the time") in README


def test_eligibility_condition():
    e = pd.read_csv(NAR / "eligibility_window_check.csv")
    lost = e[(e.part == "test") & (e.what == "windows, real")].share_lost_to_rule.iloc[0]
    assert f"That drops {lost:.1%} of the test windows" in README
    g = e[(e.part == "test") & (e.bootstrap == "months")].set_index("what").gap
    assert (f"the closure edge is {s3(g['closure gap, universe through the last fit day'])} instead of "
            f"{s3(g['closure gap, published rule'])}") in README


def test_dickey_fuller_filter_pass_rates():
    q = pd.read_csv(NAR / "q7_gated.csv")
    a = q[(q.gate == "adf") & (q.period == "all") & (q.fit == "detrended (D1 c, D2 a)")].set_index("kind").pass_rate
    assert f"it passes {100 * a['sign_flip']:.1f}% of null windows instead of 5%" in README
    assert f"Real windows pass only slightly more often than null windows ({100 * a['real']:.1f}% against {100 * a['sign_flip']:.1f}%)" in README


def test_synthetic_null_z():
    z = pd.read_csv(NAR / "null_window_z.csv")
    m = z[z.residual == "pca"].groupby("window").pooled_z.mean()
    assert f"is ${m[60]:.2f}$, ${m[116]:.2f}$ and ${m[160]:.2f}$ at 60, 116 and 160 days" in README


def test_paired_test_confirmations():
    S = NAR / "cnn_assess" / "search"
    hold, early, late = (load(S / f) for f in ("confirm_paired_cnn.json", "confirm_early_cnn_base.json", "confirm_late_cnn.json"))
    h = hold["d_on_real"]
    assert f"It held at {s3(h['value'])} ({s3(h['ci90'][0])} to {s3(h['ci90'][1])}) on {hold['n_stocks']['real']} stocks no model had seen" in README
    for d, period in ((early, "1985 to 1998"), (late, "2019 to 2025")):
        e = d["ensemble"]
        assert (f"{s3(e['d_on_real'])} ({s3(e['d_on_real_ci90'][0])} to {s3(e['d_on_real_ci90'][1])}) on "
                f"{d['n_windows']['real']:,} windows of {d['n_stocks']['real']:,} stocks from {period}") in README
    seeds = load(S / "confirm_paired_cnn_seeds.json")["d_on_real_by_seed"]
    assert f"ranges from {s3(min(seeds))} to {s3(max(seeds))} on the holdout" in README
