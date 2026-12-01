"""Every number quoted in the text of the evidence notebooks, computed from results files.

Written by Claude. numbers(nb) returns {name: formatted string}. The notebooks render their text
through these values, and narrative/test_evidence_numbers.py recomputes them from the files and
checks that each one appears in the executed notebook's output, so no number is typed by hand.
A notebook whose inputs are missing gets only the numbers whose files exist.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAR = ROOT / "results" / "narrative"
RES = ROOT / "results"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def _try(fn, out):
    try:
        out.update(fn())
    except FileNotFoundError:
        pass


def _csv(p):
    return pd.read_csv(p)


def e1():
    out = {}

    def label_null():
        t = _csv(NAR / "poc_label_null.csv").set_index("setting")
        rw = t[(t.index == "random walk")].set_index("window")
        return {"rw60_pass": pct(rw.loc[60, "pass_rate_0.03"]), "rw126_pass": pct(rw.loc[126, "pass_rate_0.03"]),
                "rw252_pass": pct(rw.loc[252, "pass_rate_0.03"]),
                "ff_pass": pct(t.loc["PoC Fama-French portfolio windows", "pass_rate_0.03"]),
                "stock_pass": pct(t.loc["PoC stock windows", "pass_rate_0.03"]),
                "rw126_median": f3(rw.loc[126, "label_q50"]),
                "ff_median": f3(t.loc["PoC Fama-French portfolio windows", "label_q50"])}

    def invariance():
        i = _csv(NAR / "poc_label_invariance.csv")
        ff = i[i.data == "ff_portfolio_raw"]
        st = i[i.data == "stock_zscored_series"].iloc[0]
        return {"inv_max": f"{ff.max_abs_diff_label.max():.0e}", "inv_windows": f"{int(ff.n_windows.iloc[0]):,}",
                "inv_stock_max": f"{st.max_abs_diff_label:.0e}"}

    def control():
        p = _csv(NAR / "poc_positive_control.csv")
        p = p[p.phi != "all"].astype({"phi": float}).set_index("phi")
        return {"pc08_share": pct(p.loc[0.8, "share_ou_better_label_rel_mae"], 0), "pc10_share": pct(p.loc[1.0, "share_ou_better_label_rel_mae"], 0),
                "pc08_gain": f3(p.loc[0.8, "mean_label_rel_mae"]), "pc10_gain": f3(p.loc[1.0, "mean_label_rel_mae"])}

    def deciles():
        d = _csv(NAR / "poc_q5_deciles.csv")
        g = lambda s, dec: d[(d.kind == "ff") & (d["sample"] == s) & (d.by == "cnn") & (d.decile == dec)]["mean"].iloc[0]
        s = _csv(NAR / "poc_q5_summary.csv").set_index(["kind", "sample"])
        return {"dec1_real": f3(g("real", 1)), "dec10_real": f3(g("real", 10)), "dec10_flip": f3(g("sign_flip", 10)),
                "dec10_drift": f3(g("drift_preserving", 10)), "real_share_better": pct(s.loc[("ff", "real"), "share_ou_better"], 0),
                "real_mean_beyond": f3(s.loc[("ff", "real"), "mean_beyond"])}

    def honest():
        h = _csv(NAR / "poc_honest_label.csv")
        r = h[(h.metric == "label_rel_mae") & (h.H == 21)].set_index("sample")
        return {"honest_real": f3(r.loc["real", "spearman_honest_label_yearly_mean"]),
                "honest_null": f3(r.loc["sign_flip", "spearman_honest_label_yearly_mean"]),
                "label_real": f3(r.loc["real", "spearman_label_yearly_mean"])}

    def trends():
        t = _csv(NAR / "poc_q5_trend_test.csv")
        g = lambda k, n: t[(t.kind == k) & (t.W == 126) & (t["null"] == n) & (t["sample"] == "real")].iloc[0]
        s = _csv(NAR / "poc_q5_summary.csv").set_index(["kind", "sample"])
        return {"ff_flip126": pct(g("ff", "sign_flip").share_above), "ff_drift126": pct(g("ff", "drift_preserving").share_above),
                "st_flip126": pct(g("stocks", "sign_flip").share_above),
                "sp_ff_real": f3(s.loc[("ff", "real"), "spearman_cnn_beyond"]), "sp_ff_flip": f3(s.loc[("ff", "sign_flip"), "spearman_cnn_beyond"]),
                "sp_ff_drift": f3(s.loc[("ff", "drift_preserving"), "spearman_cnn_beyond"]),
                "sp_st_real": f3(s.loc[("stocks", "real"), "spearman_cnn_beyond"]), "sp_st_flip": f3(s.loc[("stocks", "sign_flip"), "spearman_cnn_beyond"])}

    def cnn_vs_lr():
        txt = (NAR / "route" / "poc_summary.md").read_text(encoding="utf-8")
        import re
        get = lambda k: float(re.search(rf"\| {k}\s*\|\s*([0-9.+-]+)", txt).group(1))
        return {"cnn_auc": f3(get("CNN AUC @ 0.03")), "lr_auc": f3(get("LR baseline AUC"))}

    def oos():
        m = _csv(NAR / "cnn_oos" / "metrics.csv")
        d = _csv(NAR / "cnn_oos" / "differences.csv").set_index(["variant", "comparison", "metric"])
        v = _csv(NAR / "cnn_oos" / "verdict.csv").set_index("variant")
        g = m.set_index(["variant", "sample", "model", "metric"])
        out = {"oos_test": f"{int(g.loc[('v1', 'real', 'cnn', 'spearman'), 'test_windows']):,}",
               "oos_months": f"{int(g.loc[('v1', 'real', 'cnn', 'spearman'), 'months'])}",
               "oos_counts": "no variant" if not v.cnn_counts.any() else ", ".join(v.index[v.cnn_counts])}
        for var in ("v1", "v2", "v3"):
            for smp, sk in (("real", "r"), ("sign_flip", "n")):
                for mod, mk in (("cnn", "cnn"), ("baseline1", "b1"), ("baseline2", "b2")):
                    out[f"oos_{var}_{sk}_{mk}"] = f3(g.loc[(var, smp, mod, "spearman"), "value"])
                out[f"oos_{var}_{sk}_cnn_auc"] = f3(g.loc[(var, smp, "cnn", "auc"), "value"])
            for comp, ck in (("cnn_minus_baseline1", "d1"), ("cnn_minus_baseline2", "d2"), ("cnn_real_minus_null", "dn")):
                r = d.loc[(var, comp, "spearman")]
                out[f"oos_{var}_{ck}"] = f3(r.value)
                out[f"oos_{var}_{ck}_lo"] = f3(r.lo90)
                out[f"oos_{var}_{ck}_hi"] = f3(r.hi90)
        f = _csv(NAR / "cnn_oos" / "filter.csv").set_index(["sample", "kind"])
        t = _csv(NAR / "cnn_oos" / "trend_partial.csv").set_index(["variant", "statistic", "sample"])
        for var in ("v1", "v3"):
            for st, sk in (("cnn_partial_given_trend", "cp"), ("trend_spearman", "tr"), ("baseline2_no_trend_partial_given_trend", "b2p")):
                for smp, mk in (("real", "r"), ("sign_flip", "n"), ("real_minus_null", "d")):
                    r = t.loc[(var, st, smp)]
                    out[f"oos_{var}_{sk}_{mk}"] = f3(r.value)
                    out[f"oos_{var}_{sk}_{mk}_lo"] = f3(r.lo90)
                    out[f"oos_{var}_{sk}_{mk}_hi"] = f3(r.hi90)
        dc = _csv(NAR / "cnn_oos" / "trend_deciles.csv").set_index(["variant", "sample", "decile"])
        for smp, mk in (("real", "r"), ("sign_flip", "n")):
            out[f"oos_v1_dec1_{mk}"] = f3(dc.loc[("v1", smp, 1), "mean_target"])
            out[f"oos_v1_dec10_{mk}"] = f3(dc.loc[("v1", smp, 10), "mean_target"])
        out["oos_f_real_ff"] = pct(f.loc[("real", "ff"), "share_passing"])
        out["oos_f_rw_ff"] = pct(f.loc[("real", "ff"), "share_passing_matched_random_walks"])
        return out

    for fn in (label_null, invariance, control, deciles, honest, trends, cnn_vs_lr, oos):
        _try(fn, out)
    return out


def e3():
    out = {}

    def dep():
        s = _csv(NAR / "dependence_pairs_summary.csv")
        s = s[(s.period == "all") & (s.W == 60)]
        d = s[s.fit == "d1c"]
        return {"rank_median": f2(d.rank_corr_b.median()), "rank_min": f2(d.rank_corr_b.min()), "rank_max": f2(d.rank_corr_b.max()),
                "same_signal": f2(d.signal_same.median())}

    def r2():
        r = _csv(NAR / "resid_r2_crsp.csv")
        g = r[(r.stat == "rank_corr_phi") & (r.a == "pca18") & (r.b == "market")].set_index("data")
        return {"r2_real_diff": f3(g.loc["crsp real", "diff"]), "r2_null_diff": f3(g.loc["crsp sign_flip", "diff"])}

    def rules():
        f = RES / "dependence_spectrum.csv"
        if f.exists():
            sp = _csv(f)
            med = {r: sp[r].median() for r in ("k_mp", "k_ah", "k_gap")}
        else:   # the daily series is not public (WRDS rule); its aggregate is (results/narrative/k_rules_summary.csv)
            med = _csv(NAR / "k_rules_summary.csv").set_index("rule")["median"]
        return {"k_mp_med": f"{med['k_mp']:.0f}", "k_ah_med": f"{med['k_ah']:.0f}", "k_gap_med": f"{med['k_gap']:.0f}"}

    for fn in (dep, r2, rules):
        _try(fn, out)
    return out


def e4():
    out = {}

    def hero():
        m = _csv(NAR / "dependence_agreement_monthly.csv")
        g = m[m.W == 60].groupby("kind").rank_corr_b.mean()
        return {"between": f2(g["between methods, detrended"]), "same": f2(g["same method, with and without detrending"])}

    def t3():
        t = _csv(NAR / "trend_t3_crsp.csv")
        r = t[(t.stat == "z_gamma") & (t["null"] == "sign_flip") & (t.data == "real")].set_index("W")
        return {"t3_60": pct(r.loc[60, "share_above"]), "t3_126": pct(r.loc[126, "share_above"]),
                "t3_60_lo": pct(r.loc[60, "lo90"]), "t3_60_hi": pct(r.loc[60, "hi90"])}

    def t2():
        t = _csv(NAR / "trend_t2_phi.csv")
        o = t[t.data == "calibrated/positive/oracle"].set_index("fit")
        rw = t[t.data == "pure random walk"].set_index("fit")
        return {"bias_none": f2(o.loc["none", "bias"]), "bias_trend": f2(o.loc["trend", "bias"]),
                "rw_none": pct(rw.loc["none", "share_admissible"], 0), "rw_trend": pct(rw.loc["trend", "share_admissible"], 0)}

    def t6c():
        f = _csv(NAR / "trend_t6c_fingerprint.csv")
        r = f[(f.kind == "real") & (f.spec == "market")].set_index("term")
        return {"fp_coef": f2(r.loc["beta_x_cum_mkt", "coef"]), "fp_share": pct(r.share_drift_variance_explained.iloc[0], 2)}

    for fn in (hero, t3, t2, t6c):
        _try(fn, out)
    return out


def e5():
    out = {}

    def gains():
        r = _csv(NAR / "env_models_pca18_d1c_d2a.csv").set_index("model")
        n = _csv(NAR / "env_models_pca18_null_d1c_d2a.csv").set_index("model")
        return {"gain_real": f2(r.loc["c", "gain_vs_b_pct"]), "gain_null": f2(n.loc["c", "gain_vs_b_pct"]),
                "gain_real_lo": f2(r.loc["c", "gain_lo_pct"]), "gain_real_hi": f2(r.loc["c", "gain_hi_pct"]),
                "gain_null_lo": f2(n.loc["c", "gain_lo_pct"]), "gain_null_hi": f2(n.loc["c", "gain_hi_pct"])}

    def theta():
        m = pd.read_csv(NAR / "env_meta_pca18_d1c_d2a.csv", index_col=0).iloc[:, 0]
        m0 = pd.read_csv(NAR / "env_meta_pca18.csv", index_col=0).iloc[:, 0]
        return {"theta_d1c": f3(m["theta"]), "theta_none": f3(m0["theta"])}

    for fn in (gains, theta):
        _try(fn, out)
    return out


def e7():
    out = {}

    def pairs():
        p = _csv(NAR / "pairs_reversal_check.csv")
        p = p[p.train_size == 504]
        return {"lgb_auc": f2(p.lgb_all_auc.mean()), "mom_auc": f2(p.momentum_1d_auc.mean()),
                "hedged_auc": f2(p.hedged_reversal_1d_auc.mean()), "beta_share": pct(p.beta_share.mean(), 0)}

    def coint():
        c = _csv(NAR / "route" / "coint_screen_counts.csv").set_index("test")
        r = _csv(NAR / "route" / "coint_summary.csv")
        return {"coint_pass": f"{int(c.loc['coint_pass', 'pairs_passing'])}", "coint_screened": f"{int(c.loc['coint_pass', 'pairs_screened'])}",
                "coint_valid_min": pct(r.frac_valid.min(), 0), "coint_valid_max": pct(r.frac_valid.max(), 0)}

    def hmm():
        s = _csv(NAR / "route" / "hmm_summary.csv")
        v = _csv(NAR / "route" / "hmm_verdicts.csv")
        g = s[(s.step == 63) & (s.hmm == "hmm") & (s.variant == "a") & (s.metric == "log_score")].set_index("baseline")
        vv = v[(v.hmm == "hmm") & (v.metric == "log_score")].iloc[0]
        c = s[(s.step == 63) & (s.hmm == "hmm") & (s.variant == "a") & (s.metric == "crps")].set_index("baseline")
        if bool(vv.robust):
            verdict = "the log score gain is robust by the pre-registered rule, and not drift following."
        elif bool(vv.drift_following_variant_a) or bool(vv.drift_following_variant_b):
            verdict = "the gain is drift following by the pre-registered rule."
        else:
            verdict = "inconclusive by the pre-registered rule (neither robust nor drift following)."
        return {"hmm_ls_ar1": pct(g.loc["ar1_garch", "share_hmm_better_bh"], 0),
                "hmm_ls_trend": pct(g.loc["ar1_trend_garch", "share_hmm_better_bh"], 0),
                "hmm_ls_lm": pct(g.loc["ar1_localmean_garch", "share_hmm_better_bh"], 0),
                "hmm_pairs": f"{int(g.loc['ar1_garch', 'pairs'])}", "hmm_verdict": verdict,
                "hmm_crps_ar1": pct(c.loc["ar1_garch", "share_hmm_better_bh"], 0),
                "hmm_crps_rw": pct(c.loc["rw_garch", "share_hmm_better_bh"], 0)}

    def cnn():
        txt = (NAR / "route" / "poc_summary.md").read_text(encoding="utf-8")
        import re
        get = lambda k: float(re.search(r"\| " + re.escape(k) + r"\s*\|\s*([0-9.+-]+)", txt).group(1))
        return {"cnn_auc": f3(get("CNN AUC @ 0.03")), "lr_auc": f3(get("LR baseline AUC"))}

    def data():
        q = _csv(NAR / "route" / "pairs_data_quality.csv")
        c = _csv(NAR / "route" / "pairs_composition.csv")
        h = q[q.hmm]
        f = h["flags"].fillna("")
        hc = c[c.hmm]
        legs = pd.concat([hc.ticker_a, hc.ticker_b]).value_counts()
        multi = set(legs[legs > 1].index)
        shared = int(sum((a in multi) or (b in multi) for a, b in zip(hc.ticker_a, hc.ticker_b)))
        from evidence_pairs import BROAD
        sectors = hc.industry_a.map(BROAD).fillna("share classes").nunique()
        screen_rows = int(_csv(Path(__file__).resolve().parents[2] / "Cointegration-Algorithm" / "data" / "parquets"
                               / "coint_flags.csv").coint_pass.astype(bool).sum())
        lay = q[q.layer]
        test_in_screen = np.mean([pd.Timestamp(r.end) <= pd.Timestamp(c.set_index("pair").loc[r.pair, "end_date"]) and
                                  pd.Timestamp(r.hmm_test_start) >= pd.Timestamp(c.set_index("pair").loc[r.pair, "start_date"])
                                  for r in h.itertuples()])
        return {"dq_pairs": f"{len(h)}", "dq_rows": f"{screen_rows}", "dq_flagged": f"{int((f != '').sum())}",
                "dq_low_beta": f"{int(f.str.contains('barely co-move').sum())}",
                "dq_stale": f"{int(f.str.contains('stale').sum())}",
                "dq_reversed": f"{int(f.str.contains('reversed').sum())}",
                "dq_missing_max": f"{int(h.missing_days.max())}",
                "dq_start_min": str(h.start.min()), "dq_start_max": str(h.start.max()),
                "dq_test_min": str(h.hmm_test_start.min()), "dq_test_max": str(h.hmm_test_start.max()),
                "dq_whole": f"{int(((h.first_a == h.first_b) & (h.last_a == h.last_b) & (h.nan_a + h.nan_b == 0)).sum())}",
                "dq_test_in_screen": pct(test_in_screen, 0),
                "dq_sectors": f"{sectors}", "dq_multi_tickers": f"{len(multi)}", "dq_shared_pairs": f"{shared}",
                "dq_layer_in_screen": f"{int((c.layer & c.hmm).sum())}", "dq_layer_pairs": f"{int(c.layer.sum())}",
                "dq_layer_flagged": f"{int((lay['flags'].fillna('') != '').sum())}"}

    def hmm3():
        s = _csv(NAR / "route" / "hmm3_summary.csv")
        r = _csv(NAR / "route" / "hmm3_rule.csv").set_index("variant")
        c = _csv(NAR / "route" / "clean_screen.csv")
        nu = _csv(NAR / "route" / "hmm3_nu.csv").set_index("variant")
        g = s[(s.hmm == "hmm")].set_index(["variant", "baseline", "metric"])
        old = set(_csv(NAR / "route" / "hmm_pairs.csv").pair)
        el = c[c.eligible.astype(bool)]
        tst = c[c.test_set.fillna(False).astype(bool)]
        out = {"h3_candidates": f"{len(c)}", "h3_eligible": f"{len(el)}", "h3_pass": f"{int(el.screen_pass.astype(bool).sum())}",
               "h3_pairs": f"{len(tst)}", "h3_overlap": f"{len(old & set(tst.pair))}", "h3_overall": r.overall.iloc[0],
               "h3_counting_a": f"{int(r.loc['a', 'pairs_counting'])}", "h3_counting_b": f"{int(r.loc['b', 'pairs_counting'])}",
               "h3_nu_a": f"{nu.loc['a', '50%']:.1f}", "h3_nu_b": f"{nu.loc['b', '50%']:.1f}"}
        for v in ("a", "b"):
            out[f"h3_ls_ar1_{v}"] = pct(g.loc[(v, "ar1_garch", "log_score"), "share_hmm_better_bh"], 0)
            out[f"h3_ls_t_{v}"] = pct(g.loc[(v, "ar1_tgarch", "log_score"), "share_hmm_better_bh"], 0)
            out[f"h3_ls_t_hi_{v}"] = pct(g.loc[(v, "ar1_tgarch", "log_score"), "share_hi90"], 0)
            out[f"h3_ls_t_worse_{v}"] = pct(g.loc[(v, "ar1_tgarch", "log_score"), "share_hmm_worse_bh"], 0)
            out[f"h3_ls_t_lift_{v}"] = f3(g.loc[(v, "ar1_tgarch", "log_score"), "median_lift"])
            out[f"h3_crps_rw_{v}"] = pct(g.loc[(v, "rw_garch", "crps"), "share_hmm_better_bh"], 0)
        return out

    for fn in (pairs, coint, hmm, cnn, data, hmm3):
        _try(fn, out)
    return out


def e0():
    out = {}

    def recovery():
        r = _csv(NAR / "e0_recovery.csv")
        g = r.set_index(["loadings", "k"]).corr_median
        k0 = int(r.k_true.iloc[0])
        best = r[r.loadings == "fixed"].sort_values("corr_median").k.iloc[-1]
        return {"rec_true_fixed": f2(g.loc[("fixed", k0)]), "rec_true_drift": f2(g.loc[("drifting", k0)]),
                "rec_k1": f2(g.loc[("fixed", r.k.min())]), "rec_kmax": f2(g.loc[("fixed", r.k.max())]),
                "rec_kmax_k": f"{int(r.k.max())}", "k_true": f"{k0}", "rec_best_k": f"{int(best)}",
                "e0_T": f"{int(r['T'].iloc[0])}", "e0_N": f"{int(r.N.iloc[0])}"}

    def vr():
        v = _csv(NAR / "e0_vr.csv")
        base = v[v.ou_share == 0].set_index("q")
        g = v[v.ou_share == 0.4].set_index("q")
        q = 20
        kept = (base.vr_pipeline - g.vr_pipeline) / (base.vr_true - g.vr_true)
        return {"vr_theory_04_20": f2(g.loc[q, "vr_theory"]), "vr_true_04_20": f2(g.loc[q, "vr_true"]),
                "vr_pipe_04_20": f2(g.loc[q, "vr_pipeline"]), "vr_pipe_0_20": f2(base.loc[q, "vr_pipeline"]), "vr_true_0_20": f2(base.loc[q, "vr_true"]),
                "vr_kept_04_20": pct(kept.loc[q], 0)}

    def power():
        c = _csv(NAR / "power_curve.csv")
        c = c[(c.source == "synthetic") & (c.fit == "d1c_d2a")].set_index("pi")
        p = _csv(NAR / "power_pca.csv").set_index(["kind", "residual", "pi"]).pooled_detect_rate
        return {"pw_c_0": pct(c.loc[0.0, "pooled_detect_rate"], 0), "pw_c_02": pct(c.loc[0.2, "pooled_detect_rate"], 0),
                "pw_c_04": pct(c.loc[0.4, "pooled_detect_rate"], 0), "pw_c_sims": f"{int(c.sims.iloc[0])}",
                "pw_p_true_04": pct(p.loc[("constant", "true", 0.4)], 0), "pw_p_pca_04": pct(p.loc[("constant", "pca", 0.4)], 0),
                "pw_p_pca_06": pct(p.loc[("constant", "pca", 0.6)], 0), "pw_p_ep_pca_06": pct(p.loc[("episodes", "pca", 0.6)], 0),
                "pw_p_ep_true_06": pct(p.loc[("episodes", "true", 0.6)], 0)}

    def recovery_detail():
        r = _csv(NAR / "e0_recovery.csv")
        k0 = int(r.k_true.iloc[0])
        f = r[(r.loadings == "fixed") & (r.k == k0)].iloc[0]
        d = r[r.loadings == "drifting"].iloc[0]
        c = _csv(NAR / "trend_t6d_calibration.csv")
        target = c[c.source == "crsp"].sd_yearly_change_true.iloc[0]
        return {"rec_q10": f2(f.corr_q10), "rec_q90": f2(f.corr_q90), "rec_days": f"{int(f.days)}",
                "drift": f"{d.loading_drift:.4f}", "drift_target": f2(target)}

    def vr_detail():
        v = _csv(NAR / "e0_vr.csv")
        base = v[v.ou_share == 0].set_index("q")
        kept = []
        for s in (0.2, 0.4):
            g = v[v.ou_share == s].set_index("q")
            k = ((base.vr_pipeline - g.vr_pipeline) / (base.vr_true - g.vr_true))
            kept += list(k[k.index >= 5])
        return {"vr_kept_min": pct(min(kept), 0), "vr_kept_max": pct(max(kept), 0), "vr_T": f"{int(v['T'].iloc[0])}",
                "vr_days": f"{int(v['T'].iloc[0]) - 252}"}

    def nulls():
        import evidence_synthetic as es
        n = es.null_stats()
        return {"nl_real_ac": f3(n["real_ac13"]), "nl_flip_ac": f3(n["flip_ac13"]), "nl_boot_ac": f3(n["boot_ac13"]),
                "nl_real_vr": f2(n["real_vr20"]), "nl_theory_vr": f2(n["theory_vr20"]), "nl_flip_vr": f2(n["flip_vr20"]),
                "nl_boot_vr": f2(n["boot_vr20"]), "nl_flip_vol": pct(n["flip_vol_gap"], 0), "nl_boot_vol": pct(n["boot_vol_gap"], 0)}

    def power_detail():
        from evidence_figs import wilson
        c = _csv(NAR / "power_curve.csv")
        c = c[(c.source == "synthetic") & (c.fit == "d1c_d2a")].sort_values("pi")
        p = _csv(NAR / "power_pca.csv")
        g = p[(p.kind == "constant") & (p.residual == "pca")].sort_values("pi")
        lo, hi = wilson(g.set_index("pi").loc[0.4, "pooled_detect_rate"], g.sims.iloc[0])
        h = _csv(NAR / "heterogeneity" / "synthetic_h6_detection.csv").set_index("delta")
        crsp = _csv(NAR / "power_curve.csv")
        crsp = crsp[crsp.source == "crsp"].iloc[0]
        return {"pw_c_80": f"{np.interp(0.8, c.pooled_detect_rate, c.pi):.1f}",
                "pw_p_80": f"{np.interp(0.8, g.pooled_detect_rate, g.pi):.1f}",
                "pw_c_01": pct(c.set_index("pi").loc[0.1, "pooled_detect_rate"], 0),
                "pw_p_pca_04_lo": pct(float(lo), 0), "pw_p_pca_04_hi": pct(float(hi), 0),
                "pw_p_sims": f"{int(g.sims.iloc[0])}", "pw_c_T": f"{int(c['T'].iloc[0])}", "pw_c_N": f"{int(c.N.iloc[0])}",
                "pw_crsp_stocks": f"{int(crsp.N)}", "pw_crsp_elig": f"{crsp.mean_eligible_per_day:.0f}",
                "h6_r2": f3(h.loc[1.0, "per_group_r2_cond"]), "h6_p6": pct(h.loc[1.0, "P6_knn200_minus_ridge_detect"], 0)}

    def power_regime():
        g = _csv(NAR / "power_regime" / "summary.csv").set_index(["arm", "kind", "pi_stress"])
        out = {"rg_sims": f"{int(g.loc[('true', 'switching', 0.4), 'sims'])}",
               "rg_sims0": f"{int(g.loc[('true', 'switching', 0.0), 'sims'])}"}
        for arm in ("true", "pca"):
            for st, tag in (("pooled", "u"), ("pooled_cond", "c"), ("persistence", "p")):
                out[f"rg_{arm}_fp_{tag}"] = pct(g.loc[(arm, "switching", 0.0), f"{st}_detect"], 0)
                out[f"rg_{arm}_fp_{tag}_hi"] = pct(g.loc[(arm, "switching", 0.0), f"{st}_hi90"], 0)
                for lev in (0.2, 0.4, 0.6, 0.8):
                    k = f"{int(lev * 10)}"
                    out[f"rg_{arm}_sw_{tag}_{k}"] = pct(g.loc[(arm, "switching", lev), f"{st}_detect"], 0)
                    out[f"rg_{arm}_co_{tag}_{k}"] = pct(g.loc[(arm, "constant", lev), f"{st}_detect"], 0)
            out[f"rg_{arm}_mask_stress"] = pct(g.xs((arm, "switching"), level=(0, 1)).mask_in_stress.mean(), 0)
        return out

    for fn in (recovery, vr, power, recovery_detail, vr_detail, nulls, power_detail, power_regime):
        _try(fn, out)
    return out


def e2():
    out = {}

    def grid():
        g = _csv(NAR / "q6_null_grid.csv")
        r = g[(g.W == 60) & (g.H == 5) & (g.fit == "detrended (D1 c, D2 a)")].iloc[0]
        return {"gap_flip": f3(r.gap_vs_sign_flip), "gap_block5": f3(r.gap_vs_block_flip5), "gap_block21": f3(r.gap_vs_block_flip21)}

    def ac():
        a = _csv(NAR / "q6_autocorrelation.csv")
        r = a[(a.period == "all")].set_index("lag")
        return {"ac1": f3(r.loc[1, "autocorr"]), "ac1_lo": f3(r.loc[1, "lo90"]), "ac1_hi": f3(r.loc[1, "hi90"])}

    def grid_long():
        g = _csv(NAR / "q6_null_grid.csv")
        r = g[(g.W == 252) & (g.H == 21)].set_index("fit")
        return {"gap252_det": f3(r.loc["detrended (D1 c, D2 a)", "gap_vs_sign_flip"]), "gap252_none": f3(r.loc["no detrending", "gap_vs_sign_flip"]),
                "gap252_det_b5": f3(r.loc["detrended (D1 c, D2 a)", "gap_vs_block_flip5"]),
                "gap252_det_b21": f3(r.loc["detrended (D1 c, D2 a)", "gap_vs_block_flip21"])}

    def gated():
        q = _csv(NAR / "q7_gated.csv")
        q = q[(q.period == "all") & (q.fit == "detrended (D1 c, D2 a)")].set_index(["gate", "kind"])
        return {"adf_pass_real": pct(q.loc[("adf", "real"), "pass_rate"]), "adf_pass_null": pct(q.loc[("adf", "sign_flip"), "pass_rate"]),
                "adf_skill_real": f3(q.loc[("adf", "real"), "pooled_skill"]), "adf_skill_null": f3(q.loc[("adf", "sign_flip"), "pooled_skill"])}

    def methods():
        m = _csv(NAR / "ou_by_method.csv")
        d = m[m.fit == "detrended (D1 c, D2 a)"]
        return {"method_gap_min": f3(d.gap.min()), "method_gap_max": f3(d.gap.max())}

    def power():
        p = _csv(NAR / "power_pca.csv").set_index(["kind", "residual", "pi"])
        c = _csv(NAR / "power_curve.csv")
        syn = c[(c.source == "synthetic") & (c.fit == "d1c_d2a")].set_index("pi")
        crsp = c[(c.source == "crsp") & (c.fit == "d1c_d2a") & (c.W == 60)].iloc[0]
        return {"pw_crsp_02": pct(syn.loc[0.2, "pooled_detect_rate"], 0), "pw_crsp_04": pct(syn.loc[0.4, "pooled_detect_rate"], 0),
                "pw_pca_04": pct(p.loc[("constant", "pca", 0.4), "pooled_detect_rate"], 0),
                "pw_pca_06": pct(p.loc[("constant", "pca", 0.6), "pooled_detect_rate"], 0),
                "pw_ep_pca_06": pct(p.loc[("episodes", "pca", 0.6), "pooled_detect_rate"], 0),
                "pw_ep_true_06": pct(p.loc[("episodes", "true", 0.6), "pooled_detect_rate"], 0),
                "crsp_z": f2(crsp.pooled_z), "crsp_pers_p": f2(crsp.persistence_p)}

    for fn in (grid, ac, grid_long, gated, methods, power):
        _try(fn, out)
    return out


def e6():
    out = {}

    def ep():
        e = _csv(NAR / "heterogeneity" / "crsp_primary_endpoints.csv").set_index("endpoint")
        n = _csv(NAR / "heterogeneity" / "crsp_none_primary_endpoints.csv").set_index("endpoint")
        pr = _csv(NAR / "heterogeneity" / "pairs_primary_endpoints.csv").set_index("endpoint")
        return {"n_positive": f"{int(e.positive_after_holm.sum())}", "n_endpoints": f"{len(e)}",
                "n_positive_none": f"{int(n.positive_after_holm.sum())}",
                "p6_z": f2(e.loc["P6_knn200_minus_ridge", "z"]), "p6_p": f2(e.loc["P6_knn200_minus_ridge", "p"]),
                "p4_p": f3(e.loc["P4_median_I2_stock", "p"]), "p4_holm": f2(e.loc["P4_median_I2_stock", "p_holm"]),
                "p5_none_p": f3(n.loc["P5_median_I2_year", "p"]), "p5_none_holm": f2(n.loc["P5_median_I2_year", "p_holm"]),
                "p1_real": f2(e.loc["P1_gmm_time_split_ari", "real"]), "p1_null": f2(e.loc["P1_gmm_time_split_ari", "null_mean"]),
                "p7_real": f3(e.loc["P7_ridge_r2", "real"]), "p7_null": f3(e.loc["P7_ridge_r2", "null_mean"]),
                "pairs_p7_real": f"{pr.loc['P7_ridge_r2', 'real']:.4f}", "pairs_p7_null": f"{pr.loc['P7_ridge_r2', 'null_mean']:.4f}",
                "pairs_p3_real": f"{pr.loc['P3_bh_discoveries', 'real']:.0f}", "pairs_p3_null": f"{pr.loc['P3_bh_discoveries', 'null_mean']:.1f}"}

    def control():
        d = _csv(NAR / "heterogeneity" / "synthetic_h6_detection.csv").set_index("delta")
        return {"h6_p6_d1": pct(d.loc[1.0, "P6_knn200_minus_ridge_detect"], 0), "h6_r2_d1": f3(d.loc[1.0, "per_group_r2_cond"]),
                "h6_p6_d025": pct(d.loc[0.25, "P6_knn200_minus_ridge_detect"], 0), "h6_r2_d025": f3(d.loc[0.25, "per_group_r2_cond"]),
                "h6_p7_max": pct(d.P7_ridge_r2_detect[d.index > 0].max(), 0)}

    def clusters():
        c = _csv(NAR / "heterogeneity" / "crsp_h1_clusters.csv").set_index("method")
        return {"gmm_boot_ari": f2(c.loc["gmm", "bootstrap_ari_mean"]), "km_sil": f2(c.loc["kmeans", "silhouette"]),
                "hd_noise": pct(c.loc["hdbscan", "share_noise"], 0)}

    for fn in (ep, control, clusters):
        _try(fn, out)
    return out


NUMBERS = {"E0": e0, "E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E7": e7}


def numbers(nb: str) -> dict:
    return NUMBERS[nb]()
