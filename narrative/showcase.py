"""Figures and numbers for the README and the methods notebook (README.md, notebooks/01_methods.ipynb).

Every number in the README and the methods notebook comes from numbers(), which reads only public aggregate files in results/
and the run settings in residual_reversion/config.py; tests/test_showcase_numbers.py checks both against it.
The figures read the same files, plus:
  * synthetic examples stored in results/narrative/showcase/ (build_examples(); no CRSP data in them);
  * the universe figure (figures/universe.png), drawn privately from CRSP by narrative/make_universe_figure.py: only the
    picture and three totals (results/narrative/universe_summary.json) are public;
  * two methods figures that read local data not in this repo: Yahoo prices of one pair (the HMM database) and one
    Fama-French portfolio file (RR_POC_DIR). Their stored output stays in the notebook.
No real CRSP stock series appears anywhere.

  python narrative/showcase.py examples      # rebuild the synthetic examples
"""
import json
import os
import sys
import textwrap
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # small matrices: one thread is faster; must be set before NumPy loads
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE / "route"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

RES = ROOT / "results"
NAR = RES / "narrative"
EVID = NAR / "evidence"
SHOW = NAR / "showcase"
FIGURES = ROOT / "figures"            # the README's figures, saved by make_showcase_notebooks.py
PICK = NAR / "cnn_crsp" / "v2" / "explore" / "test_pick.json"
CHECKS = NAR / "cnn_crsp" / "v2" / "checks" / "checks.json"

REAL, NULL, THIRD, FOURTH = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TEXT, TEXT2, GREY = "#191919", "#666666", "#9a9a9a"
SYN = "synthetic, calibrated to CRSP residual statistics"
METHOD_NAMES = {"pca6": "PCA, k = 6", "pca18": "PCA, k = 18", "pca50": "PCA, k = 50", "market": "market model",
                "market_beta_60d": "market model,\n60 day beta"}
MINUS = "−"


# ── formatting ────────────────────────────────────────────────────────────────

def s2(x):
    return f"{x:+.2f}".replace("-", MINUS)


def s3(x):
    return f"{x:+.3f}".replace("-", MINUS)


def f3(x):
    return f"{x:.3f}".replace("-", MINUS)


def f2(x):
    return f"{x:.2f}".replace("-", MINUS)


def pct(x, d=0):
    return f"{x * 100:.{d}f}%".replace("-", MINUS)


def n_(x):
    return f"{int(round(float(x))):,}"


def _json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ── numbers ───────────────────────────────────────────────────────────────────

def numbers() -> dict:
    """Every number quoted in the two notebooks, formatted as printed, from public files only."""
    from evidence_numbers import numbers as ev
    from residual_reversion.config import CFG, PanelConfig
    from residual_reversion.residualizers import METHODS

    N = {}
    for nb in ("E0", "E2", "E3", "E4", "E5", "E6"):
        N.update({f"{nb}_{k}": str(v).replace("-", MINUS) for k, v in ev(nb).items()})

    pc = PanelConfig()
    N.update(top=pct(pc.top), start_year=pc.start[:4], end_year=pc.end[:4], dev_end=CFG.val_end[:4],
             test_start=str(int(CFG.val_end[:4]) + 1), pca_window=str(pc.window), n_methods=str(len(METHODS)),
             n_method_pairs=str(len(METHODS) * (len(METHODS) - 1) // 2))

    u = _json(NAR / "universe_summary.json")
    N.update(uni_median=n_(u["median_daily"]), uni_members=n_(u["members"]), uni_delisted=n_(u["delisted"]))

    k = pd.read_csv(NAR / "k_rules_summary.csv").set_index("rule")
    for r in k.index:
        N[r] = n_(k.loc[r, "median"])
        N[f"{r}_p10"], N[f"{r}_p90"] = n_(k.loc[r, "p10"]), n_(k.loc[r, "p90"])

    g = pd.read_csv(NAR / "q6_null_grid.csv")
    g["gap"] = g.real_pooled - g.sign_flip_pooled
    short = g[g.W <= 60]
    long_ = g[(g.W == 252) & (g.H == 21)].set_index("fit").gap
    N.update(gap_short_lo=s3(short.gap.min()), gap_short_hi=s3(short.gap.max()),
             gap252_det=s3(long_["detrended (D1 c, D2 a)"]), gap252_none=s3(long_["no detrending"]),
             grid_windows=", ".join(str(w) for w in sorted(g.W.unique())), grid_horizons=", ".join(str(h) for h in sorted(g.H.unique())))

    p = _json(PICK)
    m, d = p["metrics"], p["differences"]
    N.update(cl_real=f3(m["real"]["closure_spearman"][0]), cl_null=f3(m["sign_flip"]["closure_spearman"][0]),
             cl_diff=s3(d["closure real minus null"][0]), cl_lo=s3(d["closure real minus null"][1]),
             cl_hi=s3(d["closure real minus null"][2]),
             cl_share=pct(d["closure real minus null"][0] / m["real"]["closure_spearman"][0]),
             cnn_mc_real=s3(d["cnn minus closure, real"][0]), cnn_mc_null=s3(d["cnn minus closure, null"][0]),
             cnn_trend=s3(d["cnn real minus null, given trend"][0]), cnn_trend_lo=s3(d["cnn real minus null, given trend"][1]),
             cnn_trend_hi=s3(d["cnn real minus null, given trend"][2]),
             test_windows=n_(p["real_counts"]["test"]["windows"]), test_stocks=n_(p["real_counts"]["test"]["stocks"]),
             win_days=str(p["cfg"]["N"]), H=str(p["cfg"]["H"]))

    c = _json(CHECKS)
    ck = c["checks_12"]["cnn:screen_al"]["checks"]
    orig, day1, dem = ck["original"], ck["from day M+1 (day 1 move left out)"], ck["demeaned by date"]
    N.update(cl_dev=s3(orig["closure"]["real_minus_null"]["mean"]),
             ck_d1_before=s3(orig["model"]["real_minus_null"]["mean"]), ck_d1_after=s3(day1["model"]["real_minus_null"]["mean"]),
             ck_dm_before=s3(orig["model_minus_closure"]["real"]["mean"]), ck_dm_after=s3(dem["model_minus_closure"]["real"]["mean"]),
             ig_corr=f2(c["profile_correlations"]["cnn:screen_al:real vs cnn:screen_al:sign_flip"]))
    d1 = day1["model"]["real_minus_null"]
    att = c["attribution"]
    last5 = {k: sum(att[f"cnn:screen_al:{k}"]["by_lag"][:5]) / sum(att[f"cnn:screen_al:{k}"]["by_lag"]) for k in ("real", "sign_flip")}
    N.update(ck_d1_lo=s3(d1["lo90"]), ck_d1_hi=s3(d1["hi90"]), ck_dm_rmn=s3(dem["model"]["real_minus_null"]["mean"]),
             ig_last5_real=pct(last5["real"]), ig_last5_null=pct(last5["sign_flip"]),
             ci_level=pct(0.9))           # every interval quoted is a 90% interval (month bootstrap or fold spread)
    ex = NAR / "cnn_crsp" / "v2" / "explore"
    cd, td = _json(ex / "cnn_screen_al.json")["summary"], _json(ex / "tcn_screen_al.json")["summary"]
    N.update(dev_cnn_real=s3(cd["cnn_minus_closure_real"]["mean"]), dev_cnn_null=s3(cd["cnn_minus_closure_null"]["mean"]),
             dev_tcn_real=s3(td["cnn_minus_closure_real"]["mean"]), dev_tcn_null=s3(td["cnn_minus_closure_null"]["mean"]))

    import hmm_cfg
    import hmm_walk as hw
    cfg, _ = hmm_cfg.load()
    sh, _, npairs = hw.overview(cfg, hw.screen(cfg))
    sh = sh[sh.metric == "log_score"].set_index("baseline")
    r = pd.read_csv(NAR / "route" / "hmm_crsp_rule.csv").iloc[0]
    N.update(pairs_n=str(npairs), pairs_g=pct(sh.loc["ar1_garch", "share_better"]), pairs_t=pct(sh.loc["ar1_tgarch", "share_better"]),
             pairs_t_hi=pct(sh.loc["ar1_tgarch", "hi90"]), crsp_n=str(int(r.stocks)), crsp_g=str(int(r.better_than_ar1_garch)),
             crsp_t=str(int(r.better_than_ar1_tgarch)))

    reg = pd.read_csv(NAR / "power_regime" / "summary.csv")
    sw = reg[reg.kind == "switching"]
    hit = sw[(sw.arm == "true") & (sw.pooled_detect >= 0.8)].pi_stress
    N.update(reg_true_80=f"{hit.min():.1f}", reg_pca_max=pct(sw[sw.arm == "pca"].pooled_detect.max()),
             reg_pi_max=f"{sw.pi_stress.max():.1f}")

    het = pd.read_csv(NAR / "heterogeneity" / "crsp_primary_endpoints.csv")
    N.update(het_n=str(len(het)))
    meth = pd.read_csv(NAR / "ou_by_method.csv")
    N.update(e2_methods=str(meth.method.nunique()), null_draws=str(int(het.B.iloc[0])))

    t2 = pd.read_csv(NAR / "trend_t2_phi.csv")
    t3 = pd.read_csv(NAR / "trend_t3_crsp.csv")
    z = t3[(t3.stat == "z_gamma") & (t3["null"] == "sign_flip") & (t3.W == 60)].set_index("data")
    pc = pd.read_csv(NAR / "power_curve.csv")
    N.update(t2_true_phi=f"{t2[t2.data == 'calibrated/positive/oracle'].true_phi.iloc[0]:.1f}",
             t3_null=pct(z.loc["sign_flip", "share_above"]), alpha=pct(pc.alpha.dropna().iloc[0]),
             power_target=pct(0.8), ep_level="0.6")

    rec = pd.read_csv(NAR / "e0_recovery.csv")
    pp = pd.read_csv(NAR / "power_pca.csv")
    N.update(rec_k_true=str(int(rec.k_true.iloc[0])),
             pca_z0=f2(pp[(pp.kind == "constant") & (pp.residual == "pca") & (pp.pi == 0)].pooled_z_mean.iloc[0]))
    below = meth[meth.real_pooled < meth.null_min].groupby("fit").method.nunique()
    above = int((meth.real_pooled > meth.null_max).sum())
    N.update(e2_below_det=str(int(below.get("detrended (D1 c, D2 a)", 0))), e2_below_none=str(int(below.get("no detrending", 0))),
             e2_above=str(above))
    overlap, gains = 0, {"real": [], "null": [], "diff": []}
    for fit, suf in (("nodt", ""), ("dt", "_d1c_d2a")):
        for model, short in (("c", "log"), ("gbdt_c", "gb")):
            r = pd.read_csv(NAR / f"env_models_pca18{suf}.csv").set_index("model").loc[model]
            n = pd.read_csv(NAR / f"env_models_pca18_null{suf}.csv").set_index("model").loc[model]
            key = f"mc_{short}_{fit}"
            N.update({f"{key}_real": s2(r.gain_vs_b_pct), f"{key}_null": s2(n.gain_vs_b_pct),
                      f"{key}_diff": s2(r.gain_vs_b_pct - n.gain_vs_b_pct)})
            overlap += int(r.gain_lo_pct <= n.gain_hi_pct and n.gain_lo_pct <= r.gain_hi_pct)
            gains["real"].append(r.gain_vs_b_pct)
            gains["null"].append(n.gain_vs_b_pct)
            gains["diff"].append(r.gain_vs_b_pct - n.gain_vs_b_pct)
    N["mc_overlap"] = str(overlap)
    N["mc_models"] = str(len(gains["real"]))
    for kind, fmt in (("real", f2), ("null", f2), ("diff", s2)):     # ranges over the four models, in percent
        N[f"mc_{kind}_lo"], N[f"mc_{kind}_hi"] = fmt(min(gains[kind])), fmt(max(gains[kind]))
    sim = _json(SHOW / "common_sim.json")
    grid = {g["k"]: g for g in sim["grid"]}
    N.update(sim_corr_1=f2(grid[1]["corr"]), sim_corr_2=f2(grid[2]["corr"]), sim_corr_13=f2(grid[K_TRUE]["corr"]),
             sim_hl_13=f"{grid[K_TRUE]['half_life']:.0f}", sim_hl_true=f"{sim['true_half_life']:.0f}",
             sim_vr_kept=pct(sim["vr_kept_k_true"]), sim_vr_q=str(sim["vr_q"]))
    zs = pd.concat([pd.read_csv(NAR / "heterogeneity" / f).z for f in ("crsp_primary_endpoints.csv", "crsp_none_primary_endpoints.csv")])
    N.update(het_out=str(int((zs > 1.645).sum())), het_tests=str(len(zs)))   # ep_level: the share at which E0_pw_p_ep_pca_06 is read       # the power level at which E0_pw_c_80 and E0_pw_p_80 are read (evidence_numbers)
    N.update(_history_numbers())
    N.update(_judge_numbers())
    return N


def _history_numbers() -> dict:
    """The regime history (synthetic; narrative/regime_history): R1, R1b, R1c, R1d, R2."""
    rh = pd.read_csv(NAR / "regime_history" / "r1_summary.csv")
    ou = rh[rh.plant == "ou"]
    hl = ou.stock_half_life_p5_p95_over_oracle_median
    q = pd.read_csv(NAR / "regime_history" / "r2_summary.csv").query("plant == 'ou'")
    N = dict(rh_hl_lo=pct(hl.min()), rh_hl_hi=pct(hl.max()), rh_jac_lo=f2(ou.screen_jaccard_mean.min()),
             rh_jac_hi=f2(ou.screen_jaccard_mean.max()), rh_r2_signals=f2(q.signals_boosting.mean()),
             rh_r2_loadings=f2(q.signals_loadings_boosting.mean()), rh_r2_ceiling=f2(q.ceiling_boosting.mean()))
    f = NAR / "regime_history" / "r1c_summary.csv"
    if f.exists():
        c = pd.read_csv(f).query("plant == 'ou'")
        N.update(rh_skill_p5=f2(c.skill_p5.median()), rh_skill_p95=f2(c.skill_p95.median()),
                 rh_skill_oracle=f2(c.skill_oracle.median()))
    m = pd.read_csv(NAR / "regime_history" / "r1d_summary.csv").query("plant == 'ou'").half_life_p5_p95_over_oracle_median
    N.update(rh_mem_hl_lo=pct(m.min()), rh_mem_hl_hi=pct(m.max()))
    return N


def _judge_numbers() -> dict:
    """The judge above OU (narrative/cnn_assess): the standard test, the controls and the paired test."""
    A = NAR / "cnn_assess"
    iv = lambda v: f"{s3(v[0])} ({s3(v[1])} to {s3(v[2])})"
    cv = pd.read_csv(A / "cv_summary.csv").set_index(["arch", "set"])
    row = lambda a, s: [cv.loc[(a, s), k] for k in ("real_minus_null", "real_minus_null_lo90", "real_minus_null_hi90")]
    late = _json(A / "search" / "confirm_late_cnn.json")
    e = late["ensemble"]
    early = _json(A / "search" / "confirm_early_cnn_base.json")
    assert early["set"] == "base" and early["counts"], "the README states that the 1985 to 1998 look holds"
    sel = _json(A / "search" / "late_inside.json")["selection"]["real"]
    return dict(ja_cnn_all=iv(row("cnn", "all")), ja_tcn_all=iv(row("tcn", "all")),
                ja_ctl_cnn=iv(_json(A / "regime_control_cv_cnn.json")["real_minus_null"]),
                ja_ctl_tcn=iv(_json(A / "regime_control_cv_tcn.json")["real_minus_null"]),
                ja_late_d=iv([e["d_on_real"], *e["d_on_real_ci90"]]),
                ja_late_dd=iv([e["second_difference"], *e["second_difference_ci90"]]),
                ja_late_n=n_(late["n_windows"]["real"]), ja_late_stocks=n_(late["n_stocks"]["real"]),
                ja_early_d=iv([early["ensemble"]["d_on_real"], *early["ensemble"]["d_on_real_ci90"]]),
                ja_early_n=n_(early["n_windows"]["real"]), ja_early_stocks=n_(early["n_stocks"]["real"]),
                **_tldr(_json(A / "search" / "confirm_paired_cnn.json")["d_on_real"], early["ensemble"], e),
                ja_hold_stocks=str(_json(A / "search" / "confirm_paired_cnn.json")["n_stocks"]["real"]),
                ja_hold_d=iv([_json(A / "search" / "confirm_paired_cnn.json")["d_on_real"]["value"],
                              *_json(A / "search" / "confirm_paired_cnn.json")["d_on_real"]["ci90"]]),
                ja_sel_all=f3(sel["all"]), ja_sel_R=f3(sel["best_half_by_R"]), ja_sel_N=f3(sel["best_half_by_N"]),
                ja_all_search=iv(_json(A / "search" / "paired_crsp_cnn_all.json")["d_on_real"]),
                ja_all_late=" to ".join(s3(v) for v in _json(A / "search" / "confirm_late_cnn_all.json")["ensemble"]["d_on_real_ci90"]))


def _tldr(hold: dict, early: dict, late: dict) -> dict:
    """The size of the judge's signal on the three sets the search never touched (holdout stocks, 1985 to 1998,
    2019 to 2025): the paired difference d, and the real judge's rank correlation with OU's error."""
    d = [hold["value"], early["d_on_real"], late["d_on_real"]]
    rho = [hold["real_model_rho"], early["real_model_on_real"], late["real_model_on_real"]]
    return dict(ja_tldr_d_lo=f3(min(d)), ja_tldr_d_hi=f3(max(d)), ja_tldr_rho_lo=f2(min(rho)), ja_tldr_rho_hi=f2(max(rho)))


# ── figure helpers ────────────────────────────────────────────────────────────

def _plt():
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.style()
    plt.rcParams["axes.axisbelow"] = True
    return plt


def _source(fig, text):
    """A source line under the figure, wrapped to the figure's width so nothing is cut off."""
    import re
    text = re.sub(r"\s*\([^()]*(?:results/|narrative/|outputs/|\.csv|\.json)[^()]*\)", "", text)   # no file paths in the picture
    text = re.sub(r"\s*(?:results|narrative|outputs)/\S+", "", text)
    text = text.replace("the sign flip null", "the null").replace("sign flip null", "null")
    width = int(fig.get_figwidth() * 13)
    fig.text(0.01, -0.01, "\n".join(textwrap.wrap("Source: " + text, width)), fontsize=9, color=TEXT2,
             va="top", ha="left")


def _dates(ax):
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def flip(dY, seed=1):
    """Each daily move keeps its size and gets a random sign."""
    return np.asarray(dY) * np.where(np.random.default_rng(seed).random(len(dY)) < 0.5, -1.0, 1.0)


def ar1_phi(Y):
    """OLS of the level on its previous value, with an intercept: Y_t = c + phi Y_{t-1} + u_t."""
    Y = np.asarray(Y, dtype=float)
    x, y = Y[:-1], Y[1:]
    return float(np.cov(x, y)[0, 1] / np.var(x, ddof=1))


def half_life(Y):
    phi = ar1_phi(Y)
    return np.log(0.5) / np.log(phi) if 0 < phi < 1 else np.inf


def hl_text(h):
    return "no pull back (random walk)" if not np.isfinite(h) or h > 500 else f"fitted half life {h:.0f} days"


def _thresholds(ax):
    """The 80% detection line and the 5% false alarm line, labelled just outside the right edge."""
    ax.axhline(0.8, color=TEXT2, linewidth=0.9, linestyle="--")
    ax.axhline(0.05, color=NULL, linewidth=0.9, linestyle="--")
    tr = ax.get_yaxis_transform()
    ax.text(1.01, 0.8, "found 80%\nof the time", transform=tr, color=TEXT2, fontsize=10, va="center")
    ax.text(1.01, 0.05, "false alarms\n5%", transform=tr, color=NULL, fontsize=10, va="center")


def _out(fig, save):
    """Show the figure in a notebook, or save it as a PNG for the README."""
    import matplotlib.pyplot as plt
    if save:
        fig.savefig(save, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    else:
        plt.show()


def setup():
    """Notebook setup: quiet warnings. (The thread setting is made when this module is imported, before NumPy.)"""
    import warnings
    warnings.filterwarnings("ignore")


def show_png(name, width=950):
    from IPython.display import Image, display
    display(Image(filename=str(EVID / name), width=width))


# ── synthetic examples (stored, so the notebooks stay static) ─────────────────

def build_examples():
    """The synthetic series behind the example figures. No CRSP data: only the median CRSP residual statistics."""
    from evidence_examples import crsp_like
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.synthetic import simulate_market
    SHOW.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(NAR / "crsp_residual_stats.csv").set_index("stat")

    e = crsp_like(500, seed=7)                        # CRSP-like daily residuals
    Y = np.zeros(500)
    for t in range(1, 500):
        Y[t] = PULL * Y[t - 1] + e[t]                 # plus a planted pull back
    pd.DataFrame({"day": np.arange(500), "move": np.diff(Y, prepend=0.0)}).to_csv(SHOW / "null_example.csv", index=False)

    x = crsp_like(500, seed=4)
    pd.DataFrame({"day": np.arange(500), "move": x}).to_csv(SHOW / "nulls_example.csv", index=False)

    mk = simulate_market(T=800, N=150, n_industries=10, n_style=2, ou_share=0.3, loading_drift=0.01,
                         idio_vol=float(st.loc["daily_sd", "q50"]), seed=5)
    j, start = 7, 252
    out = {"day": np.arange(start, 800), "true": np.cumsum(mk.idio.values[start:, j])}
    for k in K_EXAMPLE:
        dY = two_stage_residuals(mk.panel, k)[0].values[start:, j]
        out[f"k{k}"] = np.cumsum(np.nan_to_num(dY))
    pd.DataFrame(out).to_csv(SHOW / "residual_example.csv", index=False)
    build_common_example()
    print("wrote", sorted(p.name for p in SHOW.glob("*.*")))


def build_common_example():
    """The market of notebooks/01a (SIM): one stock's spreads for each k, and over all stocks the mean correlation
    with the true residual, the median fitted half life, and the share of the planted reversion kept at k = 13."""
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.reversion import variance_ratios
    from residual_reversion.synthetic import simulate_market
    m = simulate_market(ou_share=SIM_OU, **SIM)
    s, j = SIM_START, SIM_STOCK
    true = m.idio.values[s:]
    one = {"day": np.arange(s, SIM["T"]), "true": np.cumsum(true[:, j])}
    grid = []
    for k in K_EXAMPLE:
        est = two_stage_residuals(m.panel, k)[0].values[s:]
        one[f"k{k}"] = np.cumsum(np.nan_to_num(est[:, j]))
        cols = np.flatnonzero(np.isfinite(est).all(axis=0))
        grid.append({"k": k, "corr": float(np.mean([np.corrcoef(est[:, i], true[:, i])[0, 1] for i in cols])),
                     "half_life": float(np.median([half_life(np.cumsum(est[:, i])) for i in cols]))})
        if k == K_TRUE:
            est_true_k = est
    pd.DataFrame(one).to_csv(SHOW / "common_example.csv", index=False)
    m0 = simulate_market(ou_share=0.0, **SIM)                     # the same draws, no planted reversion
    est0 = two_stage_residuals(m0.panel, K_TRUE)[0].values[s:]
    vr = lambda R: float(variance_ratios(R, [SIM_Q])[0])
    kept = (vr(est0) - vr(est_true_k)) / (vr(m0.idio.values[s:]) - vr(true))
    summary = {"market": {**SIM, "ou_share": SIM_OU}, "first_day": s, "stock": j, "k_true": K_TRUE,
               "true_half_life": float(np.median([half_life(np.cumsum(true[:, i])) for i in range(true.shape[1])])),
               "grid": grid, "vr_q": SIM_Q, "vr_kept_k_true": float(kept)}
    (SHOW / "common_sim.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


PULL = 0.97                       # the planted pull back of the null example: half life ln 0.5 / ln 0.97, about 23 days
K_TRUE = 13                       # both synthetic example markets have 1 + 10 + 2 = 13 true factors
K_EXAMPLE = (1, 2, 4, 8, 13, 20, 30, 40)   # the k grid stored in the example files
K_SHOWN = (2, 13, 40)             # the spreads drawn in the figures
# The market of notebooks/01a_common_factors.ipynb (its code cells spell the same call out).
SIM = dict(T=800, N=150, n_industries=10, n_style=2, idio_vol=0.006, loading_drift=0.01, seed=5)
SIM_OU, SIM_START, SIM_STOCK, SIM_Q = 0.3, 252, 7, 20


# ── README figures ───────────────────────────────────────────────────────────────

def hero(save=None):
    """Figure 1: OU as a forecaster (left) and as a ranker of closure, with the CNN (right)."""
    plt = _plt()
    g = pd.read_csv(NAR / "q6_null_grid_19.csv")
    g["gap"] = g.real_pooled - g.null_mean
    m = _json(PICK)["metrics"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.55, 1]})
    combos = [tuple(r) for r in g[["W", "H"]].drop_duplicates().values]
    x = np.arange(len(combos))
    for j, (fit, mk, c, lab) in enumerate((("no detrending", "o", REAL, "OU fit as is"),
                                            ("detrended (D1 c, D2 a)", "s", FOURTH, "OU fit with a trend term"))):
        s = g[g.fit == fit].set_index(["W", "H"]).loc[combos]
        xx = x + (j - 0.5) * 0.22
        out = ((s.p_above <= 0.05) | (s.p_below <= 0.05)).to_numpy()
        a1.errorbar(xx, s.gap, yerr=s.null_sd, fmt="none", ecolor=c, capsize=2)
        a1.plot(xx[~out], s.gap[~out], mk, color=c, mfc="white", markersize=5, label=lab)
        a1.plot(xx[out], s.gap[out], mk, color=c, markersize=5)
    a1.plot([], [], "o", color=TEXT2, markersize=5, label="filled: real beyond all 19 null draws")
    a1.axhline(0, color=NULL, linewidth=1.3, label="the null (no reversion)")
    a1.set_xticks(x, [f"{w}/{h}" for w, h in combos], fontsize=8.5)
    a1.set_xlabel("fit window / forecast horizon (trading days)")
    a1.set_ylabel("forecast skill, real minus null")
    a1.set_title("Forecasting where a spread goes:\nclose to the null, worse at long windows", loc="left")
    a1.legend(fontsize=10, loc="lower left")
    dd = _json(PICK)["differences"]
    rows = (("OU, real minus null", dd["closure real minus null"], REAL),
            ("CNN, real minus null", dd["cnn real minus null"], REAL),
            ("CNN minus OU, real data", dd["cnn minus closure, real"], FOURTH),
            ("CNN minus OU, null", dd["cnn minus closure, null"], NULL))
    for i, (name, v, c) in enumerate(rows):
        a2.errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", color=c, capsize=3, markersize=7)
    both = pd.read_csv(NAR / "closure_stock_interval.csv").set_index("bootstrap").loc["stocks and months"]
    a2.errorbar(both.gap, 0.28, xerr=[[both.gap - both.lo90], [both.hi90 - both.gap]], fmt="none", ecolor=TEXT2,
                capsize=3, linewidth=1)
    a2.text(both.gap, 0.36, "stocks and months resampled", ha="center", va="top", fontsize=8, color=TEXT2)
    a2.axvline(0, color=TEXT2, linewidth=0.9)
    a2.set_yticks(range(len(rows)), [r[0] for r in rows])
    a2.set_ylim(len(rows) - 0.4, -0.6)
    a2.set_xlabel("difference in rank correlation with how far the gap closes\n(test period, 90% interval from test months)")
    a2.set_title("Ranking how far a stretched spread closes:\nOU above the null; the CNN gains as much on the null", loc="left")
    plt.tight_layout()
    _source(fig, "CRSP daily data, aggregate results only. Left: pooled skill of per stock OU forecasts against a random "
                 "walk, real minus the mean of 19 sign flip null draws (results/narrative/q6_null_grid_19.csv); bars: one "
                 "standard deviation of the null draws, on a 1,600 stock subsample. Right: one run on the test period, from 2019, of the OU closure baseline and of the CNN picked on "
                 "development data (results/narrative/cnn_crsp/v2/explore/test_pick.json); bars resample test months, the grey "
                 "bar under OU resamples stocks and months together (results/narrative/closure_stock_interval.csv).")
    _out(fig, save)



def bounce(save=None):
    """The short bounce: lag 1 to 5 autocorrelation of real daily residual moves, and lag 1 by period, from closing
    prices and from midquotes on the same stock days."""
    plt = _plt()
    q = pd.read_csv(NAR / "q6_autocorrelation_midquote.csv")
    kinds = (("close, days with valid quotes", REAL, "closing prices"), ("midquote, days with valid quotes", FOURTH, "midquotes"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
    for j, (kind, c, lab) in enumerate(kinds):
        a = q[(q.returns == kind) & (q.period == "all")].sort_values("lag")
        x = a.lag + (j - 0.5) * 0.36
        a1.bar(x, a.autocorr, color=c, width=0.34, label=lab)
        a1.errorbar(x, a.autocorr, yerr=[a.autocorr - a.lo90, a.hi90 - a.autocorr], fmt="none", color=TEXT, capsize=2)
        b = q[(q.returns == kind) & (q.lag == 1) & (q.period != "all")]
        xb = np.arange(len(b)) + (j - 0.5) * 0.36
        a2.bar(xb, b.autocorr, color=c, width=0.34)
        a2.errorbar(xb, b.autocorr, yerr=[b.autocorr - b.lo90, b.hi90 - b.autocorr], fmt="none", color=TEXT, capsize=2)
    a1.axhline(0, color=TEXT2, linewidth=0.9)
    a1.set_xticks(range(1, 6))
    a1.set_xlabel("lag (trading days)")
    a1.set_ylabel("autocorrelation of daily\nresidual moves")
    a1.set_title("A move is partly undone the next day, then almost nothing", loc="left")
    a1.legend(fontsize=10, loc="lower right")
    a2.axhline(0, color=TEXT2, linewidth=0.9)
    a2.set_xticks(range(len(b)), b.period.str.replace("1999-", "2000-"))   # residuals start in 2000; 1999 only fills the PCA window
    a2.set_ylabel("lag 1 autocorrelation")
    a2.set_title("A step down after 2000 to 2006, flat since", loc="left")
    plt.tight_layout()
    _source(fig, "CRSP daily data, PCA residuals with k = 18, aggregate results only; the 95% of stock days with valid "
                 "closing quotes; midquote residual approximated by swapping the stock's closing return for its midquote "
                 "return; 90% intervals from months drawn with replacement (results/narrative/q6_autocorrelation_midquote.csv). "
                 "The null sets every autocorrelation to 0.")
    _out(fig, save)


def universe_figure(daily: pd.Series, yearly: pd.Series, summary: dict):
    """Drawn privately by make_universe_figure.py (it needs CRSP); only the picture is public."""
    plt = _plt()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    a1.plot(daily.index, daily.values, color=REAL, linewidth=1.2)
    a1.set_ylim(0, None)
    a1.set_ylabel("stocks in the\nuniverse that day")
    a1.set_title(f"Each day the largest quarter of US common stocks, about {n_(summary['median_daily'])} names; "
                 f"{n_(summary['delisted'])} of the {n_(summary['members'])} that ever qualify later leave the data",
                 loc="left")
    _dates(a1)
    a2.bar(pd.to_datetime([f"{y}-07-01" for y in yearly.index]), yearly.values, color=FOURTH, width=260)
    a2.set_ylabel("former members that\nleft the data, per year")
    a2.set_xlabel("year")
    plt.tight_layout()
    _source(fig, "CRSP daily stock file via WRDS; counts only, no stock is shown. Leaving the data: the last day with a "
                 "return is before the end of 2025 (delisting, merger or acquisition). Drawn by "
                 "narrative/make_universe_figure.py.")
    return fig


def plan(save=None):
    """The plan as a chain, with the two choices that have no ground truth."""
    from matplotlib.patches import FancyBboxPatch
    plt = _plt()
    k = pd.read_csv(NAR / "k_rules_summary.csv").set_index("rule")["median"]
    steps = ["daily\nreturns", "residualize\n(factor model)", "spread\n(cumulative\nresidual)", "OU fit\n(pull back,\nlevel, noise)",
             "signal\n(distance from\nthe level)", "ML layer:\ncan OU be\ntrusted here?"]
    fig, ax = plt.subplots(figsize=(12, 3.3))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    xs, w, h, y = np.linspace(1.0, 11.0, 6), 1.55, 1.15, 1.95
    for i, (x, s) in enumerate(zip(xs, steps)):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04", fc="white",
                                    ec=FOURTH if i == 5 else REAL, lw=1.6))
        ax.text(x, y, s, ha="center", va="center", fontsize=9, color=TEXT)
        if i < 5:
            ax.annotate("", xy=(xs[i + 1] - w / 2 - 0.06, y), xytext=(x + w / 2 + 0.06, y),
                        arrowprops=dict(arrowstyle="->", color=TEXT2, lw=1.3))
    ax.text(xs[1], 0.62, f"choice 1: what is \"common\"?\ncounting rules say k = {int(k['k_mp'])}, {int(k['k_gap'])} or "
                         f"{int(k['k_ah'])}", ha="center", va="center", fontsize=10.5, color=TEXT, style="italic")
    ax.text(xs[3], 0.62, "choice 2: fit a trend\nor not?", ha="center", va="center", fontsize=10.5, color=TEXT, style="italic")
    ax.text(xs[5], 0.75, "the goal of\nthe proposal", ha="center", va="center", fontsize=10.5, color=FOURTH)
    fig.suptitle("The plan was a chain, and its first links are choices with no ground truth", x=0.01, ha="left", fontsize=11)
    _source(fig, "the construction of Avellaneda and Lee (2010), plus the ML layer of my proposal; k from the CRSP spectrum, median over days "
                 "(results/narrative/k_rules_summary.csv).")
    _out(fig, save)


def residuals(save=None):
    """Residualization: one synthetic stock under three choices of k (left); the counting rules on CRSP (right)."""
    plt = _plt()
    ex = pd.read_csv(SHOW / "residual_example.csv")
    k = pd.read_csv(NAR / "k_rules_summary.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    a1.plot(ex.day, ex.true, color=GREY, linewidth=2.6, label="true residual (known here)")
    for kk, c in zip(K_SHOWN, (FOURTH, REAL, THIRD)):
        a1.plot(ex.day, ex[f"k{kk}"], color=c, linewidth=1.3, label=f"estimated with k = {kk}" + (" (the true count)" if kk == 13 else ""))
    a1.set_xlabel("trading day")
    a1.set_ylabel("spread (cumulative log residual)")
    a1.legend(fontsize=10, loc="upper left")
    a1.set_title("One synthetic stock, three choices of k: three spreads", loc="left")
    y = np.arange(len(k))
    a2.errorbar(k["median"], y, xerr=[k["median"] - k.p10, k.p90 - k["median"]], fmt="o", color=REAL, capsize=3, markersize=7)
    a2.set_yticks(y, k.name)
    a2.invert_yaxis()
    a2.set_xlabel("number of factors k\n(median day; bar: 10th to 90th percentile)")
    a2.xaxis.get_major_locator().set_params(integer=True)
    a2.set_title("Five counting rules on real data disagree", loc="left")
    plt.tight_layout()
    _source(fig, "left: synthetic market with 13 known factors, residual volatility calibrated to CRSP residual statistics "
                 "(results/narrative/showcase/residual_example.csv); right: CRSP, the rules applied each day from 2000 to "
                 "2025 (results/narrative/k_rules_summary.csv).")
    _out(fig, save)


def _real_vs_flip(ax_top, ax_bot, x, dY, source_dates=False, seed=1):
    dF = flip(dY, seed)
    Y, F = np.cumsum(dY), np.cumsum(dF)
    lo, hi = min(Y.min(), F.min()), max(Y.max(), F.max())
    pad = 0.06 * (hi - lo)
    m = np.abs(dY).max() * 1.05
    for j, (S, d, c, name) in enumerate(((Y, dY, REAL, "Real"), (F, dF, NULL, "Null"))):
        ax_top[j].plot(x, S, color=c, linewidth=1.3)
        ax_top[j].set_ylim(lo - pad, hi + pad)
        ax_top[j].set_title(f"{name}: {hl_text(half_life(S))}", loc="left", fontsize=10)
        ax_bot[j].vlines(x, 0, d, color=c, linewidth=0.7)
        ax_bot[j].set_ylim(-m, m)
        if source_dates:
            _dates(ax_top[j])
            _dates(ax_bot[j])


def null_example(save=None):
    """The sign flip on one synthetic spread: same volatility, no pull back."""
    plt = _plt()
    d = pd.read_csv(SHOW / "null_example.csv")
    fig, ax = plt.subplots(2, 2, figsize=(12, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    _real_vs_flip(ax[0], ax[1], d.day.values, d.move.values)
    ax[0, 0].set_ylabel("spread (cumulative log residual)")
    ax[1, 0].set_ylabel("daily move")
    for j in (0, 1):
        ax[1, j].set_xlabel("trading day")
    fig.suptitle("The same spread and its null: same volatility, no pull back", x=0.01, ha="left", fontsize=11)
    plt.tight_layout()
    _source(fig, f"{SYN}: daily residuals with the median CRSP residual's volatility, heavy tails and volatility "
                 f"clustering (results/narrative/crsp_residual_stats.csv), plus a planted pull back with a half life of "
                 f"{np.log(0.5) / np.log(PULL):.0f} days. The daily moves below have the same sizes on both sides; only their "
                 f"signs differ.")
    _out(fig, save)


def power(save=None):
    """How strong planted reversion must be before the test sees it."""
    plt = _plt()
    pc = pd.read_csv(NAR / "power_curve.csv")
    pc = pc[(pc.source == "synthetic") & (pc.fit == "d1c_d2a")].sort_values("pi")
    pp = pd.read_csv(NAR / "power_pca.csv").query("kind == 'constant' and residual == 'pca'").sort_values("pi")
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    ax.plot(pc.pi, pc.pooled_detect_rate, "o-", color=REAL, label="true residual, one-factor market of 370 stocks")
    ax.plot(pp.pi, pp.pooled_detect_rate, "s-", color=FOURTH, label="after our PCA step, 300 stocks and 14 factors")
    _thresholds(ax)
    ax.set_xlim(-0.02, 0.63)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("strength of the planted reversion (OU share of the residual, in a fifth of the stocks)")
    ax.set_ylabel("share of simulated markets\nwhere real beats the null")
    ax.set_title("How strong reversion must be before our test sees it", loc="left")
    ax.legend(fontsize=10, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    plt.tight_layout()
    _source(fig, "synthetic markets with planted OU reversion of known strength (results/narrative/power_curve.csv, "
                 "detrended fit; power_pca.csv).")
    _out(fig, save)


def regime_history(save=None):
    """The same stocks and shocks under 243 regime histories: each stock's fitted half life, and OU's skill."""
    plt = _plt()
    H = pd.read_csv(NAR / "regime_history" / "r1_stock_half_life_seed0.csv").sort_values("oracle_half_life").reset_index(drop=True)
    B = pd.read_csv(NAR / "regime_history" / "r1c_by_history.csv").query("plant == 'ou'")
    C = pd.read_csv(NAR / "regime_history" / "r1c_summary.csv").query("plant == 'ou'")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.vlines(H.index, H.p5, H.p95, color=GREY, lw=0.8, label="5th to 95th percentile over the 243 histories")
    ax.plot(H.index, H.oracle_half_life, "o", color=REAL, ms=2.5, label="fitted on the true residual")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("300 synthetic stocks, sorted by their true residual's half life")
    ax.set_ylabel("fitted half life (days)")
    ax.set_title("Each stock's OU fit under 243 histories", loc="left")
    ax.legend(fontsize=10, loc="upper left")
    ax = axes[1]
    for seed in sorted(B.seed.unique()):
        v = B[B.seed == seed].skill.to_numpy()
        ax.scatter(v, seed + np.random.default_rng(seed).uniform(-0.25, 0.25, len(v)), s=5, color=REAL, alpha=0.5,
                   label="one history" if seed == 0 else None)
        o = C[C.seed == seed].skill_oracle.iloc[0]
        ax.plot([o, o], [seed - 0.4, seed + 0.4], color=TEXT, lw=2, label="true residual" if seed == 0 else None)
    ax.set_yticks(sorted(B.seed.unique()), [f"market {s + 1}" for s in sorted(B.seed.unique())])
    ax.set_xlabel("OU's skill: rank correlation of\npredicted with realised closure")
    ax.set_title("OU's skill after each history", loc="left")
    ax.set_ylim(-0.6, B.seed.max() + 1.4)
    ax.legend(fontsize=10, loc="upper left", ncol=2)
    plt.tight_layout()
    _source(fig, "synthetic market, 300 stocks, 18 factors, planted OU; five spells of calm, stress or rotation in every "
                 "order; the same shocks in every history (narrative/regime_history; results/narrative/regime_history).")
    _out(fig, save)


def judge(save=None):
    """The judge above OU: the standard test on a control and on CRSP, and the paired test."""
    plt = _plt()
    A = NAR / "cnn_assess"
    cv = pd.read_csv(A / "cv_summary.csv").set_index(["arch", "set"])
    row = lambda a, s: [cv.loc[(a, s), k] for k in ("real_minus_null", "real_minus_null_lo90", "real_minus_null_hi90")]
    std = [("CNN", _json(A / "regime_control_cv_cnn.json")["real_minus_null"], row("cnn", "base")),
           ("TCN", _json(A / "regime_control_cv_tcn.json")["real_minus_null"], row("tcn", "base")),
           ("GRU", _json(A / "search" / "control_gru.json")["real_minus_null"], _json(A / "search" / "t4_gru.json")["real_minus_null"]),
           ("transformer", _json(A / "search" / "control_transformer.json")["real_minus_null"],
            _json(A / "search" / "t5_transformer.json")["real_minus_null"])]
    late, li = _json(A / "search" / "confirm_late_cnn.json"), _json(A / "search" / "late_inside.json")
    hold = _json(A / "search" / "confirm_paired_cnn.json")
    e = late["ensemble"]
    early = _json(A / "search" / "confirm_early_cnn_base.json")["ensemble"]
    paired = [("held-out stocks (192)", [hold["d_on_real"]["value"], *hold["d_on_real"]["ci90"]]),
              ("1985 to 1998, an earlier period", [early["d_on_real"], *early["d_on_real_ci90"]]),
              ("2019 to 2025, windows not built before", [e["d_on_real"], *e["d_on_real_ci90"]]),
              ("the same, 12 month blocks drawn", [e["d_on_real"], *li["period_boot_ci90"]["d_on_real"]])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    for i, (lab, ctl, crsp) in enumerate(std):
        for dy, v, col, name in ((-0.15, ctl, THIRD, "synthetic control"), (0.15, crsp, REAL, "real data")):
            ax.plot(v[1:], [i + dy] * 2, color=GREY, lw=2)
            ax.plot(v[0], i + dy, "o", color=col, ms=6, mec="white", label=name if i == 0 else None)
    ax.axvline(0, color=TEXT2, lw=0.9, ls="--")
    ax.set_yticks(range(len(std)), [s[0] for s in std])
    ax.set_ylim(len(std) - 0.5, -1.3)
    ax.set_xlabel("real minus null (90% interval)")
    ax.set_title("Standard test: each judge on its own windows", loc="left")
    ax.legend(fontsize=10, loc="upper left", ncol=2)
    ax = axes[1]
    for i, (lab, v) in enumerate(paired):
        ax.plot(v[1:], [i] * 2, color=GREY, lw=2)
        ax.plot(v[0], i, "o", color=REAL, ms=6, mec="white")
    ax.axvline(0, color=TEXT2, lw=0.9, ls="--")
    ax.set_yticks(range(len(paired)), [p[0] for p in paired])
    ax.set_ylim(len(paired) - 0.5, -0.5)
    ax.set_xlabel("real-trained minus null-trained\nCNN judge, on the same real windows\n(90% interval)")
    ax.set_title("Paired test", loc="left")
    plt.tight_layout()
    _source(fig, "CRSP development data and three sets outside the search; synthetic control with a visible switch in OU's accuracy "
                 "(narrative/cnn_assess; results/narrative/cnn_assess).")
    _out(fig, save)


# ── methods figures ───────────────────────────────────────────────────────────

FIT_WINDOW = 252                  # days in each fit of the spread


def rolling_half_life(Y, w=FIT_WINDOW):
    """Fitted half life on each window of the past w days, one value per day from day w on."""
    Y = np.asarray(Y, dtype=float)
    return np.array([half_life(Y[t - w + 1:t + 1]) for t in range(w - 1, len(Y))])


def _spreads(ax, ex):
    """The true spread and the spreads at K_SHOWN, as drawn in both residual figures."""
    ax.plot(ex.day, ex.true, color=GREY, linewidth=2.4, label="true residual")
    for k, col in zip(K_SHOWN, (FOURTH, REAL, THIRD)):
        ax.plot(ex.day, ex[f"k{k}"], color=col, linewidth=1.3, label=f"k = {k}" + (" (true count)" if k == K_TRUE else ""))
    ax.set_xlabel("trading day")
    ax.set_ylabel("spread (cumulative log residual)")
    ax.legend(fontsize=10, loc="upper left")
    ax.set_title("One synthetic stock: the spread depends on k", loc="left")


def half_life_panel(ax, hl, true_hl, title, ylabel="fitted half life of the spread (days)"):
    """Fitted half life against k (log scale), the true residual's half life dashed, the true k marked. The same
    format for one stock (residual_detail) and for the median over all stocks (k_grid_figure)."""
    ks = sorted(hl)
    ax.plot(ks, [hl[k] for k in ks], "o-", color=TEXT, linewidth=1.5, markersize=5, label="estimated residual")
    ax.plot(K_TRUE, hl[K_TRUE], "o", color=REAL, markersize=9, zorder=3, label=f"k = {K_TRUE}, the true count")
    ax.axhline(true_hl, color=GREY, linewidth=1.6, linestyle="--", label=f"true residual ({true_hl:.0f} days)")
    ax.axvline(K_TRUE, color=REAL, linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_ylim(0, max(max(hl.values()), true_hl) * 1.18)
    ax.set_xlabel("number of factors removed, k (log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(fontsize=10, loc="lower right")


def residual_detail():
    """The synthetic stock of the notebooks/01a market under three choices of k (left), and its fitted half life
    over the whole k grid (right)."""
    plt = _plt()
    ex = pd.read_csv(SHOW / "common_example.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    _spreads(a1, ex)
    half_life_panel(a2, {k: half_life(ex[f"k{k}"].values) for k in K_EXAMPLE}, half_life(ex.true.values),
                    "...and so does its fitted half life")
    plt.tight_layout()
    _source(fig, f"synthetic market with {K_TRUE} true factors and residuals of about 0.006 a day "
                 f"(results/narrative/showcase/common_example.csv); half life fitted over the whole spread, "
                 f"days {SIM_START} to {SIM['T'] - 1}.")
    plt.show()


def k_grid_figure(corr, hl, true_hl):
    """Over all stocks of the notebooks/01a market: mean correlation with the true residual (left) and median
    fitted half life (right) against k, with the numbers below."""
    from IPython.display import display
    plt = _plt()
    ks = sorted(corr)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 3.9))
    a1.plot(ks, [corr[k] for k in ks], "o-", color=TEXT, linewidth=1.5, markersize=5, label="estimated residual")
    a1.plot(K_TRUE, corr[K_TRUE], "o", color=REAL, markersize=9, zorder=3, label=f"k = {K_TRUE}, the true count")
    a1.axvline(K_TRUE, color=REAL, linewidth=0.8, linestyle=":")
    a1.set_xscale("log")
    a1.set_xticks(ks, [str(k) for k in ks])
    a1.minorticks_off()
    a1.set_ylim(0, 1)
    a1.set_xlabel("number of factors removed, k (log scale)")
    a1.set_ylabel("correlation with the true residual\n(mean over stocks)")
    a1.set_title("All stocks: closest to the true residual at the true k", loc="left")
    a1.legend(fontsize=10, loc="lower right")
    half_life_panel(a2, hl, true_hl, "All stocks: median fitted half life against k",
                    ylabel="median fitted half life (days)")
    plt.tight_layout()
    plt.show()
    display(pd.DataFrame({"correlation with the true residual": {k: f"{corr[k]:.2f}" for k in ks},
                          "median fitted half life (days)": {k: f"{hl[k]:.0f}" for k in ks}}).T
            .rename_axis("k", axis=1).assign(**{"true residual": ["1.00", f"{true_hl:.0f}"]}))


def residual_detail_over_time():
    """The CRSP-calibrated synthetic stock under three choices of k (left), and the fitted half life of each spread
    over time (right). Used by notebooks/01_methods.ipynb."""
    plt = _plt()
    ex = pd.read_csv(SHOW / "residual_example.csv")
    cols = ["true"] + [f"k{k}" for k in K_SHOWN]
    names = ["true residual"] + [f"k = {k}" + (" (true count)" if k == 13 else "") for k in K_SHOWN]
    colors = [GREY, FOURTH, REAL, THIRD]
    widths = (2.4, 1.3, 1.3, 1.3)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.0), sharex=True)
    for c, n, col, lw in zip(cols, names, colors, widths):
        a1.plot(ex.day, ex[c], color=col, linewidth=lw, label=n)
    a1.set_xlabel("trading day")
    a1.set_ylabel("spread (cumulative log residual)")
    a1.legend(fontsize=10, loc="upper left")
    a1.set_title("One synthetic stock: the spread depends on k", loc="left")
    days = ex.day.values[FIT_WINDOW - 1:]
    for c, n, col, lw in zip(cols, names, colors, widths):
        a2.plot(days, rolling_half_life(ex[c].values), color=col, linewidth=lw, label=n)
    a2.set_yscale("log")
    a2.set_yticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    a2.minorticks_off()
    a2.axvspan(ex.day.min(), days[0], color=GREY, alpha=0.12, linewidth=0)
    a2.text(ex.day.min() + 6, 0.97, f"first {FIT_WINDOW} days\nfill the window", transform=a2.get_xaxis_transform(),
            va="top", fontsize=10, color=TEXT2)
    a2.set_xlabel("trading day")
    a2.set_ylabel(f"fitted half life (days, log scale)\nover the past {FIT_WINDOW} days")
    a2.legend(fontsize=10, loc="lower left")
    a2.set_title("...and so does its fitted half life over time", loc="left")
    plt.tight_layout()
    _source(fig, f"synthetic market with 13 known factors, residual volatility calibrated to CRSP residual statistics "
                 f"(results/narrative/showcase/residual_example.csv). Right: AR(1) fit of the spread level on a rolling "
                 f"{FIT_WINDOW} day window, half life ln 0.5 / ln phi.")
    plt.show()


def k_rules():
    """The five counting rules on CRSP."""
    plt = _plt()
    k = pd.read_csv(NAR / "k_rules_summary.csv")
    idea = {"k_mp": "eigenvalues above the noise edge", "k_gap": "the largest gap between eigenvalues",
            "k_ah": "the largest ratio of neighbouring eigenvalues", "k_bai_ng": "an information criterion",
            "k_onatski": "the edge of the bulk, estimated"}
    fig, ax = plt.subplots(figsize=(10, 3.4))
    y = np.arange(len(k))
    ax.errorbar(k["median"], y, xerr=[k["median"] - k.p10, k.p90 - k["median"]], fmt="o", color=REAL, capsize=3, markersize=7)
    ax.set_yticks(y, [f"{n}: {idea[r]}" for n, r in zip(k.name, k.rule)], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("number of factors k (median day; bar: 10th to 90th percentile)")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_title("Five counting rules, five ideas of what is noise: k from 1 to about 20", loc="left")
    plt.tight_layout()
    _source(fig, "CRSP, the rules applied to each day's correlation matrix of the past year's returns, 2000 to 2025 "
                 "(results/narrative/k_rules_summary.csv).")
    plt.show()


def disagreement():
    """How much the residualizations agree per stock, on real data and on the null."""
    plt = _plt()
    s = pd.read_csv(NAR / "dependence_pairs_summary.csv")
    s = s[(s.period == "all") & (s.W == 60) & (s.fit == "d1c")]
    n_methods, months = len(set(s.a) | set(s.b)), int(s.months.max())
    s = s.rank_corr_b.sort_values().values
    r = pd.read_csv(NAR / "resid_r2_crsp.csv")
    r = r[r.stat == "rank_corr_phi"].copy()
    r["pair"] = r.a.map(METHOD_NAMES).fillna(r.a) + " / " + r.b.map(METHOD_NAMES).fillna(r.b)
    r["level"] = (r.after_burst + r.calm_before) / 2
    pairs = list(dict.fromkeys(r.pair))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
    a1.plot(np.arange(len(s)), s, "o", color=REAL, markersize=3)
    a1.axhline(np.median(s), color=TEXT2, linewidth=0.9, linestyle="--")
    a1.text(1, np.median(s) + 0.02, f"median {np.median(s):.2f}", fontsize=10, color=TEXT2)
    a1.set_xlabel(f"pairs of methods ({n_methods} methods, {len(s)} pairs), sorted by correlation")
    a1.set_ylabel("rank correlation of the fitted $\\hat\\phi$\nacross stocks")
    a1.set_title("Real data: methods rank stocks differently", loc="left")
    for k, (kind, c, lab) in enumerate((("crsp real", REAL, "real data"), ("crsp sign_flip", NULL, "null"))):
        g = r[r.data == kind].set_index("pair").reindex(pairs)
        a2.plot(g.level, np.arange(len(pairs)) + (k - 0.5) * 0.22, "o", color=c, label=lab)
    a2.set_yticks(np.arange(len(pairs)), pairs, fontsize=10)
    a2.invert_yaxis()
    a2.set_xlabel("rank correlation of the fitted $\\hat\\phi$ across stocks")
    a2.set_title("Six of these pairs: the same on the null", loc="left")
    a2.legend(fontsize=10, loc="lower left")
    plt.tight_layout()
    _source(fig, f"CRSP, aggregates over stocks: OU fitted on 60 day windows, detrended. Left: each pair's rank "
                 f"correlation is computed every month across stocks and averaged over {months} months "
                 f"(results/narrative/dependence_pairs_summary.csv). Right: every pair among the four residualizations "
                 f"that were also refitted on flipped returns, PCA with k = 6, 18 and 50 (whose daily residuals are "
                 f"stored) and the market model; windows every 5 days without current market stress "
                 f"(results/narrative/resid_r2_crsp.csv).")
    plt.show()


def recovery():
    """Does the PCA residual find the true one, and does planted reversion survive it?"""
    plt = _plt()
    r = pd.read_csv(NAR / "e0_recovery.csv")
    v = pd.read_csv(NAR / "e0_vr.csv")
    k0 = int(r.k_true.iloc[0])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 3.9))
    for load, c, lab in (("fixed", REAL, "fixed loadings"), ("drifting", FOURTH, "drifting loadings")):
        g = r[r.loadings == load].sort_values("k")
        a1.plot(g.k, g.corr_median, "o-", color=c, label=lab)
        a1.fill_between(g.k, g.corr_q10, g.corr_q90, color=c, alpha=0.12, linewidth=0)
    a1.axvline(k0, color=TEXT2, linewidth=0.9, linestyle="--")
    a1.text(k0 + 0.5, 0.05, f"true count: {k0}", fontsize=10, color=TEXT2, transform=a1.get_xaxis_transform())
    a1.set_xlabel("number of PCA factors removed (k)")
    a1.set_ylabel("correlation with the true residual\n(median stock; band: 10th to 90th pct.)")
    a1.set_title("The PCA residual tracks the true one", loc="left")
    a1.legend(fontsize=10, loc="lower right")
    base, g = v[v.ou_share == 0].set_index("q"), v[v.ou_share == 0.4].set_index("q")
    for col, c, lab in (("vr_theory", GREY, "in theory"), ("vr_true", REAL, "true residual"), ("vr_pipeline", FOURTH, "after the PCA pipeline")):
        a2.plot(g.index, 1 - g[col] / base[col if col != "vr_theory" else "vr_true"], "o-", color=c, label=lab)
    a2.set_xlabel("horizon q (days)")
    a2.set_ylabel("reversion: drop in the variance\nratio against no planted OU")
    a2.set_title("Most of a planted reversion survives the pipeline", loc="left")
    a2.legend(fontsize=10, loc="upper left")
    plt.tight_layout()
    _source(fig, "synthetic markets with known factors and planted OU (OU share 0.4 on the right) "
                 "(results/narrative/e0_recovery.csv, e0_vr.csv).")
    plt.show()


def detrending():
    """A fitted trend biases the pull back; CRSP residual windows trend no more than noise."""
    plt = _plt()
    t2 = pd.read_csv(NAR / "trend_t2_phi.csv")
    t3 = pd.read_csv(NAR / "trend_t3_crsp.csv")
    o = t2[t2.data == "calibrated/positive/oracle"].set_index("fit")
    rw = t2[t2.data == "pure random walk"].set_index("fit")
    fits = ["none", "demeaned", "trend"]
    names = ["no trend\nterm", "demeaned", "linear trend\nfitted"]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.7))
    a1.bar(names, [o.loc[f, "mean_phi"] for f in fits], color=[REAL, FOURTH, NULL], width=0.6)
    a1.axhline(o.true_phi.iloc[0], color=TEXT2, linestyle="--", linewidth=0.9)
    a1.text(-0.4, o.true_phi.iloc[0] + 0.005, f"true value {o.true_phi.iloc[0]:.1f}", fontsize=10, color=TEXT2)
    a1.set_ylim(0.7, 0.93)
    a1.set_ylabel("mean fitted φ")
    a1.set_title("A trend term biases the fit", loc="left")
    a1.tick_params(axis="x", labelsize=11)
    a2.bar(names, [rw.loc[f, "share_admissible"] for f in fits], color=[REAL, FOURTH, NULL], width=0.6)
    a2.set_ylim(0, 1.05)
    a2.set_ylabel("share of random walks that\nlook mean reverting")
    a2.set_title("...and makes random walks look reverting", loc="left")
    a2.tick_params(axis="x", labelsize=11)
    z = t3[(t3.stat == "z_gamma") & (t3["null"] == "sign_flip") & (t3.W == 60)].set_index("data")
    for i, (kind, c, lab) in enumerate((("real", REAL, "real data"), ("sign_flip", NULL, "null"))):
        a3.bar(i, z.loc[kind, "share_above"], color=c, width=0.6)
        a3.errorbar(i, z.loc[kind, "share_above"], yerr=[[z.loc[kind, "share_above"] - z.loc[kind, "lo90"]],
                                                          [z.loc[kind, "hi90"] - z.loc[kind, "share_above"]]], color=TEXT, capsize=3)
    a3.set_xticks([0, 1], ["real data", "null"])
    a3.set_ylabel("share of 60 day windows with a\ntrend beyond the null's 95th pct.")
    a3.set_title("Real windows trend no more than noise", loc="left")
    plt.tight_layout()
    _source(fig, "left and middle: synthetic windows (true pull back 0.9, and pure random walks) "
                 "(results/narrative/trend_t2_phi.csv); right: CRSP residual windows against the sign flip null "
                 "(results/narrative/trend_t3_crsp.csv).")
    plt.show()


def nulls():
    """The sign flip and its block versions on one synthetic residual."""
    import ou_null_diagnosis as q6
    plt = _plt()
    x = pd.read_csv(SHOW / "nulls_example.csv").move.values[:, None]
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.plot(np.cumsum(x), color=REAL, linewidth=1.6, label="original")
    ax.plot(np.cumsum(flip(x[:, 0], 1)), color=NULL, label="sign flip: a new random sign every day")
    ax.plot(np.cumsum(q6.block_flip(x, 5, 2)), color=NULL, linestyle="--", label="block sign flip: one sign per 5 days")
    ax.plot(np.cumsum(q6.block_flip(x, 21, 3)), color=NULL, linestyle=":", label="block sign flip: one sign per 21 days")
    ax.set_xlabel("trading day")
    ax.set_ylabel("spread (cumulative log residual)")
    ax.legend(fontsize=10, loc="upper left")
    ax.set_title("Three nulls: the same daily sizes, reversion removed beyond the block length", loc="left")
    plt.tight_layout()
    _source(fig, f"{SYN} (results/narrative/showcase/nulls_example.csv).")
    plt.show()


def one_window():
    """Two real single windows (an AVB/UDR pair spread and a Fama-French portfolio), real and sign flipped."""
    import evidence_examples as ex
    import hmm_cfg
    import hmm_walk as hw
    plt = _plt()
    cfg, _ = hmm_cfg.load()
    s = hw.screen(cfg)
    row = hw.pair_row(s, hw.choose_pair(s))
    J = hw.load_pair(cfg, row)
    pair = (J.a - row["alpha"] - row["beta"] * J.b).loc["2017-01-01":"2018-12-31"]
    tk, X = ex.ff_series(0)
    ff = X.loc["2019-01-01":].iloc[:126]
    fig, ax = plt.subplots(4, 2, figsize=(12, 8.8), gridspec_kw={"height_ratios": [2, 1, 2, 1]})
    for top, (S, title, unit) in zip((0, 2), ((pair, f"Pair spread {row['ticker_a']}/{row['ticker_b']}, 2017 to 2018", "spread (log price)"),
                                            (ff, "Fama-French portfolio, a 126 day window from January 2019", "excess log index"))):
        _real_vs_flip(ax[top], ax[top + 1], S.index, np.diff(S.values - S.values[0], prepend=0.0), source_dates=True)
        ax[top, 0].set_ylabel(unit)
        ax[top + 1, 0].set_ylabel("daily move")
        ax[top, 0].text(0.0, 1.16, title, transform=ax[top, 0].transAxes, fontsize=10.5, color=TEXT, fontweight="bold")
    fig.suptitle("One window says little: the pair looks less reverting than its flipped copy, the portfolio more",
                 x=0.01, ha="left", fontsize=11)
    plt.tight_layout()
    _source(fig, f"top: Yahoo Finance daily prices, log {row['ticker_a']} minus {row['beta']:.2f} times log {row['ticker_b']}, "
                 f"hedge ratio fitted on 2006 to 2014 (our HMM data, not in this repo); bottom: Kenneth R. French Data "
                 f"Library, daily excess log index of the portfolio \"{tk.split('__')[-1]}\" of the 100 size and book to "
                 f"market portfolios. Same flip as in the README.")
    plt.show()


def one_window_spread():
    """Across all 126 day windows of the same pair: fitted pull back, real against sign flipped."""
    import hmm_cfg
    import hmm_walk as hw
    plt = _plt()
    cfg, _ = hmm_cfg.load()
    s = hw.screen(cfg)
    row = hw.pair_row(s, hw.choose_pair(s))
    J = hw.load_pair(cfg, row)
    Y = (J.a - row["alpha"] - row["beta"] * J.b).values
    real, nul = [], []
    for i, start in enumerate(range(0, len(Y) - 126, 21)):
        w = Y[start:start + 126]
        d = np.diff(w, prepend=w[0])
        real.append(ar1_phi(w))
        nul.append(ar1_phi(np.cumsum(flip(d, seed=100 + i))))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    bins = np.linspace(min(real + nul), 1.02, 30)
    ax.hist(real, bins=bins, color=REAL, alpha=0.55, label="real")
    ax.hist(nul, bins=bins, color=NULL, alpha=0.55, label="null")
    ax.axvline(np.median(real), color=REAL, linewidth=1.2, linestyle="--")
    ax.axvline(np.median(nul), color=NULL, linewidth=1.2, linestyle="--")
    ax.set_xlabel("fitted φ on a 126-day window (1 = no pull back)")
    ax.set_ylabel("windows")
    ax.set_title(f"{len(real)} windows of one pair: real and null overlap, only the pooled comparison separates them", loc="left")
    ax.legend(fontsize=10, loc="upper left")
    plt.tight_layout()
    _source(fig, f"Yahoo Finance daily prices of {row['ticker_a']} and {row['ticker_b']}, 2006 to 2024, windows every 21 "
                 f"days (our HMM data, not in this repo); dashed lines: medians.")
    plt.show()


def power_detail():
    """Power for constant, episodic and switching reversion, on the true residual and through PCA."""
    plt = _plt()
    pp = pd.read_csv(NAR / "power_pca.csv")
    reg = pd.read_csv(NAR / "power_regime" / "summary.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.0), sharey=True)
    for (kind, res), c, ls, lab in ((("constant", "true"), REAL, "-", "constant, true residual"),
                                    (("constant", "pca"), FOURTH, "-", "constant, after PCA"),
                                    (("episodes", "true"), REAL, ":", "in episodes, true residual"),
                                    (("episodes", "pca"), FOURTH, ":", "in episodes, after PCA")):
        g = pp[(pp.kind == kind) & (pp.residual == res)].sort_values("pi")
        a1.plot(g.pi, g.pooled_detect_rate, "o", color=c, linestyle=ls, label=lab)
    a1.set_xlabel("planted OU share (in a fifth of the stocks)")
    a1.set_ylabel("share of simulated markets\nwhere real beats the null")
    a1.set_title("Constant reversion is found; episodes much less", loc="left")
    a1.legend(fontsize=10, loc="upper left")
    for arm, c, lab in (("true", REAL, "true residual"), ("pca", FOURTH, "after PCA")):
        g = reg[(reg.kind == "switching") & (reg.arm == arm)].sort_values("pi_stress")
        a2.errorbar(g.pi_stress, g.pooled_detect, yerr=[g.pooled_detect - g.pooled_lo90, g.pooled_hi90 - g.pooled_detect],
                    fmt="o-", color=c, capsize=3, label=lab)
    a2.set_xlabel("OU share in stressed periods (15% of days)")
    a2.set_title("Reversion that switches on in stress: lost through PCA", loc="left")
    a2.legend(fontsize=10, loc="upper left")
    for a in (a1, a2):
        a.set_ylim(-0.03, 1.05)
    _thresholds(a2)
    a1.axhline(0.8, color=TEXT2, linewidth=0.9, linestyle="--")
    a1.axhline(0.05, color=NULL, linewidth=0.9, linestyle="--")
    plt.tight_layout()
    _source(fig, "synthetic markets; left: 10 simulations per point (results/narrative/power_pca.csv); right: "
                 "market of CRSP size with GARCH variance, 90% intervals (results/narrative/power_regime/summary.csv). "
                 "Dashed lines: 80% and the 5% false alarm rate.")
    plt.show()


ENDPOINTS = {"P1": "groups stable over time", "P2": "groups predict skill", "P3": "significant group features",
             "P4": "spread across stocks", "P5": "spread across years", "P6": "local model beats global",
             "P7": "any global signal", "P8": "transfer across sectors", "P9": "transfer across clusters"}


FOUND_NONE_SOURCE = {
    "methods": "CRSP, pooled over stocks and days, detrended fit; for the filters the bar is the range of the null draws, "
               "centred on their mean (results/narrative/ou_by_method.csv, q7_gated.csv).",
    "conditions": "CRSP, fitted on years to 2014, measured on 2015 to 2018 (results/narrative/env_models_*.csv).",
    "subgroups": "CRSP, nine endpoints, each against 19 sign flip draws; none is positive after a Holm correction "
                 "(results/narrative/heterogeneity/).",
}


def found_none(part=None):
    """The three places we looked for per stock reversion, each against the null: part = "methods" (residualizations
    and filters), "conditions" (market conditions as a warning) or "subgroups" draws that panel alone; no part draws
    all three side by side."""
    plt = _plt()
    if part is not None:
        fig, ax = plt.subplots(figsize={"methods": (8.5, 4.4), "conditions": (8, 3.6), "subgroups": (8, 4.2)}[part])
        {"methods": _found_methods, "conditions": _found_conditions, "subgroups": _found_subgroups}[part](ax)
        plt.tight_layout()
        _source(fig, FOUND_NONE_SOURCE[part])
        plt.show()
        return
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.15, 1, 1.15]})
    _found_methods(a1)
    _found_conditions(a2)
    _found_subgroups(a3)
    fig.suptitle("No residualization, filter, market condition or subgroup shows OU skill beyond the null", x=0.01, ha="left", fontsize=11)
    plt.tight_layout()
    _source(fig, "CRSP. Left: pooled over stocks and days, detrended fit; for the filters the bar is the range of the null draws, centred on their mean (results/narrative/ou_by_method.csv, q7_gated.csv). "
                 "Middle: fitted on years to 2014, measured on 2015 to 2018 (results/narrative/env_models_*.csv). Right: nine endpoints, each "
                 "against 19 sign flip draws; none is positive after a Holm correction (results/narrative/heterogeneity/).")
    plt.show()


def _found_methods(a1):
    fit = "detrended (D1 c, D2 a)"
    m = pd.read_csv(NAR / "ou_by_method.csv")
    m = m[m.fit == fit].set_index("method")
    q = pd.read_csv(NAR / "q7_gated.csv")
    q = q[(q.period == "all") & (q.fit == fit)]
    rows = [(METHOD_NAMES.get(k, k).replace("\n", " "), m.loc[k, "real_pooled"], m.loc[k, "null_min"], m.loc[k, "null_max"])
            for k in m.index]
    gates = {"none": "all windows", "admissible": "pull back in range", "adf": "unit root rejected", "both": "both filters"}
    for g, lab in gates.items():
        real = q[(q.kind == "real") & (q.gate == g)].iloc[0]
        nul = q[(q.kind == "sign_flip") & (q.gate == g)].iloc[0]
        rows.append((f"PCA, k = 18, {lab}", real.pooled_skill, nul.pooled_skill - nul.pooled_skill_range / 2,
                     nul.pooled_skill + nul.pooled_skill_range / 2))
    y = np.arange(len(rows))
    for i, (lab, real, lo, hi) in enumerate(rows):
        a1.plot([lo, hi], [i, i], color=NULL, linewidth=5, alpha=0.5, solid_capstyle="round", label="null (range of draws)" if i == 0 else None)
        a1.plot(real, i, "o", color=REAL, markersize=7, label="real" if i == 0 else None)
    a1.axhline(len(m) - 0.5, color=GREY, linewidth=0.8)
    a1.set_yticks(y, [r[0] for r in rows], fontsize=10)
    a1.invert_yaxis()
    a1.set_xlabel("pooled OU skill against a random walk\n(60-day windows, 5 days ahead)")
    a1.set_title("Residualizations and filters", loc="left")
    a1.legend(fontsize=10, loc="upper left")


def _found_conditions(a2):
    labels, i = [], 0
    for fname, suf in (("no detrending", ""), ("detrended", "_d1c_d2a")):
        for model, mname in (("c", "logistic"), ("gbdt_c", "gradient-boosted trees")):
            for k, (kind, c, lab) in enumerate((("real", REAL, "real"), ("null", NULL, "null"))):
                tag = f"pca18{'_null' if kind == 'null' else ''}{suf}"
                r = pd.read_csv(NAR / f"env_models_{tag}.csv").set_index("model").loc[model]
                a2.errorbar(r.gain_vs_b_pct, i + (k - 0.5) * 0.3, xerr=[[r.gain_vs_b_pct - r.gain_lo_pct], [r.gain_hi_pct - r.gain_vs_b_pct]],
                            fmt="o", color=c, capsize=3, markersize=6, label=lab if i == 0 else None)
            labels.append(f"{mname}, {fname}")
            i += 1
    a2.axvline(0, color=GREY, linewidth=0.8)
    a2.set_yticks(range(len(labels)), labels, fontsize=10)
    a2.invert_yaxis()
    a2.set_xlabel("gain in log loss over OU's own statistics, %\n(90% interval)")
    a2.set_title("Market conditions as a warning", loc="left")
    a2.legend(fontsize=10, loc="upper right")


def _found_subgroups(a3):
    for f, mk, lab in (("crsp_primary_endpoints.csv", "o", "detrended"), ("crsp_none_primary_endpoints.csv", "s", "no detrending")):
        e = pd.read_csv(NAR / "heterogeneity" / f)
        a3.plot(e.z, np.arange(len(e)), mk, color=REAL, markersize=6, mfc="white" if mk == "s" else REAL, label=lab)
    a3.axvspan(-1.645, 1.645, color=NULL, alpha=0.15, linewidth=0, label="null: 90% band")
    a3.axvline(0, color=NULL, linewidth=1)
    a3.set_yticks(range(len(e)), [ENDPOINTS[x.split("_")[0]] for x in e.endpoint], fontsize=10)
    a3.invert_yaxis()
    a3.set_xlabel("real against the null\n(null standard deviations)")
    a3.set_title("Subgroups (fixed before the run)", loc="left")
    a3.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["examples"]:
        build_examples()
    else:
        print(__doc__)
