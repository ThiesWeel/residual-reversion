"""Build the HMM notebook (notebooks/03_hmm.ipynb).

The text lives here, not in the notebook: edit CELLS, then rebuild and execute. Every number in the text is a [[key]]
placeholder filled by numbers() from the stored results (results/narrative/route/): the 42 pair run and the CRSP
aggregates. The CRSP section reads aggregates only and names no stock. The walk-through fits one Yahoo pair live.
The working version of this notebook, with the settings cell and the rerun tool, is notebooks/private/hmm_workbench.ipynb.
tests/test_presentations.py checks that the notebook's text equals its template filled with the current numbers.
  python narrative/route/make_hmm_presentation.py --force
  cd notebooks && python -m nbconvert --to notebook --execute --inplace 03_hmm.ipynb
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hmm_walk as hw  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "archive" / "notebooks" / "03_hmm.ipynb"   # archived 7 December 2026
RES = ROOT / "results" / "narrative" / "route"
PLACEHOLDER = re.compile(r"\[\[([A-Za-z0-9_]+)\]\]")


def render(t, N):
    return PLACEHOLDER.sub(lambda m: N[m.group(1)], t)


def pct(x):
    return f"{100 * x:.0f}%"


def numbers():
    import pandas as pd
    cfg, meta, s, sh, rule, n = hw.setup()
    N = {"ci": "90%", "coint_level": "5%", "hr_min": str(cfg["drop_hedge_ratio_below"]), "bh": pct(cfg["bh_q"]), "n_pairs": str(n)}

    def share(base, metric, col="share_better"):
        return float(sh[(sh.baseline == base) & (sh.metric == metric)][col].iloc[0])

    N.update(p_g=pct(share("ar1_garch", "log_score")), p_t=pct(share("ar1_tgarch", "log_score")),
             p_t_hi=pct(share("ar1_tgarch", "log_score", "hi90")), p_t_worse=pct(share("ar1_tgarch", "log_score", "share_worse")),
             p_rw_crps=pct(share("rw_garch", "crps")), p_t_crps=pct(share("ar1_tgarch", "crps")),
             p_count=str(int(rule.pairs_counting.iloc[0])))
    steps, _ = hw.decision_table(s, hw.choose_pair(s))
    left = steps["pairs left"].tolist()
    N.update(cand=str(left[0]), screened=str(left[2]))
    row = s[s.pair == "AVB_UDR"].iloc[0]
    N.update(pair_beta=f"{row.beta:.2f}", pair_hl=f"{row.halflife_days:.0f}",
             r3_pairs=str(int(pd.read_csv(RES / "hmm3_rule.csv").query("variant == 'b'").pairs.iloc[0])))
    nu = pd.read_csv(RES / "hmm3_nu.csv").set_index("variant").loc["b"]
    N["t_nu"] = f"{nu['50%']:.1f}"

    cs = pd.read_csv(RES / "hmm_crsp_summary.csv")
    cs = cs[cs.subset == "all folds"].set_index(["metric", "baseline"])
    cr = pd.read_csv(RES / "hmm_crsp_rule.csv").iloc[0]
    meta_c = json.loads((RES / "hmm_crsp_meta.json").read_text(encoding="utf-8"))
    N.update(c_n=str(int(cr.stocks)), c_count=str(int(cr.stocks_counting)),
             c_g=str(int(cs.loc[("log_score", "ar1_garch"), "better_bh"])),
             c_t=str(int(cs.loc[("log_score", "ar1_tgarch"), "better_bh"])),
             c_t_worse=str(int(cs.loc[("log_score", "ar1_tgarch"), "worse_bh"])),
             c_rw_crps=str(int(cs.loc[("crps", "rw_garch"), "better_bh"])),
             c_rw_crps_worse=str(int(cs.loc[("crps", "rw_garch"), "worse_bh"])),
             c_folds=f"{meta_c['folds']:,}", c_days=f"{meta_c['test_days']:,}")
    ch = pd.read_csv(RES / "hmm_crsp_choice.csv").set_index("model").share
    q = pd.read_csv(RES / "hmm_crsp_quality.csv").set_index("model")
    N.update(c_choice_A=pct(ch["A"]), c_choice_B=pct(ch["B"]), c_choice_C=pct(ch["C"]),
             c_nc_C=pct(q.loc["C", "not_converged_share"]), c_bound_C=pct(q.loc["C", "at_bound_share"]))
    k = pd.read_csv(RES / "hmm_crsp_state_contrast.csv").set_index("chosen")
    N.update(c_reg_folds=str(int(k.loc["B and C", "folds"])), c_var_ratio_C=f"{k.loc['C', 'var_ratio_median']:.0f}",
             c_use_hv=pct(k.loc["B and C", "use_high_var_median"]), c_hv_rare=pct(k.loc["B and C", "use_high_var_below_10pct"]),
             c_main_phi=f"{k.loc['B and C', 'phi_main_median']:.3f}", c_main_hl=pct(k.loc["B and C", "hl_main_above_63"]),
             c_hv_phi_B=f"{k.loc['B', 'phi_high_var_median']:.2f}")
    return N


CELLS = [
    ("md", r"""# Regimes in spreads: a hidden Markov model against single-regime models

OU's reversion in residual spreads is small and shows only when ranking which spreads close (CNN and TCN notebook); here we test whether a model with regimes forecasts spreads better than one without.

**Findings.**
* On [[n_pairs]] stock pairs chosen without look-ahead, a three-state hidden Markov model (HMM) forecasts the next day's spread distribution significantly better than a Gaussian AR(1)+GARCH in [[p_g]] of pairs, but better than a Student t AR(1)+GARCH in [[p_t]] ([[ci]] interval up to [[p_t_hi]]), and worse in [[p_t_worse]].
* In CRPS, which judges where the forecast is centred, it beats a random walk in only [[p_rw_crps]] of pairs.
* On [[c_n]] CRSP residual spreads, the regime model chosen per fold beats the Gaussian AR(1)+GARCH in [[c_g]] of [[c_n]] stocks and the Student t version in [[c_t]] (worse in [[c_t_worse]]).
* The fitted extra states describe rare large moves: on CRSP the typical fit has a main state with $\phi$ near 1 and a second state used on [[c_use_hv]] of days with far larger variance. Such a mixture is a heavy-tailed distribution, which a Student t gives without regimes.

**Limitation.** The pair results use the original code's estimation: one EM restart, at most 20 iterations and tight GARCH bounds. The CRSP run uses 5 restarts, 100 iterations and looser bounds, and its three-state fits still stop at the iteration cap in [[c_nc_C]] of folds. The claim is about this HMM as estimated.

1. Pairs chosen without look-ahead
2. The data and the spread
3. Models, scores and the decision rule
4. One fold in detail
5. Scores on this pair, and fit quality
6. All pairs and CRSP
7. Why heavy tails and not regimes
8. Conclusion and limitations"""),
    ("code", r"""import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "narrative" / "route"))
import numpy as np, pandas as pd
from IPython.display import display, Markdown
import hmm_walk as hw
cfg, meta, S, SH, RULE, NPAIRS = hw.setup()   # config, clean screen, stored full run
PAIR = hw.choose_pair(S)                          # AVB/UDR, two residential REITs
ROW = hw.pair_row(S, PAIR)"""),
    ("md", r"""## 1. Pairs chosen without look-ahead

Of [[cand]] candidate pairs, [[screened]] pass a cointegration screen on 2006 to 2014 and [[n_pairs]] survive the drop rules; the models see only data from 2015 on."""),
    ("code", r"""steps, detail = hw.decision_table(S, PAIR)
display(steps)
detail.T[["industry", "beta", "halflife_days", "johansen_pass", "screen_days", "test_days"]]"""),
    ("md", r"""A candidate is a pair of tickers in the same industry dataset. The screen asks for cointegration (Engle Granger in either direction or Johansen, at [[coint_level]]) and a spread half life under 252 days. The drop rules remove hedge ratios under [[hr_min]], legs with stale prices, data errors in the screen period, and pairs with NGD, whose prices have a known bad move in September 2008 (`HMM_DESIGN.md`, R3-4 and R3-5). Nothing the models are judged on was used to choose the pairs.

Against Rerun 3 ([[r3_pairs]] pairs) we always fit the hedge ratio and also drop pairs with a negative one, which leaves [[n_pairs]]. The candidate tickers are the industry datasets' lists, chosen by hand in 2025, so firms that disappeared before then are missing; prices are daily closes from Yahoo Finance.

## 2. The data and the spread

The walk-through pair, AVB/UDR, passes the screen with a hedge ratio of [[pair_beta]] and a half life of [[pair_hl]] days.

The hedge ratio comes from an ordinary least squares regression of one log price on the other over the screen period,

$$s_t = \log A_t - \hat\alpha - \hat\beta \log B_t ,$$

with $\hat\alpha$ and $\hat\beta$ fixed afterwards. Each fold's spread is centred on its training mean. Rows with a close of 0 (placeholders on US market holidays from 2018 on) are dropped. Grey: the screen period; green: the models' data."""),
    ("code", r"""J = hw.load_pair(cfg, ROW)
JT = J.loc[cfg["test_start"]:]
hw.plot_legs(cfg, J, ROW)
hw.plot_spreads(cfg, J, ROW)"""),
    ("md", r"""## 3. Models, scores and the decision rule

The HMM has two mean reverting states and one random walk state, each with its own GARCH variance; the baselines have one regime.

**The HMM.** A hidden state $z_t \in \{1, \dots, K\}$ follows a Markov chain with transition matrix $A$. Given the state, the centred spread follows

$$u_t = \mu_{z_t} + \phi_{z_t}\, u_{t-1} + \varepsilon_t, \qquad \varepsilon_t \sim N(0, h_{z_t,t}), \qquad h_{k,t} = \omega_k + a_k\, \varepsilon_{k,t-1}^2 + b_k\, h_{k,t-1},$$

with free $\mu_k$ and $\phi_k$ in the OU states and $\mu = 0$, $\phi = 1$ in the random walk state, fitted by expectation maximization (EM) on the training days. The forecast for tomorrow is a mixture of the states' normal densities, weighted by the state probabilities given the data up to today. It uses the original code's next-day variance, $\omega + a\,h + b\,h$; with the standard form $\omega + a\,\varepsilon^2 + b\,h$ the HMM beats the Student t model in no pair either (Rerun 3).

**The baselines,** fitted on the same training days: AR(1)+GARCH; the same with a linear trend; the same around a 63-day local mean; the best of these three, chosen on the first half of the folds; a random walk + GARCH; and AR(1)+GARCH with Student t errors.

**The scores,** per test day: the log score $\log p(y)$ of the outcome under the forecast density (higher is better; it rewards the right shape and width), and the CRPS, a distance between the forecast distribution and the outcome (lower is better; it mostly judges where the forecast is centred).

**The walk-forward.** Train on 504 days, forecast each of the next 63 days one day ahead with frozen parameters, then move on by 63 days.

**The decision rule,** fixed before the run: a pair counts if the HMM's log score is significantly better than both the Gaussian and the Student t AR(1)+GARCH (Diebold Mariano per pair, Benjamini Hochberg at [[bh]] across pairs). The claim survives if at least half of the pairs count."""),
    ("code", "hw.settings_table(cfg)"),
    ("md", r"""The HMM is our original model from April 2026. Two earlier checks found a bug in its CRPS and look-ahead in its choice of pairs; the third, Rerun 3, chose pairs without look-ahead and added the Student t baseline. We repeat Rerun 3 with the changes of section 1.

## 4. One fold in detail

In the first fold of AVB/UDR two states do the work and differ in reversion, while the third is degenerate. The fit on that fold's training days: each state's parameters, the transition matrix and the most likely state on each day."""),
    ("code", r"""VARIANT, FOLD = cfg["spread_variants"][0], 0
U_RAW, U_TR, U_TE, D_TR, D_TE = hw.fold_arrays(cfg, JT, ROW, VARIANT, FOLD)
ST, FIT = hw.fit_fold(cfg, U_TR)
display(hw.params_table(FIT, ST).round(4))
display(pd.DataFrame(FIT["A"]).round(3).rename_axis("from state"))   # transition matrix
hw.plot_states(FIT, ST, D_TR, U_TR)
Markdown("**In words:** " + hw.describe_fold(FIT, ST, cfg))"""),
    ("md", r"""The CRSP fits look different (section 7): there the extra state mostly carries variance. The forecast densities of the HMM, the Student t AR(1)+GARCH and the random walk + GARCH on this fold's narrowest and widest HMM forecast days; the dashed line is the outcome."""),
    ("code", "hw.plot_densities(cfg, ST, FIT, U_TR, U_TE, D_TE, FOLD)"),
    ("md", r"""On both days the three densities have nearly the same centre and differ in width and shape."""),
    ("md", r"""## 5. Scores on this pair, and fit quality

One pair and six folds illustrate the method; the decision rests on all folds of all pairs. The mean daily log score per fold (higher is better), then the HMM's cumulative advantage over three baselines with a Diebold Mariano test on these days:"""),
    ("code", r"""DAILY, EXTRAS = hw.run_folds(cfg, JT, ROW, VARIANT, 6)
display(hw.fold_table(DAILY))
hw.plot_t_comparison(DAILY)"""),
    ("md", r"""On these six folds the HMM is ahead of the Student t model as well; over all folds of all pairs, after the correction for testing many pairs, it is ahead on [[p_t]] of them (section 6).

Fit quality on these folds (one restart, at most 20 iterations) and in the stored CRSP run (5 restarts, at most 100 iterations). The full pair run stored no fit diagnostics."""),
    ("code", r"""walk = hw.fit_summary(cfg, meta, EXTRAS, ST)
hw.fit_quality(walk, f"{PAIR.replace('_', '/')}, the folds shown")"""),
    ("md", r"""With one restart and 20 iterations EM stops at the cap in the folds shown. On CRSP, with 5 restarts and 100 iterations, the three-state model still stops at the cap in [[c_nc_C]] of folds and has a parameter on a bound in [[c_bound_C]]. The results below are about the HMM as estimated here.

## 6. All pairs and CRSP

The HMM beats a Gaussian single-regime model in [[p_g]] of pairs and [[c_g]] of [[c_n]] CRSP stocks, and a Student t single-regime model in none.

**Pairs.** The stored full run on the [[n_pairs]] pairs: for each baseline, the share of pairs where the HMM is significantly better (with a [[ci]] interval) or worse, after Benjamini Hochberg. The dashed line is the decision rule's threshold of half the pairs."""),
    ("code", "hw.plot_overview(SH)"),
    ("md", r"""**CRSP.** The same test on residual spreads of single stocks (`HMM_DESIGN.md`, "Rerun CRSP", fixed before any fit):
* **Spreads:** the residuals of the main pipeline (two-stage rolling PCA with $k = 18$), cumulated into a spread, for [[c_n]] of the CNN notebook's test stocks drawn at random (seed 42) among those with at least 756 consecutive days in the universe from 2015.
* **Walk-forward:** as for the pairs, with test days from 2017: [[c_folds]] folds, [[c_days]] test days.
* **Candidates per fold,** all with one equilibrium and Gaussian errors: (A) one regime, AR(1)+GARCH; (B) two OU states with one shared GARCH; (C) two OU states and a random walk state, GARCH per state. EM with 5 restarts and at most 100 iterations; per fold the candidate with the lowest Bayesian information criterion (BIC) forecasts the test days.
* **Decision rule:** as for the pairs, per stock."""),
    ("code", "hw.plot_crsp_choice()"),
    ("code", "hw.results_table(SH, NPAIRS)"),
    ("md", r"""BIC chooses a regime model in most folds (B in [[c_choice_B]], C in [[c_choice_C]]). Under the decision rule [[p_count]] of [[n_pairs]] pairs and [[c_count]] of [[c_n]] stocks count, so the claim that regimes add predictive value does not survive on either.

## 7. Why heavy tails and not regimes

The fitted regimes mostly describe rare large moves, which a single heavy-tailed distribution describes as well.

When the states differ mainly in variance, the forecast is a mixture of normal densities with nearly the same centre and different widths: a scale mixture, whose tails are heavier than a normal's. It beats a Gaussian model almost by construction, and a Student t, itself a scale mixture of normals, ties with it or beats it. The Student t baseline's fitted degrees of freedom have a median of [[t_nu]] over the pair folds of Rerun 3, so heavy tails are there to be captured. Regimes add something only if the states differ in mean or $\phi$ in a way that persists. The stored CRSP fits, over the [[c_reg_folds]] folds where BIC chose a regime model:"""),
    ("code", "hw.state_contrast()"),
    ("md", r"""The main state carries the spread on most days with $\phi$ near 1 (median [[c_main_phi]]; half life over 63 days in [[c_main_hl]] of folds). The second state covers a median [[c_use_hv]] of days, under a tenth of them in [[c_hv_rare]] of folds. In model C it has a median [[c_var_ratio_C]] times the main state's variance; in model B, whose GARCH is shared, it instead snaps back fast (median $\phi$ of [[c_hv_phi_B]]). Either way it describes short bursts, not a persistent regime with its own pull.

The CRPS points the same way. The HMM beats a random walk in only [[p_rw_crps]] of pairs and in [[c_rw_crps]] of [[c_n]] CRSP stocks (worse in [[c_rw_crps_worse]], with a median difference of about zero), and the Student t model in none. No model here forecasts where the spread goes, as OU fails as a forecaster in the Methods notebook.

## 8. Conclusion and limitations

* **What held:** the HMM's next-day distribution is better shaped than a Gaussian single-regime model's, on pairs and on CRSP residual spreads.
* **What dissolved:** a single-regime model with Student t errors is not significantly beaten by it on any pair or stock, and beats it on [[p_t_worse]] of pairs and [[c_t_worse]] of [[c_n]] stocks; neither gains materially over a random walk in where the spread goes. The regimes capture heavy tails and bursts of volatility, not a usable pull back to equilibrium.
* **What stays open:** a better estimated HMM (more restarts, converged EM, looser bounds) and states with Student t errors. The rest of the project makes a large change unlikely, since the reversion that exists in CRSP residual spreads is small and already captured by plain OU (CNN and TCN notebook); that is a prior, not evidence.

**Limitations.**
* **Estimation:** the pair runs use the original code's settings (one restart, 20 iterations, tight GARCH bounds); the CRSP run's three-state fits stop at the cap in [[c_nc_C]] of folds.
* **Data:** the candidate tickers were chosen by hand in 2025 (possible survivorship bias), and the prices come from Yahoo Finance. The CRSP sample is [[c_n]] randomly drawn stocks.
* **Scope:** daily data; the pairs' test days run from 2017 to 2025."""),
]


def main():
    import nbformat as nbf
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} exists. Use --force to rebuild it from this script.")
    N = numbers()
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(render(s, N)) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
