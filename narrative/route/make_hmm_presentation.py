"""Build the presentable HMM procedure notebook (notebooks/hmm_procedure/hmm_procedure.ipynb).

Written 30 November 2026, replacing the first version (kept as hmm_procedure_v1.ipynb).
The notebook is yours to edit; this script refuses to overwrite it unless --force is given.
  python narrative/route/make_hmm_presentation.py [--force]
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "hmm_procedure" / "hmm_procedure.ipynb"

CELLS = []


def md(t):
    CELLS.append(nbf.v4.new_markdown_cell(t.strip()))


def code(t):
    CELLS.append(nbf.v4.new_code_cell(t.strip()))


md(r"""
# Does a regime-switching model forecast pair spreads better than a single regime?

*A step by step walk through of the HMM test, on one pair and then on all pairs. Built on 30 November 2026 from `narrative/route/make_hmm_presentation.py`; every number below is computed from the config in `narrative/route/hmm_config.yaml`.*

**The question.** A pair spread (the log price of one stock minus a multiple of another) is the classic candidate for mean reversion. Real spreads do not behave the same all the time: calm periods, turbulent periods, and periods where the relation seems to break. A hidden Markov model (HMM) with several states should capture that better than a single model. Does it, out of sample, against fair baselines?

**The short answer** is printed in the next cell, from the results over all clean pairs.
""")

code(r"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parents[1]
sys.path[:0] = [str(ROOT / "narrative" / "route"), str(ROOT / "narrative"), str(ROOT)]
import numpy as np, pandas as pd
from IPython.display import display, Markdown
import hmm_cfg, hmm_walk as hw
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)

cfg, meta = hmm_cfg.load()                  # narrative/route/hmm_config.yaml (yours to change)
REF, _ = hmm_cfg.load(hmm_cfg.RERUN3)       # Rerun 3, read only

S = hw.screen(cfg)
SH, RULE, NPAIRS = hw.overview(cfg, S)
def share(base, metric, col="share_better"):
    return float(SH[(SH.baseline == base) & (SH.metric == metric)][col].iloc[0])
display(Markdown(
    f"**On {NPAIRS} pairs chosen without look-ahead**, the 3 state HMM forecasts the spread's next day distribution "
    f"significantly better (log score) than a Gaussian AR(1)+GARCH in **{share('ar1_garch', 'log_score'):.0%}** of the pairs, "
    f"but better than a single regime **Student t** AR(1)+GARCH in **{share('ar1_tgarch', 'log_score'):.0%}** "
    f"(worse in {share('ar1_tgarch', 'log_score', 'share_worse'):.0%}). In CRPS, which judges where the forecast is centred, "
    f"it beats a random walk in only {share('rw_garch', 'crps'):.0%}. "
    f"Under the decision rule fixed before the run, the HMM's claim **{RULE.overall.iloc[0]}**: "
    f"its advantage is heavy tails, which one Student t model captures without regimes, not a better view of where the spread goes."))
""")

md(r"""
## Where this sits in the project

* **April 2026.** Your `hmm_level.py`: a 3 state HMM on the spread level (two mean reverting OU states and one random walk state, each with its own GARCH variance), on a few pairs. It looked clearly better than single regime models, mainly through a much sharper CRPS.
* **29 and 30 November.** Three checks, each stricter than the last:
  1. the sharp CRPS was a bug in the score (Step 1);
  2. the pairs had been chosen with look-ahead: the screen used every test day (Step 2 and the data section of E7);
  3. on pairs chosen without look-ahead, a stronger single regime baseline with heavy tailed errors was added (Rerun 3).
* **This notebook** shows exactly what Rerun 3 did, one step at a time, so that every choice can be checked and changed. Two changes against Rerun 3 are already in the config: the hedge ratio is always fitted (no hedge ratio 1 spread), and a pair with a negative hedge ratio is dropped.

**How to use it.** Run the cells top to bottom. Change settings only in **EDIT HERE**. The walk through fits one pair and a few folds, so it runs in a few minutes; the result over all pairs (section 9) comes from the stored full run. To run a changed setup on all pairs, save it at the end and run the printed command.
""")

md(r"""
## The setup

The settings that matter most for reading the result. The full list, with what each one did in your original code and who chose it, is in `hmm_cfg.table(cfg, meta, REF)`.
""")

code(r"""
display(hw.key_table(cfg, meta, REF))
""")

md(r"""
### EDIT HERE

Override any setting, then run this cell and everything below it. It prints what differs from Rerun 3.
""")

code(r"""
# ── EDIT HERE ─────────────────────────────────────────────────────────────────
# cfg["restarts"] = 5                                      # EM restarts per fold (your code: 1)
# cfg["em_max_iter"] = 200                                 # EM iterations (your code: 20)
# cfg["garch_mstep_bounds"] = [1e-08, 0.9, 0.999]          # looser GARCH bounds (your code: 0.45, 0.9499)
# cfg["state_errors"] = ["student_t", "student_t", "student_t"]   # heavy tails inside each state
# cfg["states"] = ["ou", "rw"]                             # fewer states
# cfg["hedge_ratio_b"] = "per_fold_ols"                    # refit the hedge ratio on every fold's training days
# cfg["forecast_variance"] = ["corrected", "as_coded"]     # make the corrected variance the main model

PAIR = None          # None: a representative clean pair (AVB/UDR, two residential REITs)
VARIANT = cfg["spread_variants"][0]
MAX_FOLDS = 6        # folds run in the walk through (about 10 to 30 seconds each)
FOLD = 0             # the fold shown in detail
# ───────────────────────────────────────────────────────────────────────────────
hmm_cfg.check_locked(cfg)
for k, old, new in hmm_cfg.diff(cfg, REF):
    print(f"differs from Rerun 3:  {k}: {old}  ->  {new}")
S = hw.screen(cfg)
PAIR = PAIR or hw.choose_pair(S)
print(f"\nthe pair of the walk through: {PAIR}")
""")

md(r"""
## 1. Choosing pairs without look-ahead

A pair is only a candidate if its two stocks are in the same industry dataset. Each candidate is then tested for cointegration **on 2006 to 2014 only**: Engle Granger in both directions or Johansen, and a half life of the spread below a year. The models are trained and tested **from 2015 on**, so nothing the models are judged on was used to choose the pairs. The drop rules then remove pairs that are not real pairs: a hedge ratio below 0.3 (or negative), a leg with stale prices, a data error in the screen period, and NGD.

**What to look for:** how much the funnel narrows, and whether the chosen pair passes every step for the right reasons.
""")

code(r"""
steps, detail = hw.decision_table(S, PAIR)
display(steps); display(detail.T)
ROW = hw.pair_row(S, PAIR)
""")

md(r"""
## 2. The data

Daily closes from your Yahoo DuckDB, as log prices. Rows with a close of 0 (placeholders on US market holidays from 2018 on) are dropped. Grey: the screen period; green: the period the models see.

**What to look for:** that the two legs move together over the years, and no jumps that look like data errors.
""")

code(r"""
J = hw.load_pair(cfg, ROW)
hw.plot_legs(cfg, J, ROW)
JT = J.loc[cfg["test_start"]:]
print(f"{len(J)} days in all; {len(JT)} from {cfg['test_start']} (the models' data)")
""")

md(r"""
## 3. The spread

The hedge ratio is fitted, never assumed: an OLS regression of one log price on the other over the screen period,

$$
s_t = \log A_t - \hat\alpha - \hat\beta \log B_t ,
$$

with $\hat\alpha$ and $\hat\beta$ fixed afterwards (`hedge_ratio_b = screen_ols_fixed`; `per_fold_ols` refits them on each fold's training days instead). Each fold's spread is centred on its training mean before the models see it.

**What to look for:** a spread that wanders around a level rather than trending for years. Grey: the first training window.
""")

code(r"""
hw.plot_spreads(cfg, J, ROW)
""")

md(r"""
## 4. The models and how they are judged

**The HMM.** A hidden state $z_t \in \{1, \dots, K\}$ follows a Markov chain with transition matrix $A$. Given the state, the centred spread follows

$$
u_t = \mu_{z_t} + \phi_{z_t}\, u_{t-1} + \varepsilon_t, \qquad \varepsilon_t \sim N(0, h_{z_t,t}), \qquad h_{k,t} = \omega_k + a_k\, \varepsilon_{k,t-1}^2 + b_k\, h_{k,t-1},
$$

with OU states (free $\mu_k$, $\phi_k$) and a random walk state ($\mu = 0$, $\phi = 1$). It is fitted by EM on the training days. **The forecast** for tomorrow is a mixture of the states' normal densities, weighted by the state probabilities *given the data up to today* (filtered, not smoothed: checked in the code, so the forecast uses no future data).

**The baselines,** all single regime and fitted on the same training days: AR(1)+GARCH; the same with a linear trend; the same around a 63 day local mean (both can follow a drifting level); the best of these three, chosen on the first half of the folds; a random walk + GARCH; and **AR(1)+GARCH with Student t errors**, whose heavy tails are the main suspect for anything the HMM gains.

**The scores,** per test day: the **log score** $\log p(y)$ of what happened under the forecast density (higher is better; it rewards the right shape and width) and the **CRPS**, a distance between the forecast distribution and the outcome in the spread's units (lower is better; it mostly judges where the forecast is centred).

**The decision,** fixed before the run: a pair counts if the HMM's log score is significantly better than both AR(1)+GARCH and the Student t version (Diebold Mariano test per pair, Benjamini Hochberg at 10% across pairs). The claim survives if at least half of the pairs count.
""")

md(r"""
## 5. The walk-forward

Train on 504 days, forecast each of the next 63 days one day ahead with the parameters frozen, then move on by 63 days. Every test day is forecast by a model that has never seen it.
""")

code(r"""
F = hw.plot_folds(cfg, JT)
print(f"{len(F)} folds on this pair; the walk through runs the first {min(MAX_FOLDS, len(F))}")
""")

md(r"""
## 6. Inside one fold

The HMM fitted on one fold's training days: the parameters of each state, the transition matrix, every EM restart, and which state the model thinks the spread was in on each day.

**What to look for:**
* Do the states differ in **reversion** (half life, level) or only in **volatility**? An HMM meant to find "reverting" and "broken" regimes should show the first.
* Is every state used, and do the states switch at sensible moments?
* Did EM converge, and are any parameters stuck on a bound?
""")

code(r"""
U_RAW, U_TR, U_TE, D_TR, D_TE = hw.fold_arrays(cfg, JT, ROW, VARIANT, FOLD)
ST, FIT = hw.fit_fold(cfg, U_TR)
display(hw.params_table(FIT, ST).round(4))
print("transition matrix (row: from, column: to)"); display(pd.DataFrame(FIT["A"]).round(3))
print("EM restarts"); display(pd.DataFrame(FIT["restarts"]))
hw.plot_states(FIT, ST, D_TR, U_TR)
display(Markdown("**In words:** " + hw.describe_fold(FIT, ST, cfg)))
""")

md(r"""
## 7. What the forecasts look like

The HMM's one day ahead mixture against the Student t AR(1)+GARCH and the random walk + GARCH, on the test day where the HMM's forecast is narrowest and where it is widest. The dashed line is what happened.

**What to look for:** whether the HMM's density differs from the Student t's mainly in its **centre** (a view of where the spread goes) or mainly in its **tails** (how likely large moves are).
""")

code(r"""
hw.plot_densities(cfg, ST, FIT, U_TR, U_TE, D_TE, FOLD)
""")

md(r"""
## 8. Scores on this pair

The mean daily log score per fold for every model (higher is better), then the HMM's cumulative advantage over three baselines, with a Diebold Mariano test on these days. One pair and a few folds: an illustration, not the decision.
""")

code(r"""
DAILY, EXTRAS = hw.run_folds(cfg, JT, ROW, VARIANT, MAX_FOLDS)
display(hw.fold_table(DAILY))
display(hw.plot_t_comparison(DAILY))
""")

md(r"""
## 9. All clean pairs

The stored full run (Rerun 3's model settings) on the pairs and spread of this config. For each baseline: the share of pairs where the HMM is significantly better (blue, with a 90% interval) or significantly worse (orange), after Benjamini Hochberg. The dashed line is the decision rule's threshold of half the pairs.

**How to read it:** above the line against the Gaussian baselines in log score means the HMM's distribution has a better shape than a normal one; at zero against the Student t means a single heavy tailed model already has that shape. The right panel shows whether anything is left for the centre of the forecast.

*If you changed a model setting above, this section still shows the stored run: save the config and run the printed command to get it for your setup.*
""")

code(r"""
hw.plot_overview(SH)
display(SH.assign(baseline=SH.baseline.map(hw.BASE_NAMES)).round(3))
print("decision rule:"); display(RULE)
""")

md(r"""
## 10. Can the fit be trusted?

Automatic checks on the folds run above: parameters on a bound, unused or collapsing states, unconverged or unstable EM, and settings that differ from your original `hmm_level.py`.

**What to look for:** with Rerun 3's settings (one restart, 20 EM iterations, tight GARCH bounds) the fits often do not converge and some GARCH parameters sit on their bounds. The conclusion in section 9 is therefore about **this HMM as implemented**. To test a properly estimated one, raise `restarts` and `em_max_iter` and loosen `garch_mstep_bounds` in EDIT HERE, check that these warnings disappear on this pair, and run the full rerun.
""")

code(r"""
display(hw.checks(cfg, meta, EXTRAS, ST))
""")

md(r"""
## 11. Conclusion

* **What held:** on pairs chosen without look-ahead, the HMM's next day distribution is better shaped than a Gaussian single regime model's in about half of the pairs.
* **What dissolved:** a single regime model with Student t errors matches or beats it in every pair, and neither forecasts where the spread goes better than a random walk (CRPS). The regimes captured heavy tails and changing volatility, not a usable pull back to equilibrium.
* **What stays open:** a better estimated HMM (more restarts, converged EM, looser bounds) and states with Student t errors. The rest of the project makes a large change unlikely: on CRSP residual spreads the same comparison gives the same answer (section 12), and the reversion that does exist there is small and already captured by plain OU (see the [CNN and TCN notebook](../cnn_crsp/cnn_tcn_procedure.ipynb)). That is a prior, not evidence.
* **Scope:** 42 pairs within your industry datasets (tickers hand chosen in 2025), Yahoo prices, daily data, tests 2017 to 2024.
""")

md(r"""
## Save for a rerun

Give a reason for every changed setting in `REASONS`; saving refuses without them and refuses a changed decision rule. It writes `narrative/route/hmm_config_rerun4.yaml` with the changes and reasons as a header and prints the command for the full rerun, which records them in `HMM_DESIGN.md` before it starts.
""")

code(r"""
REASONS = {
    "spread_variants": "the hedge ratio is always fitted; a hedge ratio of 1 assumes the legs move one for one, which most pairs do not",
    "hedge_ratio_sign": "a negative hedge ratio means long or short both legs, which is not a pair trade (CRK/RRC passed with -0.45)",
    # "restarts": "check that the fits are stable across starting values",
}
SAVE = False         # set to True to save
if SAVE:
    path = hmm_cfg.save_rerun(cfg, meta, REASONS, ROOT / "narrative" / "route" / "hmm_config_rerun4.yaml", name="Rerun 4")
    print(f"saved {path}")
    print("full rerun:  python narrative/route/run_hmm_config.py --config narrative/route/hmm_config_rerun4.yaml --workers 3")
else:
    print("not saved (set SAVE = True); settings that would need a reason:", [k for k, _, _ in hmm_cfg.diff(cfg, REF)])
""")

md(r"""
## 12. The HMM on CRSP residual spreads

The same question on a second construction: CRSP residual spreads of single stocks instead of Yahoo pair spreads. This section only reads the stored aggregates (`results/narrative/route/hmm_crsp_*.csv`, `hmm_crsp_meta.json`); nothing is refitted here, and no stock is named. The design and the decision rule were fixed before any model was fitted (`narrative/route/HMM_DESIGN.md`, "Rerun CRSP", RC-1 to RC-8); the code is `narrative/route/hmm_crsp.py`.

**Setup.**
* **Spreads:** the CRSP residuals of the main pipeline (point in time top 25% universe, two stage rolling PCA with $k = 18$), cumulated into a spread $Y_t$; randomly drawn stocks of the CNN's test set, each with at least 756 consecutive days in the universe from 2015.
* **Walk forward:** 504 training and 63 test days per fold, test days from 2017; each fold's spread centred on its training mean.
* **Candidates per fold**, all with zero intercept (one equilibrium; the states differ only in $\phi$ and variance), Gaussian errors and GARCH(1,1) variance:
  * **A:** one regime, AR(1)+GARCH;
  * **B:** two OU states with state specific $\phi$ and one shared GARCH;
  * **C:** two OU states and a random walk state ($\phi = 1$), GARCH per state.
* **Estimation and choice:** EM with 5 restarts and at most 100 iterations; per fold the candidate with the lowest BIC, $-2\log L + k\ln n$, forecasts the test days one step ahead.
* **Decision rule:** a stock counts if the chosen model beats both the Gaussian and the Student t AR(1)+GARCH in log score (Diebold Mariano per stock, Benjamini Hochberg at 10% across stocks); the claim that regimes add predictive value survives if at least half of the stocks count.
""")

code(r"""
import json
import matplotlib.pyplot as plt
RC = ROOT / "results" / "narrative" / "route"
CMETA = json.loads((RC / "hmm_crsp_meta.json").read_text(encoding="utf-8"))
CHOICE = pd.read_csv(RC / "hmm_crsp_choice.csv").set_index("model")
QUAL = pd.read_csv(RC / "hmm_crsp_quality.csv").set_index("model")
CRULE = pd.read_csv(RC / "hmm_crsp_rule.csv").iloc[0]
CSUM = pd.read_csv(RC / "hmm_crsp_summary.csv")
display(Markdown(f"**Data:** {CMETA['stocks']} stocks, {CMETA['folds']:,} folds ({CMETA['failed_folds']} failed), "
                 f"{CMETA['test_days']:,} test days."))

NAMES = {"A": "A: one regime", "B": "B: two OU states", "C": "C: two OU + random walk"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.2))
ms = list(NAMES)
a1.barh([NAMES[m] for m in ms], [CHOICE.loc[m, "share"] for m in ms], color="#4a6fa5", height=0.5)
for i, m in enumerate(ms):
    a1.text(CHOICE.loc[m, "share"] + 0.01, i, f"{CHOICE.loc[m, 'share']:.0%}", va="center")
a1.set_xlim(0, 1); a1.invert_yaxis(); a1.set_xlabel("share of folds where BIC chose it")
a1.set_title("BIC choice", loc="left")
y = np.arange(len(ms)); h = 0.38
a2.barh(y - h / 2, [QUAL.loc[m, "not_converged_share"] for m in ms], h, color="#c8553d", label="EM not converged (best restart)")
a2.barh(y + h / 2, [QUAL.loc[m, "at_bound_share"] for m in ms], h, color="#8a8a8a", label="a parameter on its bound")
a2.set_yticks(y, [NAMES[m] for m in ms]); a2.invert_yaxis(); a2.set_xlim(0, 1)
a2.set_xlabel("share of all folds, per candidate"); a2.set_title("Fit quality", loc="left")
a2.legend(loc="upper right", frameon=False, fontsize=8)
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False); a.set_axisbelow(True)
plt.tight_layout(); plt.show()

display(QUAL[["folds", "not_converged_share", "mean_restarts_converged", "at_bound_share", "unused_state_share", "median_iterations"]]
        .rename(columns={"not_converged_share": "not converged", "mean_restarts_converged": "restarts converged (of 5)",
                         "at_bound_share": "on a bound", "unused_state_share": "unused state", "median_iterations": "median EM iterations"})
        .style.format({"not converged": "{:.0%}", "restarts converged (of 5)": "{:.1f}", "on a bound": "{:.0%}",
                       "unused state": "{:.0%}", "median EM iterations": "{:.0f}"}, na_rep="n/a"))
""")

md(r"""
**Reading the fit quality.** The most often chosen candidate is also the hardest to fit: when BIC picks the three state model, its EM often stops at the iteration limit or with a parameter on a bound. So, as on the pairs, the result is about this HMM as implemented, not about a perfectly estimated one.
""")

code(r"""
def crsp(base):
    r = CSUM[(CSUM.metric == "log_score") & (CSUM.baseline == base) & (CSUM.subset == "all folds")].iloc[0]
    return int(r.better_bh), int(r.worse_bh), int(r.stocks)
g_b, g_w, n = crsp("ar1_garch"); t_b, t_w, _ = crsp("ar1_tgarch")
display(Markdown(
    f"**Decision rule.** Against the Gaussian AR(1)+GARCH, the chosen model has a significantly better log score in "
    f"**{g_b} of {n}** stocks (worse in {g_w}). Against the Student t AR(1)+GARCH it is better in **{t_b} of {n}** "
    f"(worse in {t_w}). Stocks that count: **{int(CRULE.stocks_counting)} of {int(CRULE.stocks)}** "
    f"({CRULE.share:.0%}, 90% interval {CRULE.share_lo90:.0%} to {CRULE.share_hi90:.0%}); the claim "
    f"**{'survives' if CRULE.claim_survives else 'does not survive'}**."))
""")

md(r"""
**Heavy tails, not regimes.** As on the pairs, the regimes beat a Gaussian single regime model only because they give the predictive distribution heavier tails, and a single regime model with Student t errors does that at least as well.
""")


def main():
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} exists; it is yours to edit. Use --force to overwrite.")
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
