"""Content of the evidence notebooks E1 to E7 (Claude), in the structure of the overnight brief.

Text with result numbers is rendered through say() from narrative/evidence_numbers.py: the {name}
fields are filled from results files when the notebook runs. Plain markdown holds no result numbers,
only scope parameters and definitions. Every term is defined in "Definitions" before the method and
results use it.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAR = ROOT / "results" / "narrative"

INPUTS = {
    "E1": ["cnn_oos/metrics.csv", "cnn_oos/differences.csv", "cnn_oos/verdict.csv", "cnn_oos/trend_partial.csv", "cnn_oos/trend_deciles.csv", "poc_q5_deciles.csv", "poc_q5_summary.csv", "poc_q5_trend_test.csv", "poc_label_null.csv", "poc_label_null_hist.csv",
           "poc_label_invariance.csv", "poc_positive_control.csv", "poc_honest_label.csv", "route/poc_summary.md"],
    "E2": ["q6_null_grid.csv", "q6_autocorrelation.csv", "q7_gated.csv", "ou_by_method.csv", "power_curve.csv", "power_pca.csv",
           "crsp_residual_stats.csv"],
    "E3": ["dependence_pairs_summary.csv", "resid_r2_crsp.csv", "resid_r3_r2_synthetic.csv", "../dependence_spectrum.csv",
           "../residualization_scores.csv", "resid_r0_summary.csv"],
    "E4": ["dependence_agreement_monthly.csv", "trend_t3_crsp.csv", "poc_q5_trend_test.csv", "trend_t2_phi.csv",
           "trend_t1_drift_seeds.csv", "trend_t6d_calibration.csv", "trend_t6c_fingerprint.csv", "trend_t5_fixes.csv"],
    "E5": ["env_models_pca18_d1c_d2a.csv", "env_models_pca18_null_d1c_d2a.csv", "env_univariate_pca18_d1c_d2a.csv",
           "env_episodes_summary.csv", "env_meta_pca18_d1c_d2a.csv"],
    "E6": ["heterogeneity/crsp_primary_endpoints.csv", "heterogeneity/crsp_none_primary_endpoints.csv",
           "heterogeneity/pairs_primary_endpoints.csv", "heterogeneity/synthetic_h6_detection.csv", "heterogeneity/crsp_h1_clusters.csv"],
    "E7": ["route/coint_screen_counts.csv", "route/coint_summary.csv", "pairs_reversal_check.csv", "route/hmm_summary.csv",
           "route/hmm_step1_crps.csv", "route/poc_summary.md"],
}


def missing_inputs(nb: str) -> list:
    return [f"results/narrative/{f}".replace("narrative/../", "") for f in INPUTS[nb] if not (NAR / f).exists()]


CRSP_SCOPE = ("CRSP daily data, the point in time top 25% of US common stocks, 1999 to 2025; residuals from a two stage rolling "
              "PCA with $k = 18$ factors; windows of $W = 60$ days and a forecast horizon of $H = 5$ days unless stated.")

PRIVATE = ("Real CRSP stocks may not be shown here (licence). The same plots on real stocks are in the private notebook "
           "`notebooks/private/evidence_examples_{nb}.ipynb` (gitignored). Below, a **synthetic** residual built to match the "
           "median CRSP residual (its daily volatility, heavy tails and lag one autocorrelation, from "
           "`results/narrative/crsp_residual_stats.csv`).")

DEF_OU_WINDOW = r"""**Residual and spread.** A stock's daily return $r_t$ minus what common factors explain, $\varepsilon_t = r_t - \hat\beta^\top f_t$, is its residual. Cumulating gives the spread $Y_t = \sum_{s \le t} \varepsilon_s$.

**OU fit on a window.** On the last $W$ values of $Y$, a straight line is removed first (detrending, defined in E4), then an AR(1) is fitted to what is left: $\tilde Y_j = a + \phi\,\tilde Y_{j-1} + u_j$. The **equilibrium** is the line plus the AR(1)'s mean; the band is $\pm 1$ standard deviation of $\tilde Y$ around it. $\phi < 1$ means the spread is pulled back.

**Forecast and error.** From the window end $d$, OU forecasts the move over the next $H$ days as $(1 - \phi^H)$ times the distance to the equilibrium; the random walk forecasts no move. Each makes a squared error $e^{OU}$ and $e^{RW}$ against what happened."""

DEF_SKILL = r"""**Skill.** Over a set of forecasts, $S = 1 - \sum e^{OU} / \sum e^{RW}$. $S > 0$ means OU beat the random walk. **Pooled skill** sums over all stocks and days; **persistence** is the rank correlation between a stock's skill over 126 forecasts and over the next 126 (high if some stocks are reliably OU-like)."""

DEF_NULL = r"""**Sign flip null.** Every daily residual gets a random sign. The size of each day's move and when big moves happen stay exactly the same, but any tendency to spring back is gone. It is a fair comparison because everything that makes OU fits look good or bad by chance (volatility, outliers, the number of days) is kept; only reversion is removed. **Block sign flip:** one sign per block of 5 or 21 days, which also keeps any dependence inside a block."""

NOTEBOOKS = {}

# ── E1 ────────────────────────────────────────────────────────────────────────
NOTEBOOKS["E1"] = {
    "file": "E1_cnn_filter.ipynb",
    "title": "E1. Your CNN filter: does a good in-window OU fit carry over to the next days? (point 4)",
    "question": "Your proof of concept trained a CNN to recognise windows where a mean reversion (OU) model fits well. The filter "
                "was meant to select spreads to trade. Did a window that looked OU-like inside keep behaving OU-like in the days after it?",
    "scope": "Your PoC: the 381 Fama-French portfolios (public data) as log indices of excess returns, 1990 to 2026, and your FF5 "
             "residual stock windows; 126 day windows every 5 days; your CNN weights; 21 days after each window.",
    "tested_intro": "Three real windows of one portfolio, chosen by their **in-window label** (in short: how much better a one step "
                    "AR(1) forecast did than the random walk inside the window; exact formula below): the best, a middle and the "
                    "worst. The **CNN score** is the network's estimate of that label; the **gain after the window** is the same "
                    "measure on the 21 days after it. Left: the whole window with the fitted equilibrium and its $\\pm 1$ sd band. Right: the last days of the "
                    "window and the 21 days after, with the one step forecasts of OU (green) and of the random walk (orange) and "
                    "their errors as vertical segments.",
    "tested": [("ex.e1_examples", "Look at the right panels: do the green errors stay shorter than the orange ones after the window?")],
    "definitions": r"""**The PoC fit.** A window of $n = 126$ log index values is detrended with a least squares line and demeaned, giving $Z_k$; then $\phi = \sum Z_{k-1} Z_k / \sum Z_{k-1}^2$ (clipped to $[0.01, 0.999]$).

**The label** (what the CNN was trained to predict): the relative gain in mean absolute error of the one step OU forecast over the random walk inside the window,
$$\text{label} = \frac{\text{MAE}_{RW} - \text{MAE}_{OU}}{\text{MAE}_{RW}}, \qquad e^{OU}_k = Z_k - \phi Z_{k-1}, \quad e^{RW}_k = Z_k - Z_{k-1}.$$
A window is "admissible" if the label exceeds 0.03.

**The CNN score:** the network's prediction of the label, from the z-scored window.

**Gain after the window:** the same label formula on the 21 days after the window, with the window's line extended and its $\phi$ frozen. Positive means OU kept beating the random walk.

**Deciles:** all windows sorted by their in-window score into ten equal groups; for each group the mean gain after the window.

**Nulls.** *Sign flip:* every daily move of the log index gets a random sign. *Drift preserving:* the local drift (a 252 day centred mean of the daily moves, here the equity premium) is kept and only the deviations from it get a random sign. Both keep the sizes and timing of moves, so they are a fair "no reversion" comparison; the second also keeps the drift, which the PoC's detrending had to remove.

**Positive control:** simulated AR(1) windows with a known $\phi$ (0.8 to 1.0), same length and noise as your windows, measured the same way.""",
    "definition_figs": [("ex.e1_nulls", "The real portfolio (blue) wanders like its null versions (orange): only the sign pattern differs.")],
    "method": ["Rebuild every portfolio window with your own functions (they reproduce your stored windows exactly).",
               "Per window: the label, the CNN score, and the gain after the window over the next 21 days.",
               "Repeat on the sign flip and drift preserving versions of every portfolio.",
               "Sort windows into deciles by CNN score (and, separately, by label); per decile the mean gain after the window, with a 90% interval from a bootstrap over months.",
               "Draw real and both nulls in one plot, with the simulated OU windows as reference lines."],
    "hero": "ef.e1_hero",
    "hero_read": "Each line is the mean gain after the window per decile of the in-window score. If higher deciles (right) sat higher, a good in-window fit would carry over.",
    "if_ou_worked": "The real line would rise to the right and approach the green lines (simulated OU windows with $\\phi$ = 0.8 and 0.9), well above the orange null lines.",
    "hero_caption": "Look at the slope: all lines fall to the right, and the real line stays far below the green 'OU worked' lines.",
    "hero_say": "Real portfolios: from {dec1_real} (lowest CNN decile) to {dec10_real} (highest); the nulls reach {dec10_flip} (sign flip) "
                "and {dec10_drift} (drift preserving). OU beats the random walk after the window in {real_share_better} of real windows.",
    "alternatives": [
        {"name": "The CNN only recomputes the label",
         "why": "the label is computed on the detrended window while the CNN sees the raw window; if detrending were not a function of the raw window, the CNN would have to learn something else.",
         "table": "display(pd.read_csv(ef.NAR / 'poc_label_invariance.csv'))",
         "say": "*Evidence:* the label does not change under a shift, a positive rescaling, an added line or z-scoring (largest "
                "difference {inv_max} over {inv_windows} windows). *Verdict: confirmed.* The label is an exact function of the CNN's "
                "input; its AUC of {cnn_auc} (the chance that a random admissible window gets a higher score than a random other one; the logistic baseline reaches {lr_auc}) measures how well it recomputes the fit."},
        {"name": "Your real windows are mostly noise to the label",
         "why": "a 126 day window of a random walk also has a fitted $\\phi < 1$ and a positive in-sample gain by chance.",
         "fig": "ef.e1_label_null", "caption": "Compare the blue and orange curves and bars: real windows pass about as often as random walks.",
         "say": "*Evidence:* pure random walks pass 0.03 in {rw126_pass} of 126 day windows; your windows in {ff_pass} (portfolios) "
                "and {stock_pass} (stocks). *Verdict: confirmed.*"},
        {"name": "The measurement after the window is blind",
         "why": "21 one step forecasts are few; maybe no reversion could be seen this way.",
         "fig": "ef.e1_positive_control", "caption": "The orange line falls with phi; the blue line (your windows) sits below even phi = 1.",
         "say": "*Evidence:* on simulated windows OU beats the random walk after the window in {pc08_share} of windows at $\\phi = 0.8$ "
                "against {pc10_share} at $\\phi = 1$. *Verdict: ruled out.*"},
        {"name": "A better label would work",
         "why": "the label is in-sample; a label scored out of sample inside the window could be more honest.",
         "fig": "ef.e1_honest_label", "caption": "Blue (real) should sit above orange (null) if the honest label carried real information.",
         "say": "*Evidence:* the honest label (fit on 100 days, score the last 26) ranks the future at {honest_real} on real data and "
                "{honest_null} on the null. *Verdict: not on this evidence.*"},
        {"name": "It is the drift, not reversion",
         "why": "the portfolios carry the equity premium; the detrending had to remove it.",
         "say": "*Evidence:* in the main plot the drift preserving null (dashed orange) falls just like the sign flip null; rank "
                "correlation of the CNN score with the future: real {sp_ff_real}, sign flip {sp_ff_flip}, drift preserving {sp_ff_drift}. "
                "*Verdict: ruled out.* Real portfolios are slightly less negative than both nulls, a small difference left unexplained."},
        {"name": "It is specific to portfolios",
         "why": "portfolios average many stocks; single stock residuals could behave differently.",
         "fig": "ef.e1_stocks", "caption": "The same falling shape on your stock windows, real on top of the nulls.",
         "say": "*Evidence:* real {sp_st_real}, sign flip {sp_st_flip}. *Verdict: ruled out.*"},
        {"name": "Trained on the right target", "why": "everything above judges a CNN trained on the in-window label; a CNN trained on "
                 "the gain after the window itself might find what the in-window score cannot.",
         "run": "**What was run** (`narrative/cnn_oos/`, design written before the run). Each of the 772,085 windows (your "
                "portfolios and stocks; {oos_test} of them in the V1 test set) is split: the CNN sees days 1 to 106 only (z-scored on those days); the target is "
                "the relative MAE gain of 20 one step OU forecasts over days 107 to 126, with the line, $\\phi$ and $\\sigma$ fitted on "
                "days 1 to 106 and frozen. Your `Phase3CNN` and training settings, retrained on this target (the one adaptation: "
                "the target clipped to its training 1st and 99th percentiles), early stopping on your validation tickers. Your "
                "ticker split; test windows have their target days in 2020 or later. Baseline 1: the in-window gain of the same fit "
                "as the prediction. Baseline 2: your four features. Everything repeated on the sign flip null with its own CNN. Three "
                "trend variants: V1 your in-window line (main), V2 a trend filter, V3 a drift from the three years before the window. "
                "The rule: the CNN counts if its rank correlation with the target beats both baselines and beats the null "
                "pipeline's (90% intervals of the differences above 0, bootstrap over {oos_months} test months).",
         "fig": "ef.e1_oos", "caption": "Blue: real windows; orange: the same pipeline on the sign flip null. Points above zero: the model ranks the future gain.",
         "say": "*Result (V1):* the CNN reaches a rank correlation of {oos_v1_r_cnn} with the gain after the window on real data "
                "(AUC {oos_v1_r_cnn_auc}), above Baseline 1 ({oos_v1_r_b1}; difference {oos_v1_d1}, {oos_v1_d1_lo} to "
                "{oos_v1_d1_hi}) and Baseline 2 ({oos_v1_r_b2}; difference {oos_v1_d2}, {oos_v1_d2_lo} to {oos_v1_d2_hi}). But on the "
                "sign flip null the same pipeline reaches {oos_v1_n_cnn}: real minus null is {oos_v1_dn} ({oos_v1_dn_lo} to "
                "{oos_v1_dn_hi}). V3 gives the same picture ({oos_v3_r_cnn} real, {oos_v3_n_cnn} null); V2 is thin, and its filter "
                "passes {oos_f_real_ff} of real portfolio windows against {oos_f_rw_ff} of matched random walks. The CNN counts in "
                "{oos_counts}. *For the narrative:* the predictable part of the target is there without any reversion, so it is a "
                "property of how the target is built, not of OU behaviour. *Verdict: trained on the right target too, it found "
                "nothing beyond the null,* within this setup."},
        {"name": "It is only trend strength", "why": "with the line extended over the target days, a strongly trending window makes "
                 "the OU forecast lean on an extrapolated line, so its gain after the window could depend mostly on how strong the "
                 "in-window trend was, and the CNN could be reading just that.",
         "run": "**What was run** (`narrative/cnn_oos/analysis.py`, on the stored predictions and windows only). Per test window, "
                "trend strength on days 1 to 106: the absolute t-statistic of the slope, $|t|$, and the drift in daily sd units, "
                "$|b| \\cdot 106 / \\sigma$. Per decile of $|t|$, real and null: the mean target and the CNN's mean prediction. "
                "Then the CNN's rank correlation with the target after removing both trend measures (a partial rank correlation), "
                "and the same for Baseline 2 refitted without its trend feature; intervals from the month bootstrap.",
         "fig": "ef.e1_oos_trend", "caption": "Circles: the actual target; squares: the CNN's prediction; blue real, orange null.",
         "say": "*Result:* in V1 the gain after the window falls from {oos_v1_dec1_r} in the weakest trend decile to "
                "{oos_v1_dec10_r} in the strongest ({oos_v1_dec1_n} to {oos_v1_dec10_n} on the null), and trend strength alone "
                "ranks the target about equally on real data and the null ({oos_v1_tr_r} and {oos_v1_tr_n}). After removing trend "
                "strength, the CNN keeps a rank correlation of {oos_v1_cp_r} ({oos_v1_cp_r_lo} to {oos_v1_cp_r_hi}) on real data "
                "and {oos_v1_cp_n} on the null: real minus null {oos_v1_cp_d} ({oos_v1_cp_d_lo} to {oos_v1_cp_d_hi}). Baseline 2 "
                "without its trend feature keeps {oos_v1_b2p_r} on real data. In V3 (no in-window line) the CNN keeps "
                "{oos_v3_cp_r} ({oos_v3_cp_r_lo} to {oos_v3_cp_r_hi}) on real data against {oos_v3_cp_n} on the null. *For the "
                "narrative:* trend strength explains about a third of the CNN's real result in V1 and nearly all of it in V3; it does "
                "not explain why the null is more predictable (most probable explanation, a hypothesis not tested: the sign flip keeps "
                "volatility clustering but removes drift and short-lag autocorrelation, so the days after a null window are cleaner "
                "noise and the target depends more on the window's shape). *Verdict: partly:* much of what the CNN finds is trend strength, and "
                "what is left is still below the null."},
    ],
    "verdict": "**Verdict.** Within this scope, a better in-window score (CNN or label) goes with a *worse* OU after the window, as it "
               "does on spreads without reversion; your windows look like random walks to the label ({ff_pass} pass against {rw126_pass} "
               "for random walks); the measurement would have seen reversion of $\\phi \\le 0.9$; and trained on the out-of-sample "
               "target itself, the CNN does no better on real windows than on the null ({oos_v1_r_cnn} against {oos_v1_n_cnn}).",
    "limitations": "Daily data, 126 day windows, 21 days after (20 in the out-of-sample experiment); one label definition (a "
                   "likelihood or a score function were not tested); a small unexplained difference between real portfolios and the "
                   "nulls at high scores; why real windows are less predictable than null windows was not examined (hypothesis: the sign flip removes drift and "
                   "short-lag autocorrelation; testable with the drift preserving null and a block sign flip); the CNN was not "
                   "applied to CRSP residuals.",
    "who": "The PoC (windows, label, CNN, training) is yours, built with an AI assistant (counts as yours). The checks "
           "(`narrative/poc_*.py`) are Claude's, on your PoC; they call your functions unchanged.",
    "status": "**Changes.** §5 and §10 row D hold, sharper. §6: \"label on the detrended window, network on the raw window\" moves "
              "from safeguard to limitation (not a separation).",
    "appendix": "display(pd.read_csv(ef.NAR / 'poc_q5_summary.csv').round(4))",
}

# ── E2 ────────────────────────────────────────────────────────────────────────
NOTEBOOKS["E2"] = {
    "file": "E2_ou_against_null.ipynb",
    "title": "E2. Per stock OU forecasts against spreads without reversion (obstacle 2)",
    "question": "On real stock residuals, does an OU fit on a recent window forecast the next days better than it does on the same "
                "residuals with all reversion removed? If per stock reversion were usable, it should.",
    "scope": CRSP_SCOPE,
    "tested_intro": PRIVATE.format(nb="E2"),
    "tested": [("ex.e2_examples", "Look at the end of each window: the green arrow is OU's forecast of the next 5 days, orange the random walk's, dashed what happened.")],
    "definitions": DEF_OU_WINDOW + "\n\n" + DEF_SKILL + "\n\n" + DEF_NULL + r"""

**Detrending options** (details in E4): *D1 (c)*, a least squares line removed before the AR(1), is the main fit; *D2 (a)*: the forecast reverts to the line's level at the window end without extending it.

**Size bound:** in synthetic markets, OU of known strength is planted in 20% of stocks (an **OU share** $\pi$: the fraction of a stock's residual variance that comes from an AR(1) level with $\phi = 0.9$), and the same test is run; the detection rate at each $\pi$ tells how large an effect the test would have seen.""",
    "definition_figs": [("ex.e2_nulls", "The nulls wander like the real residual; they differ only in the signs of the daily moves.")],
    "method": ["Per stock and day: fit OU on the last $W$ days and forecast the next $H$ days; record $e^{OU}$ and $e^{RW}$.",
               "Pool the errors over all eligible stocks and days (eligible: in the top 25% universe that day, with a complete window and the 5 days after): the pooled skill. Same for the sign flip and block sign flip residuals.",
               "Repeat on a grid of $W$ (30, 60, 126, 252) and $H$ (1, 5, 21), with and without detrending.",
               "Plot real minus null per grid point (hero); draw where planted OU would sit."],
    "hero": "ef.e2_hero",
    "hero_read": "Each blue point is real minus sign flip null in pooled skill for one window and horizon. Above zero: real beats the null.",
    "if_ou_worked": "The blue points would sit above zero, near the green triangles (planted OU at CRSP size, share 0.2 and 0.4 in a fifth of stocks).",
    "hero_caption": "Look for blue points above zero: none are; at long windows (right) they fall below.",
    "hero_say": "At $W = 60$, $H = 5$ (detrended): real minus null {gap_flip}. At $W = 252$, $H = 21$: {gap252_det} detrended, "
                "{gap252_none} without; nulls that keep 5 or 21 day dependence narrow it to {gap252_det_b5} and {gap252_det_b21}.",
    "alternatives": [
        {"name": "Short term continuation", "why": "if residuals tend to continue for a day or two, OU (which pulls back) would lose to the null.",
         "fig": "ef.e2_autocorr", "caption": "Autocorrelations below zero mean reversal, not continuation.",
         "say": "*Evidence:* lag one autocorrelation {ac1} ({ac1_lo} to {ac1_hi}). *Verdict: ruled out.*"},
        {"name": "OU was fitted on windows that were never mean reverting",
         "why": "most windows may not be OU-like at all; skill could exist on those that are.",
         "fig": "ef.e2_gated", "caption": "Compare blue and orange on the right panel: gating does not lift real above null.",
         "say": "*Evidence:* windows passing a Dickey Fuller test (a standard test of whether the window's level is stationary, at 5%): {adf_pass_real} real, {adf_pass_null} null; skill on them {adf_skill_real} "
                "against {adf_skill_null}. *Verdict: ruled out.* (Q7 as Claude read it; that message did not arrive.)"},
        {"name": "The residualization was bad", "why": "with too few or too many factors, the residual may not be the stock's own move.",
         "fig": "ef.e2_methods", "caption": "Blue (real) never sits clearly above orange (null) for any residualization.",
         "say": "*Evidence:* real minus null from {method_gap_min} to {method_gap_max} over PCA $k$ = 6, 18, 50 and a market beta residual. "
                "*Verdict: ruled out for these.*"},
        {"name": "The detrended fit itself", "why": "removing a line costs information and biases $\\phi$ (E4).",
         "say": "*Evidence:* at long windows the gap is {gap252_det} with detrending and {gap252_none} without. *Verdict: partly:* "
                "detrending deepens the long window gap but does not create the short window result."},
        {"name": "The test cannot see anything", "why": "noise in daily residuals is large; maybe no effect could be detected.",
         "fig": "ef.e2_power", "caption": "Detection rises with the planted OU share; through the PCA pipeline and in episodes it stays low.",
         "say": "*Evidence:* at CRSP size {pw_crsp_02} detection at share 0.2, {pw_crsp_04} at 0.4; through PCA {pw_pca_04} at 0.4 and "
                "{pw_pca_06} at 0.6; OU in episodes (switched on and off over time, about half a year each) through PCA {pw_ep_pca_06}. *Verdict: partly:* large constant effects would be seen, "
                "small or episodic ones not."},
    ],
    "verdict": "**Verdict.** Within this scope, per stock OU forecasts never beat spreads without reversion, and fall behind them at "
               "long windows and horizons; a constant OU share of about 0.4 in a fifth of stocks would have been seen (CRSP pooled skill sits {crsp_z} null standard deviations from the null).",
    "limitations": "Daily large caps; linear OU; the persistence statistic has no power; episodic skill is nearly undetectable "
                   "through the pipeline; the slow component behind the long window gap is not identified; sector residualizations "
                   "were not covered.",
    "who": "The CRSP pipeline, the residualizations and the skill diagnostics are Claude's (several on your idea); the checks in "
           "`narrative/` are Claude's.",
    "status": "**Changes.** §1 obstacle 2: \"the same as the null\" becomes \"not better anywhere, worse at long windows\"; \"no per "
              "stock state\" becomes a limitation (no power for persistence or episodes).",
    "appendix": "display(pd.read_csv(ef.NAR / 'q6_null_grid.csv').round(4))",
}

# ── E3 ────────────────────────────────────────────────────────────────────────
NOTEBOOKS["E3"] = {
    "file": "E3_residualization.ipynb",
    "title": "E3. The residualization has no right answer (point 6, layer 1)",
    "question": "Before any OU fit, a stock's own move has to be separated from what the market and other common factors explain. "
                "Is there one right way to do that, and do reasonable ways agree on which stocks look mean reverting?",
    "scope": CRSP_SCOPE + " Sixteen residualizations.",
    "tested_intro": "A synthetic market where the true residual is known: one stock's spread under three estimated residualizations "
                    "next to the truth. " + PRIVATE.format(nb="E3").split(". Below")[0] + ".",
    "tested": [("ex.e3_examples", "The three coloured spreads should follow the grey truth; they drift apart from it and from each other.")],
    "definitions": r"""**Residualization.** Regress each return on common factor returns, $r_t = \beta^\top f_t + \varepsilon_t$, using past data only; $\varepsilon$ is the residual. **PCA with $k$ factors** takes the factors as the first $k$ principal components of the past 252 days' returns; $k$ is a choice.

**Counting rules for $k$:** Marchenko Pastur (eigenvalues above the noise edge), the largest eigengap, Ahn Horenstein, Bai Ng, Onatski: each proposes a $k$.

**Decorrelation score:** the average squared correlation left between residuals of different stocks (lower is better); a "turning point" in $k$ would pick $k$.

**Agreement between two methods:** per window, the rank correlation of $\phi$ across stocks, and the share of trading signals (the s-score beyond $\pm 1.25$) that agree.

**Stress:** a burst of market volatility one to three months before the window end (21 day market volatility above its 504 day 80th percentile and 1.5 times its median); **calm:** none in the last three months.""" + "\n\n" + DEF_NULL,
    "definition_figs": [],
    "method": ["Compute residuals under each of the 16 methods for the same stocks and days.",
               "Per month end and method pair: the agreement on $\\phi$ and on signals.",
               "Summarise the agreement over months (hero), next to the sign flip null for the pairs that have one.",
               "Separately: agreement after stress against after calm, real against null."],
    "hero": "ef.e3_hero",
    "hero_read": "Left: each dot is one pair of methods; 1 means they rank stocks by $\\phi$ identically. Right: real (blue) against null (orange) for the same pairs.",
    "if_ou_worked": "If there were one right residualization, the dots would cluster near 1; if disagreement were about reversion, real would differ from the null.",
    "hero_caption": "Look at the spread of the dots (far from 1) and at the right panel (blue on top of orange).",
    "hero_say": "Median rank correlation of $\\phi$ between methods {rank_median} (range {rank_min} to {rank_max}); signals agree in a median share of {same_signal}.",
    "alternatives": [
        {"name": "A rule picks k", "why": "random matrix theory gives a principled noise edge.",
         "fig": "ef.e3_k_rules", "caption": "The rules give very different k, and stay apart over 25 years.",
         "say": "*Evidence:* median $k$: Marchenko Pastur {k_mp_med}, eigengap {k_gap_med}, Ahn Horenstein {k_ah_med}. *Verdict: ruled out.*"},
        {"name": "Decorrelation picks k", "why": "the right $k$ should leave residuals uncorrelated.",
         "fig": "ef.e3_decorrelation", "caption": "The curve keeps falling; there is no elbow.",
         "say": "*Verdict: ruled out:* decorrelation improves up to $k = 200$ without a turning point."},
        {"name": "Methods disagree only during stress", "why": "factor structure changes in crises; outside them methods may agree.",
         "fig": "ef.e3_stress", "caption": "Blue and orange intervals overlap: no extra disagreement after stress.",
         "say": "*Evidence:* PCA 18 against market beta changes by {r2_real_diff} after a burst, the null by {r2_null_diff}. *Verdict: ruled out.*"},
    ],
    "verdict": "**Verdict.** Within this scope, no rule picks $k$, defensible methods disagree per stock (median rank correlation of "
               "$\\phi$ {rank_median}), and the disagreement is as large on the null and does not grow after stress.",
    "limitations": "Sixteen residualizations from one family of ideas; no ground truth on real data; $k$ per period not tried.",
    "who": "The residualizations, counting rules and agreement measures are Claude's, on your idea.",
    "status": "**Holds, narrowed.** §1 layer 1, §2 item 2, §10 \"Now\"; \"even one method shifts over time\" is not shown to depend on stress.",
    "appendix": "display(pd.read_csv(ef.NAR / 'resid_r0_summary.csv'))",
}

# ── E4 ────────────────────────────────────────────────────────────────────────
NOTEBOOKS["E4"] = {
    "file": "E4_detrending.ipynb",
    "title": "E4. Detrending: needed for your PoC data, not for the CRSP residuals (point 5, layer 2)",
    "question": "A spread's window often drifts. Removing a line before fitting OU is a second choice on top of the residualization. "
                "Was it needed, and how much does it change the results?",
    "scope": CRSP_SCOPE + " Your PoC portfolios and FF5 stock residuals; synthetic markets for the mechanisms.",
    "tested_intro": PRIVATE.format(nb="E4"),
    "tested": [("ex.e4_examples", "Left: three different lines for the same window. Right: two forecasts that differ only in what happens to the line.")],
    "definitions": r"""**Detrending options.** *No trend:* fit $Y_j = a + \phi Y_{j-1}$. *D1 (c):* remove the least squares line $\alpha + \gamma t$, then fit the AR(1) (your PoC's choice, the main fit). *D1 (a):* one regression $Y_j = a + c\,j + \phi Y_{j-1}$. *Demeaned returns:* subtract the window's mean daily residual, which removes the line through the window's two endpoints (Avellaneda and Lee's intercept does the same).

**D2, the forecast:** *(a)* revert to the line's level at the window end; *(b)* also extend the line.

**Trend slope:** $\gamma$ divided by the window's daily residual sd, $z_\gamma$. **Trend beyond noise:** a window whose $|z_\gamma|$ exceeds the 95th percentile of the same statistic under the sign flip null (5% of null windows do by construction).

**Leakage:** drift in a residual caused by misestimated loadings, $(\beta - \hat\beta)^\top f$. Its **fingerprint**: residual drift that moves with the cumulative market return, more for stocks with a high prior beta.""" + "\n\n" + DEF_NULL,
    "definition_figs": [],
    "method": ["Per stock window: fit with and without detrending, for all 16 residualizations.",
               "Compare: how much $\\phi$ changes between methods (detrended) against between with and without detrending (hero).",
               "Per window: $z_\\gamma$, real against the null; on CRSP and on your PoC data.",
               "On synthetic data: what a trend does to $\\phi$, and where drift comes from."],
    "hero": "ef.e4_hero",
    "hero_read": "Blue: agreement between residualizations; purple: agreement of one residualization with and without detrending. Lower means a bigger change.",
    "if_ou_worked": "Not a test of OU itself: if detrending were a harmless detail, the purple bars would sit near 1.",
    "hero_caption": "The purple bars are lower: detrending changes phi and the signals more than switching residualization.",
    "hero_say": "Rank correlation of $\\phi$ at $W = 60$: between methods {between}, same method with and without detrending {same}.",
    "alternatives": [
        {"name": "CRSP windows trend more than noise", "why": "residualization errors accumulate in a cumulative sum.",
         "fig": "ef.e4_trends", "caption": "Only your portfolios sit right of 5%, and a null that keeps their drift moves them left.",
         "say": "*Evidence:* CRSP {t3_60} of windows beyond the null ($W$ 60), {t3_126} at 126. *Verdict: ruled out on CRSP; holds on your portfolios, explained by their drift.*"},
        {"name": "A trend is harmless", "why": "removing a line should only clean the fit.",
         "fig": "ef.e4_t2", "caption": "Bias of phi is larger with a trend, and almost every random walk passes.",
         "say": "*Evidence:* bias of $\\phi$ {bias_none} without, {bias_trend} with a trend; random walks pass {rw_none} without and {rw_trend} with. *Verdict: ruled out.*"},
        {"name": "Estimation creates drift", "why": "estimated loadings are never exact.",
         "fig": "ef.e4_t1", "caption": "Bars above zero: spurious trend variance from estimation alone; more when loadings drift.",
         "say": "*Verdict: confirmed in synthetic data.*"},
        {"name": "Leakage drives CRSP trends", "why": "a high beta stock misestimated by the residualization drifts with the market.",
         "fig": "ef.e4_t6c", "caption": "The real fingerprint (blue) is clear, but its share of the drift is tiny.",
         "say": "*Evidence:* fingerprint {fp_coef}, explaining {fp_share} of drift variance. *Verdict: present, too small to matter.*"},
    ],
    "verdict": "**Verdict.** Within this scope, detrending changes $\\phi$ more than switching residualization; it was needed on your "
               "portfolio data (drift) and is not needed on the CRSP PCA residuals, where windows trend less than noise ({t3_60}).",
    "limitations": "\"No drift\" cannot be told from \"drift masked by reversion\"; the right detrending is not identified; slowly changing drift is untested.",
    "who": "The detrended fit and the trend tests are Claude's, on your idea; the PoC data and its detrending are yours.",
    "status": "**Changes.** §1 layer 2, §6 first bullet, §8: \"almost always needed\" holds for your PoC portfolios, not the CRSP residuals.",
    "appendix": "display(pd.read_csv(ef.NAR / 'trend_t3_crsp.csv').round(4))",
}

# ── E5 ────────────────────────────────────────────────────────────────────────
NOTEBOOKS["E5"] = {
    "file": "E5_operating_conditions.ipynb",
    "title": "E5. Operating conditions as a warning of OU failure (§1)",
    "question": "When OU has been working on a spread, does a shift in the spread's conditions (volume, volatility, liquidity, market "
                "stress) away from where they were warn that it is about to stop working?",
    "scope": CRSP_SCOPE + " Train to 2014, validation 2015 to 2018, the test period closed.",
    "tested_intro": PRIVATE.format(nb="E5"),
    "tested": [("ex.e5_examples", "Shaded: episodes where OU was working (start above the dashed line), each ending at a failure or at the cap.")],
    "definitions": DEF_SKILL + r"""

**Episode:** starts when the skill over the last 126 forecasts rises above $\theta$, its 90th percentile on the training period; it **fails** when the skill over the last 21 forecasts drops below $-0.25$.

**Operating conditions:** per stock, 21 and 5 day volatility, range, dollar volume, turnover, bid ask spread, Amihud illiquidity, overnight share, jumps, correlation with the market; market volatility, VIX, dispersion, the first eigenvalue's share. Each is turned into a **z score against the episode's own start**: its value now against its mean and sd over the 126 days before the episode began.

**Models:** (b) a logistic model of "fails within 10 days" on the episode's own skill; (c) the same plus the conditions. **Gain:** how much (c) lowers the log loss on validation, in percent.""" + "\n\n" + DEF_NULL,
    "definition_figs": [],
    "method": ["Per stock: daily skill, episodes and failures.",
               "Every 5 days inside an episode: the conditions' z scores and whether the episode fails in the next 10 days.",
               "Fit (b) and (c) on training data, score on validation; the gain of (c) over (b) with a bootstrap over months.",
               "The same on the sign flip null."],
    "hero": "ef.e5_hero",
    "hero_read": "Each pair: the gain of adding the conditions, real (blue) and null (orange), for three fits and two model types.",
    "if_ou_worked": "Blue would sit clearly above orange: conditions would warn on real data and not on spreads without reversion.",
    "hero_caption": "Blue and orange intervals overlap everywhere.",
    "hero_say": "Logistic, detrended: real {gain_real}% ({gain_real_lo} to {gain_real_hi}), null {gain_null}% ({gain_null_lo} to {gain_null_hi}).",
    "alternatives": [
        {"name": "One condition carries the signal", "why": "a single feature could matter while the model dilutes it.",
         "fig": "ef.e5_univariate", "caption": "All AUCs sit near 0.5, real and null alike.",
         "say": "*Evidence:* each condition's AUC for failing episodes (0.5 is chance, 1 is perfect) stays near 0.5. *Verdict: ruled out.*"},
        {"name": "Episodes mean OU is working", "why": "the design assumes an episode is a period where OU beats the random walk.",
         "say": "*Evidence:* the threshold $\\theta$ is {theta_none} without detrending and {theta_d1c} with it. *Verdict: not after detrending:* an episode then means \"OU less bad than usual\"."},
    ],
    "verdict": "**Verdict.** Within this scope, the operating conditions add as much on the null as on real data: no warning signal "
               "specific to real reversion ({gain_real}% against {gain_null}%).",
    "limitations": "One formulation of the idea; no positive control for this design; after detrending episodes are relative.",
    "who": "The idea is yours; the implementation in `environment/` is Claude's, on your idea.",
    "status": "**Holds**, with a new limitation (episodes are relative after detrending).",
    "appendix": "display(pd.read_csv(ef.NAR / 'env_episodes_summary.csv'))",
}

# ── E6 ────────────────────────────────────────────────────────────────────────
NOTEBOOKS["E6"] = {
    "file": "E6_heterogeneity.ipynb",
    "title": "E6. Heterogeneity, or no signal at all? (point 3, pre-registered)",
    "question": "Maybe conditions do predict OU skill, but differently for different stocks, sectors or periods, so that pooled tests "
                "see nothing. Do tests built to find such group effects find more than the null?",
    "scope": CRSP_SCOPE + " Train to 2014, validation 2015 to 2018, test closed. Secondary: your pair spreads with your GMM features.",
    "tested_intro": "What a group effect would look like (an illustration, not data). " + PRIVATE.format(nb="E6").split(". Below")[0] + ".",
    "tested": [("ex.e6_examples", "Two groups with opposite slopes: pooled, the dashed line is flat.")],
    "definitions": r"""**Outcome $y$:** the OU skill over the 21 forecasts after a window (as in E2). **Features:** the operating conditions (E5) and six window shape features ($\phi$, half life, trend slope, residual volatility, ADF and KPSS p-values). **Groups:** stock, sector, calendar year, and clusters from your Bayesian GMM.

**Endpoints** (fixed before the run): P1 cluster stability (adjusted Rand index between fits on two periods); P2 cluster usefulness (out of sample $R^2$ of cluster means beyond random groups); P3 number of significant per group slopes (Benjamini Hochberg); P4 and P5 spread of slopes across stocks and across years ($I^2$ of a random effects model); P6 nearest neighbours against a global ridge model; P7 the global model's $R^2$; P8 and P9 transfer to similar sectors and clusters.

**Holm correction:** the endpoints' p-values are adjusted for testing nine at once. **Positive control (H6):** synthetic markets with a planted effect of opposite sign in half the industries.""" + "\n\n" + DEF_NULL,
    "definition_figs": [],
    "method": ["Per stock and month end: features and $y$, real and 19 sign flip draws.",
               "Compute P1 to P9 on each; compare real with the 19 draws ($z$, $p$), then Holm.",
               "Run the same on synthetic markets with planted group effects of increasing strength."],
    "hero": "ef.e6_endpoints",
    "hero_read": "Each point is one endpoint in null standard deviations; the shaded band holds 90% of the null. Filled: positive after Holm. *Hero chosen after the results.*",
    "if_ou_worked": "Points would sit right of the band, near the green diamonds (the planted group effect of H6).",
    "hero_caption": "On CRSP every blue point stays in the band; the green diamond on P6 shows where a group effect would land.",
    "hero_say": "CRSP: {n_positive} of {n_endpoints} endpoints positive after Holm (detrended), {n_positive_none} without. Pairs: ridge "
                "$R^2$ {pairs_p7_real} against {pairs_p7_null}.",
    "alternatives": [
        {"name": "Stable, useful clusters", "why": "your earlier GMM aimed at reliability regimes.",
         "table": "display(pd.read_csv(ef.NAR / 'heterogeneity' / 'crsp_h1_clusters.csv').round(3))",
         "say": "*Evidence:* the adjusted Rand index (ARI: 1 means two clusterings agree exactly, 0 means chance) between fits on the two halves of the training period is {p1_real} (null {p1_null}), between bootstrap fits {gmm_boot_ari}; HDBSCAN (a density based clustering method) labels {hd_noise} of windows as noise, i.e. it finds no clusters. *Verdict: no.*"},
        {"name": "Effects vary across stocks or years", "why": "a slope could differ in sign between groups.",
         "say": "*Evidence:* across stocks $p$ {p4_p} (Holm {p4_holm}); across years without detrending $p$ {p5_none_p} (Holm {p5_none_holm}). *Verdict: not beyond the null; a hint over time.*"},
        {"name": "The tests could not see it", "why": "group effects may be small.",
         "fig": "ef.e6_control", "caption": "P6 rises to 0.8 and above; the pooled model stays at zero.",
         "say": "*Evidence:* P6 detects a planted per group $R^2$ of {h6_r2_d1} in {h6_p6_d1} of simulations, {h6_r2_d025} in {h6_p6_d025}. *Verdict: partly:* effects of about {h6_r2_d1} would be seen, smaller ones not."},
    ],
    "verdict": "**Verdict: no signal in any group on CRSP**, within the size bound (a per group $R^2$ of about {h6_r2_d1}). On your "
               "pairs, a weak global relation ($R^2$ {pairs_p7_real}), not heterogeneity.",
    "limitations": "The control ran on a smaller market; smaller group effects are not excluded; on the pairs the null keeps the features fixed.",
    "who": "Design and tests are Claude's on your idea, approved before the run; your GMM is used unchanged.",
    "status": "**Holds, narrowed.** §1 \"My path\", §2, §10 \"Now\".",
    "appendix": "display(pd.read_csv(ef.NAR / 'heterogeneity' / 'crsp_primary_endpoints.csv').round(4))",
}

# ── E7: three parts ───────────────────────────────────────────────────────────
INPUTS["E7"] = INPUTS["E7"] + ["route/pairs_data_quality.csv", "route/pairs_composition.csv", "route/hmm3_summary.csv",
                               "route/hmm3_rule.csv", "route/clean_screen.csv"]

E7_DATA_SOURCE = r"""**Source.** Your Yahoo Finance DuckDB, `Cointegration-Algorithm/duckdb_database/market_data.ddb`, one table per pair, `pp_cointegrated_<A>_<B>_<years>`, with columns `Date`, `Close_<A>`, `Close_<B>` (and open, high, low, volume). The closes are **log prices**: `data/preprocessing.py` takes the log of every price column. They were downloaded with `yf.download` without an `auto_adjust` argument; recent versions of the yfinance package then return split and dividend adjusted closes, and the stored levels fit that (EQR's first close is $\exp(2.80) \approx 16.4$ dollars in January 2006, lower than a quote of that day would be once later dividends are taken out). The database does not record it, so "adjusted" is likely, not certain."""

NOTEBOOKS["E7"] = {
    "file": "E7_route.ipynb",
    "title": "E7. The route before the CNN: cointegration, the pairs ML layer and the regime model (§10)",
    "question": "Three earlier steps each looked promising on their own numbers: a cointegration screen, an ML layer on pairs, and a "
                "regime switching model. Do they hold up against simple baselines?",
    "scope": "Your Cointegration-Algorithm data and results: Yahoo Finance prices (public), 2006 to 2024 (GOOG/GOOGL to March 2026). "
             "Checks and the HMM rerun by Claude, November 2026.",
    "parts": [
        # ── Part A ──
        {"title": "Part A. The cointegration screen",
         "when": "Your cointegration engine: April to October 2025. The static screen and the rolling scan: April 2026.",
         "question": "Your pairs were chosen as candidates for cointegration. Does cointegration hold, over the whole sample and over time?",
         "tested_intro": "Two of your pairs, EQR/ESS and KO/PEP, with the Engle Granger test (defined below) run on a rolling 504 day "
                         "window every 21 days, as your `cointegration_scan.py` did; below it, the hedge ratio (the weight on the second price) estimated in each window.",
         "tested": [("ep.e7_coint_example", "Green stretches: windows where the test says cointegrated. The hedge ratio below moves between them.")],
         "definitions": r"""**Cointegration.** Two log prices $a_t$ and $b_t$ are cointegrated if some line $a_t - \alpha - \beta b_t$ is stationary (it keeps returning to its mean), although each price alone wanders. $\beta$ is the **hedge ratio**.

**Engle Granger test:** regress $a_t$ on $b_t$, then test the residual for a unit root; a p-value below 0.05 counts as cointegrated. **Johansen trace test:** a test of the same property from a joint model of both prices. **Half life:** from an AR(1) fitted to the residual, the number of days it takes to close half of a gap.

**The static screen** (your `cointegration_screen.py`, 19 April 2026), on all days of each pair's table: a pair passes if Engle Granger (either direction) or Johansen says cointegrated at 5%, and the half life is below 252 days. **Rolling validity:** the share of 504 day windows, one every 21 days, in which Engle Granger says cointegrated.""",
         "method": ["Static screen on the 295 candidate pairs: the share passing each part of the screen.",
                    "Rolling scan on 8 pairs: the share of windows in which cointegration holds."],
         "hero": "ef.e7_coint",
         "hero_read": "Left: the share of the 295 pairs that pass each part of the screen, with 90% intervals. Right: for 8 pairs, the share of rolling windows in which cointegration holds.",
         "if_label": "What you would see if cointegration held",
         "if_worked": "Most pairs would pass the screen (left bars near 1), and the right bars would reach close to 1.",
         "hero_caption": "Few pairs pass; where cointegration holds, it holds only part of the time.",
         "hero_say": "{coint_pass} of {coint_screened} pairs pass the screen; rolling validity ranges from {coint_valid_min} to {coint_valid_max} of windows.",
         "alternatives": [
             {"name": "The screen is too strict", "why": "one test over 19 years may reject a relation that holds most of the time.",
              "say": "*Evidence:* the rolling scan only asks for two years at a time, and still finds cointegration in at most "
                     "{coint_valid_max} of windows. *Verdict: ruled out:* shorter windows do not rescue it."}],
         "verdict": "**Verdict, part A.** Within your Yahoo pairs, cointegration rarely held: {coint_pass} of {coint_screened} pass a full "
                    "sample screen, and in rolling two year windows it held in at most {coint_valid_max} of the time."},
        # ── Part B ──
        {"title": "Part B. The pairs ML layer",
         "when": "Built 10 to 15 April 2026 (`run_models_all_pairs.py`).",
         "question": "Your LightGBM layer predicted the direction of a pair spread's next day move with AUCs of about 0.6 to 0.7 (AUC "
                     "is defined below). Was that a forecast of the spread, or of something simpler?",
         "data": [
             {"md": "### The data\n\n" + E7_DATA_SOURCE + r"""

**Dates.** 2006-01-03 to 2024-12-31 for all 16 pairs; the layer's test folds (21 days each) run from 2008 (252 day training) or 2009 (504 day training) to late 2024.

**The spread.** $s_t = a_t - \beta_t b_t$, with $\beta_t$ the OLS slope of $a$ on $b$ over the last 252 days (at least 100), **re-estimated every day** (`rolling_ols_beta`, as in your script). It uses only past data, but the hedge ratio itself moves from day to day."""},
             {"code": "show(ep.e7_layer_data, 'Middle row: the hedge ratio moves a lot within a year and is sometimes negative. Bottom row: the spread swings by several log units, far more than the legs move against each other: with log prices near 4, a change of the hedge ratio by 0.5 moves the spread by about 2.')"},
             {"say": "**What this means for the layer.** The level of its spread, and the features built from it, are dominated by the hedge ratio times the log price level, not by the two prices moving apart. This is the same mechanism that the result below finds in the layer's target."},
             {"md": "**Data quality of the 16 pairs** (the columns and flags are explained in part C, which uses the same table)."},
             {"code": "display(ep.quality_table('layer'))"},
             {"say": "**How the pairs were chosen.** By hand, by sector: your script's header lists 16 pairs in six sectors (residential "
                     "REITs, consumer staples, utilities, retail REITs, fast food, energy), on 10 April 2026, before the cointegration "
                     "screen existed (19 April). So no test on the layer's test days chose them; general knowledge of well known pairs "
                     "did, which can carry hindsight (pairs become well known partly because they stayed comparable). "
                     "{dq_layer_in_screen} of the {dq_layer_pairs} pass the later screen; {dq_layer_flagged} are flagged in the table. "
                     "**Composition.** Legs repeat: ESS and MAA are each in three pairs, EQR, KIM, NEE and SO in two, so the 16 pairs "
                     "are not 16 independent tests."},
         ],
         "tested_intro": "One pair, KO/PEP, 2015 to 2016: the layer's spread, and the layer's target (the daily change of the spread) split into its parts.",
         "tested": [("ex.e7_examples", "Bottom: the purple part (the hedge ratio's daily change times log PEP) follows the blue target closely.")],
         "definitions": r"""**The layer's target:** the sign of tomorrow's spread change, $s_{t+1} - s_t$. Because $\beta_t$ is re-estimated every day, that change contains $-(\beta_{t+1} - \beta_t)\, b_{t+1}$, a smooth term that does not come from the two prices moving against each other.

**Tradable return:** the change with the hedge ratio held at yesterday's value, $(a_{t+1} - a_t) - \beta_t (b_{t+1} - b_t)$: what a position would earn.

**AUC:** the probability that a randomly chosen up day gets a higher score than a randomly chosen down day (0.5 is chance, 1 is perfect).

**Baselines:** "tomorrow moves like today" (score: today's change of the spread) and the one day reversal on the tradable return (score: minus today's tradable return). **Hedge ratio share:** the share of the target's variance that the smooth term explains.""",
         "method": ["Rebuild the layer's spread and target on exactly its test folds (dates from its own result files).",
                    "Score the two baselines on the same days.",
                    "Compare the mean AUC per pair, and measure the hedge ratio share."],
         "hero": "ef.e7_pairs_layer",
         "hero_read": "Left, per pair: your layer (blue), \"tomorrow moves like today\" (orange) and the reversal on the tradable return (green). Right: the hedge ratio share of each pair's target.",
         "if_label": "What you would see if the layer worked",
         "if_worked": "The blue points would sit clearly right of the orange and green ones: the layer would know more than the one line rules.",
         "hero_caption": "Orange matches or beats blue for most pairs.",
         "hero_say": "Mean AUC: your layer {lgb_auc}, \"like today\" {mom_auc}, reversal on the tradable return {hedged_auc}; the hedge ratio's change is {beta_share} of the target's variance.",
         "alternatives": [
             {"name": "The layer learned reversal", "why": "a next day reversal in closing prices is a known effect, and a spread should revert.",
              "say": "*Evidence:* on the tradable return the reversal reaches a mean AUC of {hedged_auc}. *Verdict: partly:* there is "
                     "a small reversal, far below the layer's AUC, which came from the hedge ratio."},
             {"name": "Early stopping inflated the layer", "why": "its LightGBM models used the test fold itself to decide when to stop training.",
              "say": "*Verdict: not measured;* removing it could only lower the layer's AUC, so the conclusion stands."}],
         "verdict": "**Verdict, part B.** Within these 16 pairs, the layer's AUC ({lgb_auc}) is matched by \"tomorrow moves like today\" "
                    "({mom_auc}), because {beta_share} of its target's variance is the rolling hedge ratio's drift; on the tradable "
                    "return, a one day reversal reaches {hedged_auc}."},
        # ── Part C ──
        {"title": "Part C. The regime model (HMM)",
         "when": "Your HMM work: 10 April to early May 2026 (`hmm_level.py`, 16 April). Rerun by Claude on 29 and 30 November 2026 to the "
                 "design fixed in advance in `narrative/route/HMM_DESIGN.md` (Step 2, on the 44 screened pairs), and again on 30 "
                 "November on pairs chosen without look-ahead (Rerun 3, the main result below).",
         "question": "Your 3-state level HMM beat a single regime AR(1)+GARCH model on three pairs. On a fixed set of pairs, against "
                     "baselines that can also follow a drifting level, does it forecast the spread better, and in which sense?",
         "data": [
             {"md": "### The data\n\n**Source.** The same DuckDB and log closes as part B."},
             {"say": "**Pairs and dates.** The rerun uses the {dq_pairs} distinct pairs that pass your screen. `coint_flags.csv` has "
                     "{dq_rows} passing rows because GOOG/GOOGL is listed twice, from tables ending in 2025 and in 2026; both write "
                     "one output file, which ends on 31 March 2026, so the rerun used the 2026 table. The first day per pair ranges "
                     "from {dq_start_min} to {dq_start_max}; the last day is 31 December 2024 (GOOG/GOOGL: 31 March 2026)."},
             {"md": r"""**Walk-forward.** Train on 504 days, forecast each of the next 63 days one day ahead (one **fold**), then move on by 63 days. The first test day is day 505 of each pair.

**Two spreads.** *Hedge ratio 1* (your original run): $s_t = a_t - b_t$. *Engle Granger:* per fold, $\alpha$ and $\beta$ from an OLS of $a$ on $b$ over that fold's 504 training days only, applied to the fold's training and test days, so it uses no future data."""},
             {"code": "show(ep.e7_data_legs, 'Top: both legs, as change since the first day. Middle: the hedge ratio 1 spread. Bottom: the Engle Granger spread on the test days, one segment per fold. AEM/NGD and CTRA/MTDR are two of the flagged pairs below.')"},
             {"code": "show(ep.e7_data_grid, 'Look for spreads that trend for years (hedge ratio 1 is then far from the relation between the legs) and for single spikes.')"},
             {"md": "**Data quality per pair.** *Missing days:* trading days (the union of all pair tables' dates) without a row. "
                    "*Unchanged days:* days whose close equals the day before (stale prices), per leg. *Largest move:* the largest "
                    "absolute daily log return of each leg, with its date (a split or adjustment error would show as a huge move). "
                    "*Both legs whole period:* both legs have a price from the first to the last day. *Screen hedge ratio:* the "
                    "$\\beta$ of the screen's full sample regression. A pair is **flagged** when more than 2% of a leg's days are "
                    "unchanged or 5 in a row are, when a move beyond 0.25 is more than half reversed the next day, when a move "
                    "exceeds 0.4, or when $|\\beta| < 0.3$."},
             {"code": "display(ep.quality_table('hmm'))"},
             {"say": "{dq_flagged} of the {dq_pairs} pairs are flagged; no day is missing (at most {dq_missing_max}), and both legs "
                     "trade over the whole period in {dq_whole} pairs. What the flags mean:\n\n"
                     "1. **{dq_low_beta} pairs have a screen hedge ratio near zero or negative** (AEM/AU, AEM/EGO, AEM/NGD, NEM/NGD, "
                     "CTRA/MTDR): the legs barely move together. They passed the screen because a combination with almost no weight "
                     "on one leg looked stationary, and with hedge ratio 1 their spread is not the relation the screen found.\n"
                     "2. **NGD on 19 September 2008:** +0.70, then −0.48 the next day. Most likely a data error.\n"
                     "3. The other large moves fall on crisis days: December 2008 for the REITs, 9 and 18 March 2020 for oil and gas "
                     "(MTDR drops by 1.03 in log terms, about 64%, on 9 March 2020). They look real, but they dominate those spreads.\n"
                     "4. **Stale prices** in {dq_stale} pairs, mostly with a low priced leg (gold and silver miners, office REITs), on 2% "
                     "to 5% of days. No sign of forward filling: in no pair are both legs unchanged on the same day on more than 0.2% "
                     "of days."},
             {"say": "**How the pairs were chosen, and look-ahead.** Your screen (`cointegration_screen.py`, 19 April 2026) tested "
                     "each pair on all days of its table, from the first day to the last. The HMM's test days are day 505 onward of "
                     "the same tables, so the screen saw every test day: {dq_test_in_screen} of the pairs' test periods lie inside "
                     "the screen's period (figure below). **This is look-ahead selection:** the pairs were chosen because their spread "
                     "looked mean reverting over a period that includes the days the models are scored on. What it means:\n\n"
                     "1. It favours every model with a pull back to a level (the HMM's OU states and all AR(1) baselines) over the "
                     "random walk baseline. The CRPS result \"no better than a random walk\" therefore holds despite a selection "
                     "that helps the HMM.\n"
                     "2. The HMM and the AR(1) baselines are scored on the same selected pairs, so their comparison is fairer, but "
                     "not immune: pairs selected for looking stationary may suit any model that assumes a stable level, and the "
                     "log score gain could be smaller on pairs chosen without look-ahead.\n"
                     "3. Your original three pairs (16 April) were not chosen by this screen, which came three days later; two of "
                     "them fail it."},
             {"code": "show(ep.e7_screen_timeline, 'For every pair, the orange bar (the days the screen used) covers the green bar (the test days).')"},
             {"say": "**Rerun 3: pairs chosen without look-ahead.** The 295 candidate pairs themselves came from a whole period search "
                     "(`go_signals_summary.txt`, November 2025: a within industry pair was kept if it passed a correlation and "
                     "ADF/KPSS check on any date from 2006 to 2024). Rerun 3 therefore goes back to every pair within your 22 "
                     "industry datasets ({h3_candidates} pairs), keeps the {h3_eligible} with enough history, runs your screen on "
                     "**2006 to 2014 only** ({h3_pass} pass), drops pairs with a screen hedge ratio below 0.3, a leg with more than "
                     "5% stale days or a data error in the screen period, and every pair with NGD: **{h3_pairs} pairs**, of which "
                     "{h3_overlap} are among the old 44. The models are trained and tested on data from 2015 on only, so the test "
                     "days (2017 to 2024) were never seen by the screen. Spread (b) uses the hedge ratio from the 2006 to 2014 "
                     "regression, fixed. Two data notes: the per ticker tables hold rows with a close of 0 on market holidays from "
                     "2018 on, which were dropped; and some large moves fall in the test period (SITC's spin-off in September 2024, "
                     "PCG's bankruptcy in 2019), which stay in, because the selection may not use test data."},
             {"md": "**Pair composition.** Industries come from your `ticker_metadata` table, grouped into broad sectors; GOOG and "
                    "GOOGL have no entry (two share classes of one company)."},
             {"code": "show(ep.e7_composition, 'Left: sectors of the pairs. Right: tickers that are a leg of more than one pair.')"},
             {"say": "The {dq_pairs} pairs come from {dq_sectors} groups; {dq_multi_tickers} tickers are a leg of more than one pair, "
                     "and {dq_shared_pairs} of the {dq_pairs} pairs share a leg with another pair. The intervals around the shares "
                     "below treat the pairs as independent, so with this much overlap they are too narrow."},
         ],
         "tested_intro": "One pair, EQR/ESS (hedge ratio 1): the spread, and the daily scores of the HMM against two baselines (defined "
                         "below), added up over the test days. A rising line means the HMM scored better on those days.",
         "tested": [("ep.e7_hmm_example", "Log score: the HMM gains mostly in 2010 and 2011. CRPS against the random walk: it ends below zero.")],
         "definitions": r"""**Regime model:** your 3-state HMM on the spread level: two OU states (each with its own equilibrium and speed) and one random walk state, each with a GARCH(1,1) variance. Tomorrow's forecast is a mixture of the states' Gaussians, weighted by how likely each state is today.

**Baselines:** AR(1)+GARCH (one regime); the same with a linear trend; the same around a 63 day moving mean (both of these can follow a drifting level); the best of these three per pair, chosen on the first half of the folds; and a random walk + GARCH. New in Rerun 3: **Student t AR(1)+GARCH**, one regime with heavy tailed errors, its degrees of freedom estimated on each training fold.

**Log score:** the log density of the actual value under the forecast (higher is better); it rewards a well shaped distribution, especially the right width. **CRPS:** a distance between the forecast distribution and the actual value, in the units of the spread (lower is better); it mostly judges where the forecast is centred. **Lift:** the mean daily score difference, HMM minus baseline.

**Diebold Mariano test:** per pair, whether the mean daily score difference is zero, with standard errors that allow for autocorrelation. **Benjamini Hochberg (BH) at 10%:** a correction across the pairs so that at most about 10% of the pairs called significant are false discoveries.

**The pre-registered rule** (fixed in `HMM_DESIGN.md` before the run). *Robust:* in both spreads, the median lift over pairs is positive against all three AR(1) baselines (interval excluding zero), and the HMM is significantly better than the best of them in at least a third of the pairs. *Drift following:* a clear lift over plain AR(1)+GARCH that shrinks below half against the trend or the local mean baseline. *Rerun 3's rule* (written before it ran): a pair counts if the HMM is significantly better in log score, after BH, than both AR(1)+GARCH and the Student t AR(1)+GARCH; the claim survives if at least half of the pairs count, in both spreads.""",
         "method": ["For each pair, spread and fold: fit every model on the 504 training days and score each of the next 63 days.",
                    "Per pair and baseline: the lift and a Diebold Mariano test; BH across the pairs.",
                    "The share of pairs where the HMM is significantly better, with a 90% interval; apply the pre-registered rule.",
                    "Step 2: the 44 screened pairs, 2006 to 2024 (selected with look-ahead). Rerun 3, the main result: the "
                    "clean pairs, test days 2017 to 2024, with the Student t baseline added."],
         "hero": "ef.e7_hmm3",
         "hero_read": "Rerun 3. Each point: the share of the 43 clean pairs where the HMM is significantly better than one baseline, for the two spreads (blue: hedge ratio 1, purple: the hedge ratio from 2006 to 2014), with a 90% interval. The shaded column is the Student t baseline; the dashed line is the rule's threshold (it applies to the log score only). Left: log score; right: CRPS.",
         "if_label": "What you would see if the HMM's regimes forecast the spread better",
         "if_worked": "In the left panel, the points in the shaded Student t column would sit above the dashed line, like those of the Gaussian baselines.",
         "hero_caption": "Above the line against Gaussian baselines, at zero against the Student t: heavy tails, not regimes.",
         "hero_say": "Log score: the HMM is better than AR(1)+GARCH in {h3_ls_ar1_a} (hedge ratio 1) and {h3_ls_ar1_b} (fixed hedge "
                     "ratio) of the {h3_pairs} pairs, but better than the Student t AR(1)+GARCH in {h3_ls_t_a} and {h3_ls_t_b} "
                     "(90% interval up to {h3_ls_t_hi_a}) and worse in {h3_ls_t_worse_a} and {h3_ls_t_worse_b}; median lift "
                     "against it {h3_ls_t_lift_a}. Pairs that count under the rule: {h3_counting_a} and {h3_counting_b}. CRPS: "
                     "better than the random walk in {h3_crps_rw_a} and {h3_crps_rw_b}.",
         "alternatives": [
             {"name": "The gain is drift following", "why": "a model with level states can win just by tracking a level that drifts, which a mean reverting baseline cannot.",
              "say": "*Evidence:* against the trend and local mean baselines the HMM is better about as often ({hmm_ls_trend}, "
                     "{hmm_ls_lm}) as against plain AR(1)+GARCH ({hmm_ls_ar1}). *Verdict: ruled out* by the pre-registered rule."},
             {"name": "The original CRPS advantage was real", "why": "your original run showed a much sharper CRPS for the HMM.",
              "say": "*Evidence:* the mixture CRPS in `hmm_level.py` subtracted the spread term twice and is wrong even for one "
                     "Gaussian (Step 1 of `narrative/route/HMM_EPISODE.md`). Corrected, the HMM beats the random walk in CRPS in "
                     "{hmm_crps_rw} of pairs. *Verdict: ruled out:* the sharper CRPS was a computing error."},
             {"name": "It is heavy tails, not regimes", "why": "a mixture of Gaussians has heavier tails than one Gaussian, and the log score rewards that.",
              "say": "*Evidence:* in Rerun 3 a single regime Student t AR(1)+GARCH is never beaten (the HMM is better in "
                     "{h3_ls_t_a} of pairs, worse in {h3_ls_t_worse_a}); its fitted degrees of freedom have a median of {h3_nu_a}, "
                     "a heavy tail. *Verdict: confirmed* within this scope."},
             {"name": "The selection made it look good", "why": "the 44 pairs of Step 2 were chosen with look-ahead (see the data section).",
              "say": "*Evidence:* on the clean pairs the HMM still beats Gaussian AR(1)+GARCH in {h3_ls_ar1_a} and {h3_ls_ar1_b} "
                     "of pairs (Step 2: {hmm_ls_ar1}). *Verdict: partly:* the selection inflated the share, but did not create the "
                     "gain over Gaussian baselines; heavy tails did."},
             {"name": "Step 2 showed a robust gain on 44 pairs", "why": "the larger, earlier rerun passed its own pre-registered rule.",
              "fig": "ef.e7_hmm", "caption": "Step 2, the 44 pairs selected with look-ahead, without the Student t baseline.",
              "say": "*Evidence:* better than AR(1)+GARCH in {hmm_ls_ar1} of the {hmm_pairs} pairs, than the trend baseline in "
                     "{hmm_ls_trend}, than the local mean in {hmm_ls_lm}; in CRPS better than the random walk in {hmm_crps_rw}. "
                     "*Verdict: superseded:* those pairs were selected with look-ahead, and that rule had no heavy tailed baseline."}],
         "verdict": "**Verdict, part C.** On {h3_pairs} pairs chosen without look-ahead, the HMM's log score claim "
                    "{h3_overall} the pre-registered rule: it beats Gaussian single regime models, never a single regime model "
                    "with Student t errors, and in CRPS it beats the random walk in only {h3_crps_rw_a} of pairs. What looked like "
                    "regimes was heavy tails, and it did not forecast where the spread goes."},
    ],
    "verdict": "**Verdict.** Within these scopes: cointegration rarely held; the pairs layer's AUC was mostly the hedge ratio's drift; "
               "the regime model's better density was heavy tails, which one Student t model matches, and it did not forecast "
               "where the spread goes.",
    "limitations": "Yahoo prices (the adjustment is not recorded); daily data; the pairs share legs; the tickers of the industry "
                   "datasets were hand chosen in 2025 (well known names that still trade); Step 2's pairs were selected with "
                   "look-ahead (Rerun 3 repairs this, on 43 pairs and test years 2017 to 2024); a regime model with Student t states "
                   "was not tested; the original runs were repeated only for the HMM; the pairs layer was not retrained.",
    "who": "All three steps, the data and the screen are yours; the HMM rerun, the checks and the data description are Claude's.",
    "status": "**Changes** §10: the pairs ML layer gets its own row; row C changes from \"the fit did not hold consistently\" to \"a "
              "better density than Gaussian models, explained by heavy tails; no better point forecast\".",
    "appendix": "display(pd.read_csv(ef.NAR / 'pairs_reversal_check.csv').round(3))",
}

# ── E0: the pipeline on synthetic data ────────────────────────────────────────
INPUTS["E0"] = ["e0_recovery.csv", "e0_vr.csv", "power_curve.csv", "power_pca.csv", "trend_t6d_calibration.csv",
                "power_regime/summary.csv"]

NOTEBOOKS["E0"] = {
    "file": "E0_synthetic_validation.ipynb",
    "title": "E0. The pipeline on synthetic data: does it find what was planted?",
    "question": "Every CRSP notebook runs real data through the same pipeline: a residualization, an OU fit on a window, and a "
                "comparison with nulls. Before a \"nothing found\" on real data means anything, the pipeline must find what is there. "
                "This notebook checks it on a synthetic market where the answer is known.",
    "scope": "Synthetic markets from `residual_reversion/synthetic.py` only: 600 days and 120 stocks for the recovery check, 1,500 "
             "days for the variance ratios, one 2,520 day series for the nulls, and larger markets for the power results (reused "
             "from `power_check.py` and `power_pca.py`). No real data, so every series may be shown. Nothing was rerun for this "
             "version of the notebook.",
    "context": r"""**Written last, read first.** This notebook was written on 30 November 2026, after E1 to E7, but it checks the tools that all of them use, so it comes first in the reading order.

**What the earlier work assumed without checking.**

1. *PCA residuals are close to the true residuals.* Used by the CRSP replication (the two stage rolling PCA with $k = 18$ in `residual_reversion/factor_residuals.py`) and so by every OU fit on its residuals: E2, E3, E4 (its CRSP part), E5 and E6. Your PoC (E1) did not use PCA: its portfolios are excess returns and its stocks FF5 residuals, which this notebook does not check.
2. *The nulls remove reversion and nothing else.* Used wherever real data is compared with sign flipped data: E1 (portfolio moves), E2 (also block sign flips and the block bootstrap), E3 and E4 (disagreement and trends against the null), E5 and E6 (19 sign flip draws).
3. *The tests could detect a realistic effect.* Used each time a result says "not different from the null": E2's pooled skill and persistence, E5's model gain, E6's endpoints.

**Its place in the story.** The story of E1 to E7 is that every apparent success dissolved under a stricter test. Read alone, that could also mean that the code is broken and would find nothing anywhere. This notebook turns it into a narrower statement: the code finds planted signal of a known size, and the real data has little or none at that size.""",
    "context_say": "**What E0 confirms, qualifies and leaves untested.**\n\n"
                   "* *Confirms:* the sign flip removes planted reversion (VR(20) {nl_flip_vr} against {nl_real_vr} for the planted "
                   "series) and keeps the size of every move; the PCA residual tracks the true one (median correlation "
                   "{rec_true_fixed} at the true number of factors).\n"
                   "* *Qualifies:* residualization loses part of the reversion: {vr_kept_min} to {vr_kept_max} of the planted drop in "
                   "the variance ratio survives PCA. The block bootstrap keeps most of a fast OU (VR(20) {nl_boot_vr}), so it is a "
                   "null for \"no dependence beyond 21 days\", not for \"no reversion\". Power is good only for large, constant "
                   "effects: at an OU share of 0.4 in a fifth of stocks the test detects {pw_c_04} on the true residual at CRSP size, "
                   "but {pw_p_pca_04} through the pipeline on a smaller market.\n"
                   "* *Leaves untested:* FF5 residuals (your PoC stocks); volatility clustering, jumps and a changing universe; the "
                   "power of the persistence statistic (it never rose above its false alarm rate in any power run) and of the "
                   "operating conditions design (no positive control).\n\n"
                   "**What this changes in reading E1 to E6.**\n\n"
                   "* *Strong \"nothing found\":* E2's pooled skill at short windows (a constant OU share of about {pw_c_80} in a fifth "
                   "of stocks on the true residual, about {pw_p_80} through the pipeline, would be detected 80% of the time); E6's "
                   "group effects (its own control on this market detects a per group $R^2$ of {h6_r2} in {h6_p6} of simulations); "
                   "E1 (its own positive control).\n"
                   "* *Weak \"nothing found\":* anything episodic (OU switching on and off is detected in {pw_p_ep_pca_06} of markets "
                   "through the pipeline even at share 0.6), the persistence of a stock's skill (E2), and E5's operating conditions "
                   "(no positive control, and its episodes are exactly the kind of effect the pipeline hides).",
    "tested_intro": r"""**(a) The model.** Daily excess returns of stock $i$ on day $t$ are a factor part plus an idiosyncratic part,
$$x_{i,t} = \beta_{i,t}^\top f_t + u_{i,t},$$
with $K = 14$ factors in $f_t$: a market factor, 10 industry factors (each stock loads on its own industry) and 3 style factors. The loadings can drift: $\beta_{i,t} = \beta_{i,0} + \sum_{s \le t} \xi_{i,s}$ with $\xi_{i,s} \sim N(0, \delta^2)$ on the loadings that exist ($\delta = 0$ means fixed loadings). The idiosyncratic part is the daily change of a level that is a random walk plus an OU process:
$$u_{i,t} = \sigma_i \left( \sqrt{1 - \pi}\; z_{i,t} + (o_{i,t} - o_{i,t-1}) \right), \qquad o_{i,t} = b\, o_{i,t-1} + \sigma_o\, \eta_{i,t}, \qquad \sigma_o^2 = \frac{\pi (1 - b^2)}{2 (1 - b)},$$
with $z$ and $\eta$ independent standard normal. The scaling makes the OU part's share of the daily variance of $u$ exactly $\pi$, the **OU share**, and $b$ is the OU's daily persistence ($b = 0.9$: a half life of about 7 days). A perfect residualization would then give the variance ratio
$$\text{VR}(q) = (1 - \pi) + \pi\, \frac{1 - b^q}{q\,(1 - b)}.$$

**What was run for the plot below.** `decomposition_parts` in `narrative/evidence_synthetic.py`, when this notebook runs: `simulate_market` with $T$ = 750 days, $N$ = 30 stocks, the default 10 industries and 3 styles, $\pi$ = 0.4, $b$ = 0.9, seed 5, and the same market again with $\pi$ = 0. Because both draw the same random numbers, the split is exact: random walk part $= \sqrt{1 - \pi}$ times the residual of the $\pi = 0$ market, OU part = the residual minus that, factor part = the return minus the residual. Each line is one part of one stock, cumulated over the days.""",
    "tested": [("es.e0_decomposition", "Grey: the part the factors explain; blue: the random walk part; purple: the OU part, which keeps returning to zero.")],
    "definitions": DEF_OU_WINDOW + "\n\n" + DEF_SKILL + "\n\n" + r"""**Residualization (the pipeline's).** Each day, the first $k$ principal components of the past 252 days of returns serve as factors, and the residual is what they do not explain (`two_stage_residuals`, the function used on CRSP). The correlation of estimated with true residual returns, per stock, measures how well it recovers $u$.

**Variance ratio** $\text{VR}(q)$: the variance of $q$ day sums of daily moves divided by $q$ times the variance of daily moves. 1 for a random walk; below 1 means reversion. In a finite sample of $n$ days it is biased down by about $q/n$.

""" + DEF_NULL + r""" **Block bootstrap:** the series is cut into blocks of a fixed length (21 days in (d) below; E2 used 10), which are drawn at random with replacement and laid end to end; dependence inside a block survives.

**Power:** the share of simulated markets, with a planted effect of a given size, in which the test says "real beats the null".""",
    "method": ["(a) Simulate a market with known factors, loadings and residuals.",
               "(b) Residualize it with the pipeline for $k$ from 1 to 40, with fixed and with drifting loadings (the drift rate calibrated on CRSP); per stock, correlate the estimated with the true residual returns.",
               "(c) Plant OU of share $\\pi$ = 0, 0.2 and 0.4 ($b = 0.9$); compute VR($q$) from theory, from the true residuals and from the pipeline's residuals at the true $k$.",
               "(d) Build sign flip and block bootstrap versions of one planted series; compare autocorrelation, VR and volatility.",
               "(e) Read the power of the pooled skill test from the existing power runs.",
               "(f) Read its power against reversion that switches on in stress from the regime power runs."],
    "method_note": "The main result below is (c), planted signal in and out; (b), (d) and (e) follow as checks of the other links. "
                   "Each has a \"What was run\" paragraph before its plot and the result in numbers after it.",
    "hero": "es.e0_vr",
    "hero_heading": "(c) Planted signal in, measured signal out",
    "hero_read": "Left: VR($q$) for each OU share; dashed: theory, circles: the true residual, squares: the pipeline's residual. Below 1 means reversion. Right: how much of the drop in VR caused by the planted OU (compared with the same market without OU) survives in the pipeline's residual.",
    "if_label": "What you would see if the pipeline were perfect",
    "if_worked": "The squares would lie on the circles, and the right panel would sit at 1.",
    "hero_run": "**What was run.** `narrative/e0_synthetic.py` (its VR part), one synthetic market per OU share from `simulate_market` "
                "in `residual_reversion/synthetic.py`: $T$ = {vr_T} days, $N$ = 120 stocks, $K$ = 14 factors (1 market, 10 "
                "industries, 3 styles), fixed loadings, $b$ = 0.9, $\\pi$ = 0, 0.2 and 0.4, seed 11 for all three, so the markets "
                "differ only by their OU part. The residualizer is `two_stage_residuals` in `residual_reversion/factor_residuals.py` "
                "with $k$ = 14 (the true number), a 252 day window, and at least 126 days of history for a stock outside the core. "
                "The estimator is `variance_ratios` in `residual_reversion/reversion.py`: per stock, the variance of overlapping $q$ "
                "day sums divided by $q$ times the daily variance, each stock's mean removed, then averaged over the 120 stocks, on "
                "the {vr_days} days that have a residual. The theory line is the formula in (a). **Share kept** (right panel): the "
                "drop in VR that the planted OU causes on the pipeline's residual (relative to the same market without OU), "
                "divided by the same drop on the true residual. One line is one OU share and one source; there are no intervals, "
                "because each is one market.",
    "hero_caption": "The squares sit a little above the circles: the pipeline keeps most of the planted reversion, not all of it.",
    "hero_say": "*Result:* at $q$ = 20 with OU share 0.4, VR is {vr_theory_04_20} in theory, {vr_true_04_20} on the true residual and "
                "{vr_pipe_04_20} on the pipeline's; the pipeline keeps {vr_kept_04_20} of the planted drop, and {vr_kept_min} to "
                "{vr_kept_max} over horizons from 5 to 60 days and both shares. Without OU the pipeline's residual sits a little "
                "closer to 1 than the true one ({vr_pipe_0_20} against {vr_true_0_20}), and the true residual sits slightly below "
                "the theory at long horizons (the finite sample bias of about $q/n$). *For the real-data notebooks:* residualization "
                "costs about a tenth of a planted reversion, not most of it: a real effect would reach E2, E5 and E6 weakened, not "
                "erased.",
    "alternatives_heading": "Checks of the other links",
    "alternatives": [
        {"name": "(b) Recovery of the residuals: the residualization loses the residual",
         "why": "PCA estimates the factors from the same data; with the wrong $k$, or with drifting loadings, the residual could be mostly estimation error.",
         "run": "**What was run.** `narrative/e0_synthetic.py` (its recovery part). One synthetic market from `simulate_market`: $T$ = "
                "{e0_T} days, $N$ = {e0_N} stocks, $K$ = 14 factors (1 market, 10 industries, 3 styles, with daily volatilities of "
                "1.0%, 0.6% and 0.4%), a residual volatility of 1.5% a day times a stock factor between 0.6 and 1.4, OU share $\\pi$ = "
                "0.3 with $b$ = 0.9, seed 11. Two versions: fixed loadings, and loadings drifting as a random walk with a daily "
                "standard deviation of {drift}. That rate is calibrated on CRSP by `calibrate_drift` in `narrative/trend_analysis.py` "
                "(`results/narrative/trend_t6d_calibration.csv`): on CRSP, the standard deviation of the change in a stock's market "
                "beta between consecutive 252 day windows, with the part explained by estimation error removed, is {drift_target}; "
                "the synthetic drift rate is interpolated on a grid so that the same statistic matches. Each version is residualized "
                "with `two_stage_residuals` (252 day window) for $k$ = 1, 4, 8, 11, 14, 17, 25 and 40. The estimator: per stock, the "
                "Pearson correlation between the estimated residual log return and the true one, $\\log(1 + u)$, over the "
                "{rec_days} days that have a residual. One dot is the median over the {e0_N} stocks for one $k$; the band runs from "
                "the 10th to the 90th percentile of stocks. One market, so there is no interval over simulations.",
         "fig": "es.e0_recovery", "caption": "Lines: the median stock; bands: 10th to 90th percentile of stocks; dashed: the true number of factors.",
         "say": "*Result:* at the true $k$ = {k_true} the median correlation is {rec_true_fixed} (10th to 90th percentile of stocks "
                "{rec_q10} to {rec_q90}), {rec_true_drift} with drifting loadings. It peaks at $k$ = {rec_best_k} (the weak style "
                "factors are hard to estimate at this size), is still {rec_k1} at $k$ = 1 (the industry and style factors are small "
                "next to the residual), and falls to {rec_kmax} at $k$ = {rec_kmax_k}. *For the real-data notebooks:* if CRSP's factor "
                "structure is like this one, its PCA residuals are mostly the stocks' own moves, and too many factors cost more than "
                "too few; the flat curve is also why recovery alone cannot pick $k$ (E3). *Verdict: ruled out at this size.*"},
        {"name": "(d) The nulls: they leave reversion in, or change the volatility",
         "why": "a null is fair only if it removes the reversion and keeps everything else that makes OU look good or bad by chance.",
         "run": "**What was run.** `null_versions` in `narrative/evidence_synthetic.py`, when this notebook runs. One synthetic "
                "residual from `simulate_market` with $T$ = 2,520 days, $N$ = 1, one industry and no style factors, $\\pi$ = 0.4, "
                "$b$ = 0.9, seed 3; only its true residual is used (no residualization). *Sign flip:* each day's move multiplied by "
                "+1 or −1 with probability one half (random generator seed 4), 20 draws. *Block bootstrap:* `block_bootstrap` in "
                "`narrative/ou_null_diagnosis.py`: circular, blocks of 21 days drawn with replacement, seeds 5 to 24, 20 draws. E2 "
                "(Q6) used the same function with 10 day blocks, and as its 5 and 21 day nulls a block sign flip (`block_flip`, one "
                "sign per block); both keep the dependence inside a block by the same mechanism as the one shown here, but only the "
                "21 day block bootstrap is shown. Shown: the cumulative path of the first 500 days (one draw of each null); the autocorrelation of daily "
                "moves at lags 1 to 10; VR($q$) for $q$ from 1 to 60 (`variance_ratios`); the 63 day rolling standard deviation, "
                "annualised. For the nulls the lines are means over the 20 draws and the bands their 5th to 95th percentiles; the "
                "dashed lines are the theory for the planted series (autocorrelation $-\\pi (1 - b) b^{{k-1}} / 2$ at lag $k$, and VR "
                "from (a)).",
         "fig": "es.e0_nulls", "caption": "Blue: the planted series; orange: sign flip; green: 21 day block bootstrap; bands: 5th to 95th percentile over 20 draws; dashed: theory for the planted series.",
         "say": "*Result:* averaged over lags 1 to 3, the autocorrelation is {nl_real_ac} for the planted series, {nl_flip_ac} for the "
                "sign flip and {nl_boot_ac} for the block bootstrap; VR(20) is {nl_real_vr} (theory {nl_theory_vr}), {nl_flip_vr} and "
                "{nl_boot_vr}. The sign flip's volatility path stays within {nl_flip_vol} of the planted series' (the rolling window "
                "removes its own mean, which the flips change slightly); the block bootstrap's is up to {nl_boot_vol} away, because "
                "it reorders the days. *For the real-data notebooks:* a gap between real data and the sign flip null is about "
                "reversion, not volatility; the block nulls of E2 keep short term dependence by design, so a gap that survives them "
                "comes from slower dependence. *Verdict:* the sign flip is the right null for \"is there reversion\"; the block "
                "bootstrap is a different null, used on purpose."},
        {"name": "(e) Power: the test cannot see planted reversion",
         "why": "daily residuals are noisy, so a test could miss even a real effect.",
         "run": "**What was run.** Two existing runs, read here, not rerun. **`narrative/power_check.py`** "
                "(`results/narrative/power_curve.csv`): synthetic markets built by `planted_market`, each from two `simulate_market` "
                "draws with the same seed (one industry, no style factors), so the planted stocks differ from the others only by their "
                "OU part; $T$ = {pw_c_T} days and $N$ = {pw_c_N} stocks, matching the CRSP sample of the skill diagnostics "
                "({pw_crsp_stocks} stocks drawn at random, {pw_crsp_elig} eligible per day on average); OU of share $\\pi$ = 0, 0.02, "
                "0.05, 0.1, 0.2 and 0.4 with $b$ = 0.9 planted in 20% of the stocks; {pw_c_sims} markets per level, seeds 1000 + 100 × "
                "level number + simulation number; tested on the true residual (no residualization). **`narrative/power_pca.py`** "
                "(`results/narrative/power_pca.csv`): $T$ = 2,520, $N$ = 300, $K$ = 14 (1 market, 10 industries, 3 styles), $b$ = "
                "0.9 in 20% of the stocks, $\\pi$ = 0, 0.2, 0.4 and 0.6, {pw_p_sims} markets per level, seeds 7000 + 100 × level "
                "number + simulation number; each market tested on the true residual and on `two_stage_residuals` with $k$ = 14; the "
                "planted OU either constant or in episodes (each planted stock switches between OU and no OU as a two state Markov "
                "chain with a mean of 126 days in each state). **The test, in both:** the OU fit D1 (c) with D2 (a), $W$ = 60, $H$ = "
                "5, on every stock and day; the pooled skill; compared with 19 sign flip versions of the same residuals (`flip_test` "
                "in `power_check.py`); detected if the real pooled skill is higher than all 19, a one sided test at 5%. One dot is one "
                "planted strength: the share of its markets in which the test detected; the bars are 90% Wilson intervals for that "
                "share.",
         "fig": "es.e0_power", "caption": "Each point: the share of simulated markets in which the test said \"real beats the null\"; bars: 90% intervals; dashed: the 5% false alarm rate.",
         "say": "*Result:* on the true residual at CRSP size the test detects in {pw_c_0} of markets at $\\pi$ = 0 (the false alarm "
                "rate), {pw_c_01} at 0.1, {pw_c_02} at 0.2 and {pw_c_04} at 0.4, so 80% is reached at about $\\pi$ = {pw_c_80}. "
                "Through the pipeline (smaller markets) {pw_p_pca_04} at 0.4 (90% interval {pw_p_pca_04_lo} to {pw_p_pca_04_hi}) "
                "and {pw_p_pca_06} at 0.6, so 80% at about {pw_p_80}; in episodes {pw_p_ep_pca_06} at 0.6 ({pw_p_ep_true_06} on "
                "the true residual). *What \"detected 40% of the time\" means:* of the simulated markets with that planted strength, "
                "the test said \"real beats null\" in 40%. *For the real-data notebooks:* E2's \"not better than the null\" excludes "
                "a constant OU share of about {pw_c_80} to {pw_p_80} in a fifth of stocks; it does not exclude smaller or episodic "
                "reversion. *Verdict: partly:* large constant effects would be seen, small or episodic ones not."},
        {"name": "(f) Power against reversion that switches on in stress",
         "why": "Nagel (2012) finds that reversal pays mainly in turmoil, so the reversion a test should find may be on only in stressed periods.",
         "run": "**What was run.** `narrative/power_regime/run_power_regime.py` (design and report in `narrative/power_regime/`, "
                "`results/narrative/power_regime/summary.csv`): `simulate_market_regime`, a market wide calm and stress regime (stress "
                "on 15% of days, mean spell 60 days), GARCH(1,1) idiosyncratic variance doubled in stress, and in 20% of stocks an OU "
                "share $\\pi_{{\\text{{stress}}}}$ = 0.2, 0.4, 0.6 or 0.8 on stress days only ($b$ = 0.9); against the constant share "
                "simulator at the same time average share, 0.15 $\\pi_{{\\text{{stress}}}}$. {rg_sims} markets per level, {rg_sims0} "
                "without OU. The same two arms as (e): the true residual at CRSP size, and `two_stage_residuals` on a smaller market. "
                "The same test as (e), plus the pooled skill on the top 15% of days by trailing market wide residual volatility.",
         "fig": "es.e0_power_regime", "caption": "Each point: the share of simulated markets in which the test said \"real beats the null\"; bars: 90% intervals; dotted: the nominal 5% false alarm rate. Top axis: the OU share in stress.",
         "say": "*Result:* on the true residual the test detects switching reversion in {rg_true_sw_u_4} of markets at "
                "$\\pi_{{\\text{{stress}}}}$ = 0.4, {rg_true_sw_u_6} at 0.6 and {rg_true_sw_u_8} at 0.8 (the high volatility days "
                "only: {rg_true_sw_c_4}, {rg_true_sw_c_6}, {rg_true_sw_c_8}), more than a constant share with the same time average "
                "({rg_true_co_u_8} at 0.8). Through the pipeline it detects {rg_pca_sw_u_8} at 0.8 ({rg_pca_sw_c_8} on the high "
                "volatility days). False alarms without OU: {rg_true_fp_u} (true residual) and {rg_pca_fp_u} (pipeline). *For the "
                "real-data notebooks:* strong reversion that is on only in stress would be seen on the true residual, but not through "
                "the PCA residuals that E2 uses. *Verdict: no* for the pipeline: switching reversion up to an OU share of 0.8 in "
                "stress would likely have been missed."},
    ],
    "verdict": "**Verdict.** On synthetic markets of this kind:\n\n"
               "* **What the pipeline recovers:** the residual (median correlation {rec_true_fixed} with the truth at the true number "
               "of factors, {rec_true_drift} with loadings drifting at the CRSP rate); and the sign flip null removes reversion while "
               "keeping the size of every move.\n"
               "* **What it loses:** about a tenth of a planted reversion: {vr_kept_min} to {vr_kept_max} of the planted drop in the "
               "variance ratio survives residualization.\n"
               "* **The detection limit at CRSP size:** on the true residual, 80% detection at an OU share of about {pw_c_80} in a "
               "fifth of stocks ({pw_c_04} at 0.4); through the pipeline, measured on a smaller market, at about {pw_p_80} "
               "({pw_p_pca_04} at 0.4). Episodic reversion stays nearly invisible ({pw_p_ep_pca_06} at 0.6).\n\n"
               "So \"nothing found\" in E2, E5 and E6 means \"nothing of this size\", not \"nothing\".",
    "relies": [("E7", "does not use the synthetic market: the pairs are real spreads, and simple baselines play the role of the nulls."),
               ("E1", "the positive control simulates AR(1) windows of known persistence, as in (a), and the nulls are the sign flip of (d) on portfolio moves."),
               ("E4", "the trend mechanisms (T1, T2) run on this market, with the drifting loadings of (b)."),
               ("E3", "the public example of disagreeing residualizations and the stress check R3 run on this market; (b) shows why no $k$ stands out."),
               ("E2", "the size bound is (e), and the nulls are those of (d)."),
               ("E5", "uses the sign flip null of (d); no positive control exists for the episode design."),
               ("E6", "the positive control H6 plants a group effect in this market and asks whether the endpoints find it.")],
    "claims": "| Claim in a later notebook | What in E0 supports it | How strongly |\n"
              "|---|---|---|\n"
              "| E2: per stock OU forecasts do not beat the null | (e): 80% detection at an OU share of about {pw_c_80} (true residual, CRSP size) to {pw_p_80} (through the pipeline) in a fifth of stocks | strong for constant effects of that size; weak for smaller ones |\n"
              "| E2: no per stock state, no episodes of skill | (e): episodes detected in {pw_p_ep_pca_06} of markets at share 0.6 through the pipeline | weak: almost no power |\n"
              "| E1 to E6: a gap between real data and the sign flip null is about reversion | (d): the sign flip removes the planted reversion (VR(20) {nl_flip_vr} against {nl_real_vr}) and keeps each move's size | strong |\n"
              "| E2: the block nulls (5 and 21 day block sign flips, a 10 day block bootstrap) narrow the long window gap, so part of it is dependence within a month | (d): a 21 day block bootstrap keeps the dependence inside a block, including most of a fast OU (VR(20) {nl_boot_vr}); E2's block nulls keep it by the same mechanism (not shown here) | moderate: these nulls keep reversion as well as continuation inside a block, so they say \"dependence within a block\", not which sign |\n"
              "| E2, E5, E6: results on PCA residuals describe the stocks, not the residualization | (b): correlation {rec_true_fixed} with the truth; (c): {vr_kept_min} to {vr_kept_max} of a planted reversion survives | moderate: one synthetic market, cleaner than CRSP |\n"
              "| E3: no rule picks $k$ | (b): recovery is flat from $k$ = 1 to the true $k$ and peaks at {rec_best_k}, not {k_true} | supporting |\n"
              "| E4: estimation alone creates spurious trends | (b): loadings drifting at the CRSP rate ({drift} a day), the mechanism T1 uses, cost little recovery ({rec_true_drift} against {rec_true_fixed}) | supporting; the trend result itself is in E4 |\n"
              "| E5: the operating conditions add nothing beyond the null | (d) only; (e) shows that episodes are nearly invisible through the pipeline | weak: no positive control |\n"
              "| E6: no group effect above the size bound | H6 runs on this market: a per group $R^2$ of {h6_r2} is detected in {h6_p6} of simulations | strong at that size |",
    "limitations": "Synthetic markets are cleaner than CRSP: Gaussian factors and noise, no volatility clustering, no jumps, a fixed "
                   "universe. The recovery and VR checks use one market each, without repetition; the power at CRSP size was "
                   "computed on the true residual only, and through the pipeline only on a smaller market with 10 simulations per "
                   "level.",
    "who": "The synthetic market, the pipeline and all checks are Claude's; the power check and the operating conditions design "
           "were your ideas.",
    "status": "**New.** It supports the size bounds in `STOP_REPORT_2.md` §1; nothing in narrative.md changes.",
    "appendix": "display(pd.read_csv(ef.NAR / 'e0_recovery.csv').round(3))\ndisplay(pd.read_csv(ef.NAR / 'e0_vr.csv').round(3))",
}

# ── where each notebook sits in the project, and the reading order ───────────
READING_ORDER = ["E0", "E7", "E1", "E4", "E3", "E2", "E5", "E6"]

CONTEXT = {
    "E0": "Written last (30 November 2026), but read first: it checks the tools that the other notebooks rely on. The synthetic "
          "market was built in November 2026 for the tests and the story notebooks, and since then it has been the known truth "
          "behind the power checks (E2), the trend mechanisms (E4), the residualization checks (E3) and the planted group effect "
          "(E6). The working belief was that the PCA residual is close to the true residual and that the sign flip null removes "
          "exactly the reversion; neither had been shown in one place. This notebook shows both, and how much planted reversion "
          "the test can see. What came next: with the tools checked, the real data in the order the project met it, starting "
          "with your pairs (E7).",
    "E7": "The project started in 2025 with a cointegration engine on Yahoo Finance pairs (Engle Granger, error correction, Kalman "
          "hedge ratios), followed by time varying OU with GARCH and, in April and May 2026, regime switching models. In the same "
          "April you built an ML layer on 16 pairs that reached AUCs of about 0.6 to 0.7 for the next day's direction, and your "
          "level HMM beat a single regime model on its three pairs, with a much sharper CRPS. The conclusion at the time "
          "(narrative.md §10) was that in every model family the fit did not hold consistently. This notebook checks the three "
          "steps against simple baselines, with a clean rerun of the HMM in November 2026. What came next: instead of a model "
          "that absorbs bad data, a filter that selects the windows where OU fits, the CNN of your proof of concept (E1).",
    "E1": "The proof of concept was built from 13 to 27 May 2026, after the regime models (E7), for your thesis application: a CNN "
          "that recognises 126 day windows on which a one step OU forecast beats the random walk, as a first stability filter. "
          "On its own numbers it worked: an AUC of 0.987 against 0.916 for a logistic baseline "
          "(`results/narrative/route/poc_summary.md`). You later concluded that it predicted the in-window fit, but that a good "
          "fit did not carry beyond the window (narrative.md §5); that rested on a check run in October 2026 on other data (the "
          "v0 work on 95 stocks), not on the PoC's own windows. The PoC was stage one of a staged plan: first detect windows "
          "where OU fits, then move to a target on a future horizon (your design notes: \"evaluate predictive adequacy, not "
          "in-sample fit\"). The in-window result alone does not support that plan, because the label is an exact function of "
          "the window and a plain AR(1) fit computes it; and \"out of sample failed\" rested only on a correlation between the "
          "in-window score and the gain afterwards. This notebook runs that check on the PoC's own windows, with nulls and a "
          "positive control, and closes the gap by training the CNN on the out-of-sample target itself (the last section, "
          "30 November 2026). What came next: the question whether the input to any such filter has a stable meaning at all, "
          "first through detrending (E4).",
    "E4": "Detrending came up at the end of the proof of concept (May 2026): your OU validity checks found a time trend in most "
          "windows, so the fit became $Y_t = a + c\\,t + \\phi\\,Y_{t-1}$, and you concluded that with a residualization and a "
          "trend stacked on top of each other, the features could not keep a coherent meaning (narrative.md §1 layer 2, §8). No "
          "share of trending windows against a noise benchmark was computed then, and the CRSP pipeline of October and November "
          "2026 fitted no trend at all. This notebook (the checks T0 to T6 and Q5, 28 and 29 November 2026) asks whether "
          "detrending was needed on each dataset and how much it moves the results. What came next: the detrended fit became the "
          "main fit for every CRSP rerun (E2, E5, E6), and the first layer, the residualization, was examined next (E3).",
    "E3": "After the proof of concept the project moved to CRSP daily data: a first judge on 95 stocks in October 2026, then the "
          "point in time universe of the largest US stocks in November 2026. You tried many residualizations automatically, "
          "hoping a mathematical rule would give step 0 (separating a stock's own move from what the market explains) a consistent "
          "effect; none did, and $k = 18$ stayed a working choice from the Marchenko Pastur noise edge (narrative.md notes, 28 "
          "November). At the time this was an argument, \"obstacle 1, layer 1\" in narrative.md §1: no residualization has a "
          "ground truth. This notebook tests it (R0 to R3, November 2026): do 16 residualizations agree per stock, and does any rule "
          "pick $k$? What came next: since no residualization is right, the per stock test against the null (E2) was run under "
          "several of them.",
    "E2": "With CRSP residuals in place (November 2026), the core question was whether per stock OU skill differs from luck. The "
          "first version (`environment/e8_skill_diagnostics.py`, without detrending) found pooled OU skill of −0.07 to −0.17 in "
          "every period, equal to the sign flip null; that became \"obstacle 2\" in narrative.md §1: per stock, OU performance "
          "behaved the same as luck. This notebook reruns it with the detrended fit, over a grid of windows and horizons, with "
          "other nulls and with power checks (your questions Q4, Q6 and Q7 of 28 and 29 November 2026). What came next: since no stock was reliably OU-like, the question moved "
          "to whether a spread's own conditions warn when OU stops working (E5).",
    "E5": "The operating conditions idea is yours (narrative.md notes, 28 November 2026): a local OU approximation might stay "
          "usable while the spread's own conditions (volume, volatility, liquidity, correlation with the market) stay near where "
          "they were, like a linearization around an operating point. A first version in `environment/` (November 2026, without "
          "detrending) gave a log loss gain of 1.2% on real data against 0.7% on the null, overlapping intervals: no difference "
          "from the null, which narrative.md §1 states as a hypothesis tested once. This notebook reruns it with the detrended "
          "fit. What came next: the last way out, that an effect exists but differs between groups and cancels when pooled (E6).",
    "E6": "Heterogeneity was the turning point of your path: you found the scenarios too varied to cluster into a group similar "
          "enough to train on (narrative.md §1, \"My path\"); its earliest form is the Bayesian GMM reliability attempt of "
          "November 2025. After E5 found nothing pooled, the open question was whether group effects cancel when pooled. This "
          "notebook runs a test designed and approved before the run (29 November 2026, H1 to H6) on CRSP and on your pairs. What "
          "came next: this is the last check; the conclusions are collected in `narrative/STOP_REPORT_2.md` §7 and "
          "`narrative/narrative_draft_v2.md`.",
}

for _nb, _text in CONTEXT.items():
    NOTEBOOKS[_nb].setdefault("context", _text)     # a notebook's own longer context wins (E0)
for _a, _b in zip(READING_ORDER, READING_ORDER[1:] + [None]):
    NOTEBOOKS[_a]["next"] = (f"**Next:** [{NOTEBOOKS[_b]['title']}]({NOTEBOOKS[_b]['file']})" if _b else
                             "**End of the series.** The overview is in [README.md](README.md); the conclusions are in "
                             "`narrative/STOP_REPORT_2.md` §7.")
