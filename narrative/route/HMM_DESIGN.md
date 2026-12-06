# The regime model episode as a clean experiment: pre-registered design

*Written on 2026-11-29, before any of the steps below was run. Your code is in `Cointegration-Algorithm/scripts/hmm_level.py` (16 April 2026); it is imported or copied into `narrative/route/`, never changed. Once you approve this file it is frozen; later changes get a dated entry under "Changes after approval".*

**Seen while reading the code for this design (not yet the Step 1 diagnosis):**
* The stored HMM CRPS is negative in at least one fold (EQR/ESS fold 1: $-0.000689$). A CRPS cannot be negative. The mixture formula looks like the cause: it adds the per component CRPS, which already subtracts each component's own spread term, and then subtracts the full spread term again. Step 1 checks this.
* `predict_one_step` uses $\omega + \alpha h + \beta h$ as the next variance, where a GARCH(1,1) forecast uses $\omega + \alpha \varepsilon^2 + \beta h$. This does not change the CRPS question, but it changes the HMM's predictive variance. Handled in Step 2 as a sensitivity (D-H3).
* Of the three original pairs, only EQR/ESS passes the static screen. CPT/MAA and COP/DVN do not.

## Decisions for you

| # | Decision | Options | My proposal |
|---|---|---|---|
| D-H1 | Walk-forward step | 21 days, as in your message; 63 days, as in `hmm_level.py` (`STEP_SIZE = 63`) | 21 days for the clean rerun (more folds, closer to the pairs ML layer). 63 days on the three original pairs only, to connect to the original numbers. |
| D-H2 | Local mean window for the local mean baseline | 21, 63 or 126 days | 63 days, fixed now |
| D-H3 | The HMM's predictive variance | as coded ($\alpha h$); corrected ($\alpha \varepsilon^2$) | As coded for the main comparison, since that is the model that was run. The corrected version is reported next to it. |

## Step 1: diagnose the original run (no rerun)

1. **Hedge ratios** for EQR/ESS, CPT/MAA, COP/DVN:
   * the screen's stored estimate (`data/parquets/coint_flags.csv`, column `beta`, full period);
   * Engle Granger (OLS of $\log a$ on $\log b$ with a constant) on the full period and on rolling 504 day windows, every 21 days.

   Reported per pair: the full period $\hat\beta$ and the median, 10th and 90th percentile of the rolling $\hat\beta$.
2. **Level following.** From `results/hmm_level_<PAIR>_20260416_2149.csv`: per fold, the OU states' unconditional means (`ucm_0`, `ucm_2`, on the centered scale). They are compared with that fold's training window mean and drift (the least squares slope of the spread over the training window), recomputed from the same DuckDB table and the same fold dates.
   * Reported: the correlations between `ucm_s`, the change in the training mean from fold to fold, and the drift, per pair.
   * One figure per pair. It shows only per fold aggregates (504 day means and slopes), no prices or daily spread values.
3. **CRPS.**
   * The mixture CRPS of `hmm_level.py` against a Monte Carlo CRPS ($10^6$ draws) on known mixtures, and on the stored folds' predictive distributions where they can be rebuilt.
   * If it is a bug: a corrected function, the closed form
     $$\text{CRPS} = \sum_k w_k\, E|X_k - y| - \tfrac12 \sum_{j,k} w_j w_k\, E|X_j - X_k|,$$
     with a test against the Monte Carlo value.
   * The single regime baselines use the Gaussian CRPS, which is correct as written; the test checks that too.

## Step 2: rerun under a clean design

* **Pairs:** the 45 pairs with `coint_pass = True` in `coint_flags.csv`, from their DuckDB tables (`source_table`). The fixed list is written to `results/narrative/route/hmm_pairs.csv` before the run.
* **Spread variants:**
  * (a) hedge ratio 1: $u_t = \log a_t - \log b_t$, as originally;
  * (b) Engle Granger on each training window: $u_t = \log a_t - \hat\alpha - \hat\beta \log b_t$, with $\hat\alpha, \hat\beta$ from OLS on the 504 training days, applied unchanged to the test days.
* **Walk-forward:** 504 training days, a step per D-H1, one step ahead forecasts on every test day. Centering by the training mean, as in `hmm_level.py`.
* **Models** (all fitted on the training window only, on the same centered series):
  1. **HMM:** the 3-state level HMM, `fit_hmm` and `predict_one_step` of `hmm_level.py`, with the same settings (`N_RESTARTS = 1`, `MAX_ITER = 20`).
  2. **AR(1)+GARCH:** `baseline_ar1_garch` of `hmm_level.py`.
  3. **AR(1)+GARCH with a linear trend:** $u_t = a + c\,t + \phi\,u_{t-1} + \varepsilon_t$, the joint form (D1 (a)). The trend continues into the test window, and the one step forecast is the fitted equation. That form stays finite as $\phi \to 1$, unlike the line's level $c / (1 - \phi)$. GARCH(1,1) on $\varepsilon$, with your `fit_garch`.
  4. **AR(1)+GARCH on a local mean:** $x_t = u_t - m_t$, with $m_t$ the mean of $u$ over the 63 days before $t$ (D-H2), so causal. AR(1)+GARCH on $x$; the forecast of $u_{t+1}$ is $m_{t+1}$ plus the forecast of $x_{t+1}$.
  5. **Random walk + GARCH:** `baseline_rw_garch`.
* **Metrics, per test day:** the log score, and the corrected CRPS (Step 1). For the Gaussian baselines the CRPS is the closed form, also used originally.
* **Per pair, per variant, HMM against each baseline:**
  * the lift is the mean over all test days of $\text{LS}_{HMM} - \text{LS}_{base}$ (higher is better for the HMM), and of $\text{CRPS}_{base} - \text{CRPS}_{HMM}$;
  * a Diebold Mariano test: the mean daily difference over its Newey West standard error, with the lag $\lfloor 4 (n/100)^{2/9} \rfloor$, against a normal reference, two sided.
* **Correction across pairs:** Benjamini Hochberg at $q = 0.10$ over the 45 pairs, separately for each variant, baseline and metric. The share of pairs where the HMM is significantly better gets a Wilson 90% interval. The distribution of lifts is reported as quantiles over pairs, with a bootstrap over pairs for the median.
* **Run time:** at 21 day steps, about 200 folds per pair, so about 18,000 HMM fits for 45 pairs and two variants. At about 6 s per fit that is roughly 30 CPU hours, run unattended in 12 processes (about 3 hours).

## What counts as "robust"

The HMM's gain is called **robust** only if all three hold, separately for the log score and the CRPS:
1. In **both** spread variants, the median lift over pairs against **each** of the three AR(1) baselines (plain, trend, local mean) is positive, with a 90% interval that excludes zero.
2. In both variants, the HMM is significantly better (BH $q = 0.10$) than the **best** of those three baselines, chosen per pair by the mean score over the folds of the first half of that pair's sample, in at least one third of the pairs.
3. No single sector supplies more than half of those significant pairs.

**Drift following** is the reading if the median lift over the plain AR(1)+GARCH is positive (interval excluding zero), but against the trend or the local mean baseline it falls below half that size, with an interval that includes zero. **Inconclusive** is anything between.

## Step 3: report

`narrative/route/HMM_EPISODE.md`:
* the Step 1 findings;
* per variant, the shares and lift distributions;
* the key comparison against the trend and local mean baselines;
* whether the result holds with the estimated hedge ratio and across pairs;
* the section "What this rules out, and what it leaves open";
* one paragraph on what this says about why the regime model route was dropped.

Aggregates only: per pair numbers (lifts, test statistics), per fold aggregates in the Step 1 figures, no prices.

## Changes after approval

* 2026-11-29: approved by you ("run the queued work and the HMM rerun"), with the proposed decisions: D-H1 a 21 day step for the clean rerun, plus a 63 day step on the three original pairs; D-H2 a 63 day local mean; D-H3 the HMM variance as coded for the main comparison, the corrected version next to it. Frozen from here.
* 2026-11-29, before any Step 2 result: robust criterion 3 (no sector supplies more than half the significant pairs) cannot be evaluated, because the 45 screened pairs carry no sector field. It is reported as not evaluable; criteria 1 and 2 are unchanged.
* 2026-11-29, before any Step 2 result: the best AR(1) baseline per pair is chosen on the first half of that pair's folds and the comparison with it is evaluated on the second half only, so the choice does not use the days it is scored on.
* 2026-11-29, your answers to Q3, before any Step 2 result (the 21 day run started earlier was stopped before any task finished, and its partial state is discarded):
  * **D-H1.** The main design uses the step `hmm_level.py` actually ran with, **63 days**, on all 45 pairs and both spread variants, so Step 2 on the three original pairs replicates the original setup. A 21 day step is a secondary check on the three original pairs only, both variants (on all 45 pairs it would triple the run time for a secondary result).
  * **D-H2, local mean window: 63 days.** Reason: it equals the walk-forward step, so the local mean moves at the same pace as the refits. It is a quarter of a year, long enough that the mean is not just the last few days (which would turn the baseline into a near random walk) and short enough to follow a level that drifts within the 504 day training window, which is exactly what the "drift following" question needs.
  * **D-H3, the predictive variance.** The HMM's one step predictive distribution is a mixture of the states' Gaussians, so its variance follows the law of total variance by construction, $\text{Var} = \sum_s w_s (\sigma_s^2 + m_s^2) - (\sum_s w_s m_s)^2$, given the per state variances $\sigma_s^2$. The original deviates in the per state variance: `predict_one_step` uses $\omega + (\alpha + \beta) h$, a forecast two steps ahead, where the one step variance after `update_garch_one_step` is $h$ itself. Both are reported: "as coded" (the model that was run) and "corrected" (one step variances; the mixture then follows the law of total variance with the correct component variances). The main comparison uses "as coded", because that is the model being judged; the corrected version shows whether the verdict depends on it.

## Rerun 3: split sample, after the look-ahead finding

*Written on 30 November 2026, on your instructions of the same day, before the clean screen or any model in this rerun was run. Reason: the 44 pairs of Step 2 were chosen by a screen that used every test day (E7, part C), and the 295 candidates themselves came from a full period search (below).*

**R3-1. Candidates.** The 295 pair tables were made from `go_signals_summary.txt` (5 November 2025), written by `starting_dates_checker` in `Cointegration-Algorithm/models/hmm_datatset_builder.py`. That function kept a pair of tickers from the same industry dataset if, at any checked date from 2006 to 2024, their monthly correlation was at least 0.75 and the ADF and KPSS tests on their OLS residual passed in at least two of five windows (12 to 20 months). The list therefore used the whole period, test years included. Rerun 3 goes back to the list before it: **every pair of tickers within each of the 22 industry datasets** in `preprocessed_datasets` (its `tickers` column), alphabetical and without duplicates. Pairs that were added by hand outside an industry dataset (for example MCD/YUM, GOOG/GOOGL) are not candidates. Limitation: the tickers in each industry dataset were themselves chosen by hand in 2025 (well known names that still trade), which this rerun cannot undo.

**R3-2. Data.** Each leg from its own table `<ticker>_daily`, column `Close_<TICKER>` (the source of the pair tables, which equal its log to within $3 \cdot 10^{-7}$), log taken, the two legs joined on common dates.

**R3-3. Eligibility** (needed because the industry datasets start at different dates): at least 504 common days in 2006-01-01 to 2014-12-31 (the screen period), and at least 504 + 63 common days from 2015-01-01 on (one training window and one test fold).

**R3-4. The screen**, on 2006-01-01 to 2014-12-31 only, with the functions of `scripts/cointegration_screen.py` loaded unchanged (by parsing the file): Engle Granger in both directions at 5%, the Johansen trace test at 5%, the half life from an AR(1) on the spread below 252 days, where the spread is $\log a - \alpha - \beta \log b$ with $\alpha, \beta$ from an OLS of $\log a$ on $[1, \log b]$ over the screen period (as `build_parquets.py` does). A pair passes if (Engle Granger or Johansen) and the half life passes. The simplified PANIC test is reported, not used, as in the original. Nothing about the screen is tuned after its result.

**R3-5. Drops**, in this order, all evaluated on the screen period only:
1. a screen hedge ratio $|\beta| < 0.3$;
2. a leg with more than 5% of days on which its close did not change;
3. a leg with a data error: (E1) a daily move $|\Delta \log p| > 0.4$ that is less than half reversed within 5 days, on a day when the median absolute move of the other tickers in its industry dataset is below 0.05 (an idiosyncratic permanent jump, as from an unadjusted split); or (E2) a move $|\Delta \log p| > 0.25$ that is more than half reversed the next day, on such a quiet day (a bad tick);
4. **NGD:** every pair with NGD is excluded, whatever the rules above find, because of the +0.70, −0.48 move of 19 and 22 September 2008; excluding days instead would break the continuous series the screen and the models need.

Moves of this kind in the test period (2015 onward) are listed in the report but do not drop pairs, so the selection uses no test data.

**R3-6. Models and folds.** Data from 2015-01-01 on only. Walk-forward as in Step 2: train on 504 days, score each of the next 63 days one day ahead, step 63; each fold centred by its training mean (`fold_scores` in `hmm_lib.py`). Models: the HMM as coded and with the corrected variance; AR(1)+GARCH; AR(1)+GARCH with a linear trend; AR(1)+GARCH around a 63 day local mean; random walk + GARCH; the best AR baseline per pair (chosen on the first half of the folds, scored on the second); and, new, **AR(1)+GARCH with Student t errors**: the AR(1) as in AR(1)+GARCH, then GARCH(1,1) with standardized Student t innovations whose degrees of freedom $\nu \in (2.1, 100)$ are estimated with $\omega, \alpha, \beta$ by maximum likelihood on each training fold (three seeded restarts); its forecast is a Student t with that $\nu$ and variance $h_t$, scored by its log density and its closed form CRPS.

**R3-7. Spread variants.** (a) hedge ratio 1, $\log a - \log b$; (b) $\log a - \alpha - \beta \log b$ with $\alpha, \beta$ from the screen period OLS of R3-4, fixed for the whole test period. This replaces Step 2's per fold Engle Granger estimate, so that no parameter of the spread uses a test year.

**R3-8. Tests.** Per pair, model and metric (log score and CRPS): Diebold Mariano with a Newey West standard error on the daily score differences; Benjamini Hochberg at 10% across the pairs, per variant, baseline and metric; shares with 90% Wilson intervals.

**R3-9. Decision rule** (your rule). A pair *counts* if the HMM (as coded) is significantly better in log score, after BH, than both AR(1)+GARCH and the Student t AR(1)+GARCH. **The log score claim survives in a variant if at least half of the pairs count.** It survives overall if it survives in both variants; it is *mixed* if it survives in one; otherwise it does not survive. CRPS, the corrected variance and the other baselines are reported without a rule.

**R3-10. Too thin.** If fewer than 15 pairs remain after R3-4 and R3-5, the result is reported as too thin to conclude, and the screen is not changed to get more.

*Change to Rerun 3, 30 November 2026, after the screen's first run and before any model of this rerun: the per ticker tables hold rows with a close of 0 on US market holidays from 2018 on (41 to 56 per ticker); their log is minus infinity. They are dropped (R3-2). The screen period (2006 to 2014) has none, so the screen result does not change; the test period data does.*

## Rerun CRSP: the HMM on CRSP residual spreads

*Recorded on 1 December 2026, on Thies's instructions of that night, before any model of this rerun was fitted. The only computations before it: none on these stocks (the CNN's prechecks used other data). Code: `narrative/route/hmm_crsp.py`. Results: `notebooks/03_hmm.ipynb`, section 12.*

**RC-1. Data.**
* **The spreads:** the CRSP residuals of the main pipeline (point in time top 25% universe, delisted stocks included, two stage rolling PCA with $k = 18$), cumulated within a stretch of consecutive days in the universe: $Y_t = \sum_{s \le t} \Delta Y_s$.
* **The stocks:** 30 of the CNN's test stocks (the seed 42 split by PERMNO of `narrative/cnn_crsp/DESIGN.md`), drawn at random with seed 42 among the test stocks that have a stretch of at least 756 days on or after 2015-01-01. Per stock, its longest such stretch from 2015-01-01 is used.

**RC-2. Walk forward:** Rerun 3's, with 504 training days and 63 test days per fold, stepping by 63. The first test day is the first one on or after 2017-01-01 with 504 training days before it in the stretch. A last fold with fewer than 3 test days is skipped. Each fold's spread is centred on its training mean.

**RC-3. Candidates per fold**, fitted on the training days only. All have zero intercept: one equilibrium, and the states differ only in $\phi$ and variance. All have Gaussian errors and GARCH(1,1) variance.
* **(A)** $K = 1$: AR(1)+GARCH.
* **(B)** $K = 2$: state specific $\phi$ and **one shared GARCH**, implemented as one set of GARCH parameters tied across states. Each state's recursion runs on its own residual (Haas, Mittnik and Paolella 2004, with tied parameters), so the filter stays exact.
* **(C)** $K = 3$: two OU states and one random walk state ($\phi = 1$), GARCH per state.

**RC-4. Estimation.**
* EM with 5 restarts and at most 100 iterations; convergence when the log likelihood changes by less than $10^{-3}$ (Rerun 3's tolerance).
* $\phi$ clipped to $[10^{-4}, 0.9999]$.
* **Bounds:** "$a \le 0.9$, $b \le 0.999$" is read as the GARCH parameters, $\alpha \le 0.9$ and $\beta \le 0.999$, with $\alpha + \beta < 1$ (Rerun 3 had 0.45 and 0.9499).
* **Starting values:**
  * transition rows from a Dirichlet with base 0.5 and 5 added on the diagonal;
  * OU $\phi$ uniform on $[0.85, 0.97]$, sorted;
  * GARCH $\alpha \sim U(0.03, 0.10)$, $\beta \sim U(0.80, 0.86)$, $\omega$ to match the variance of the moves.
* The initial state distribution is estimated.
* OU states are labelled by $\phi$ (ascending), the random walk state last.

**RC-5. Choice and forecast.**
* **Choice:** by BIC, $-2\log L + k \ln n$, with $k$ = 4 (A), 8 (B: 2 $\phi$, 3 GARCH, 2 transition, 1 initial), 19 (C: 2 $\phi$, 9 GARCH, 6 transition, 2 initial).
* **Forecast:** the chosen model forecasts the fold's test days one step ahead. The weights are the filtered state probabilities times the transition matrix. Each state's mean is $\phi_s Y_{t-1}$, and its variance is the corrected one step variance, the state's GARCH variance for day $t$ from day $t-1$'s residual. The filter is updated with each observed day.

**RC-6. Baselines (fixed, Rerun 3's functions):**
* Gaussian AR(1)+GARCH (`hmm_lib.ar1_garch_days`);
* Student t AR(1)+GARCH with $\nu$ per fold (`run_hmm_step3.ar1_tgarch_days`);
* random walk + GARCH (`hmm_lib.rw_garch_days`);
* AR(1)+GARCH around a 63 day local mean (`hmm_lib.local_mean_garch_days`).

**RC-7. Scores and tests:** the log score and the CRPS per test day. Diebold Mariano per stock (Newey West, as `hmm_lib.dm_test`), then Benjamini Hochberg at 10% across stocks; "better" means rejected with the selected model ahead.

**RC-8. Decision rule:** a stock counts if the selected model beats both the Gaussian and the Student t AR(1)+GARCH in log score after BH. The claim (regimes add predictive value on CRSP residual spreads) survives if at least half of the stocks count.

**RC-9. Also reported:**
* how often A, B and C are chosen;
* whether the high variance state has a lower $\phi$ in the chosen B and C fits. The high variance state is the one with the largest mean GARCH variance over the training days, weighted by its state probabilities; in C it may be the random walk state, which is reported too;
* results on the folds with $K \ge 2$ only;
* CRPS against the random walk + GARCH;
* fit quality: convergence of the best restart, restarts converged, parameters at a bound, unused states (mean state probability below 2%). If more than 20% of folds fail to converge, that is said plainly.

**RC-10. Licence.** Daily scores, fits and the per stock tests stay in `outputs/narrative/hmm_crsp/` (private). Only aggregates (counts and shares across stocks) go to `results/narrative/route/hmm_crsp_*.csv`.

## Rerun CRSP 2 (proposed 2 December 2026; not run, waiting for Thies's decision)

*Written before any computation for it. Purpose: answer the estimation critique of the HMM notebook (EM not converged, parameters on bounds, Gaussian errors inside the states). Everything not listed here is as in Rerun CRSP (RC-1 to RC-10): the same 30 stocks, folds, candidates A, B and C, BIC choice, baselines, scores and tests.*

**RC2-1. Changes.**
* **Errors inside the states:** Student t with the state's GARCH variance (standardized, so the variance is unchanged), one $\nu_s \in (2.1, 100)$ per state, estimated in the M-step. The Student t AR(1)+GARCH baseline stays as it is. With heavy tails inside every state, the HMM can only beat that baseline through its regime structure.
* **EM:** at most 200 iterations (RC: 100); 5 restarts, as in RC (10 if the timing test below allows it); tolerance $10^{-3}$ as before.
* **Bounds:** the GARCH bounds of RC ($\alpha \le 0.9$, $\beta \le 0.999$, $\alpha + \beta < 1$) are already looser than the pair runs'. New: per fold, record which parameter sits on a bound ($\phi$, $\alpha$, $\beta$ or $\nu$), so that "on a bound" can be read.
* **BIC:** $k$ grows by one $\nu$ per state (A 5, B 10, C 22).
* **Code:** a Student t emission and the $\nu$ M-step in `hmm_crsp.py`, tested first on simulated data with known $\nu$ (recovery within 20% at 2,000 days).

**RC2-2. Decision rule (fixed here).**
1. **The claim changes** only if at least 15 of the 30 stocks count under RC-8 (the chosen model beats both the Gaussian and the Student t AR(1)+GARCH in log score, Diebold Mariano per stock, Benjamini Hochberg at 10%). Then regimes add predictive value beyond heavy tails on CRSP residual spreads; the README and the notebooks are not changed before Thies has seen the result.
2. **1 to 14 stocks count:** the claim still does not survive. Reported as "with Student t states the regime model beats the Student t baseline on $n$ of 30 stocks", next to the current 0.
3. **0 stocks count:** the current reading, heavy tails and not regimes, holds for this better estimated HMM.
4. **Estimation answered or not:** the critique counts as answered only if the best restart converges in at least 80% of folds for B and for C. Otherwise the result, whatever it shows, is reported as still limited by estimation, with the convergence shares.

**RC2-3. Also reported:** the state contrast of `hmm_crsp_contrast.py` (variance ratio, use of the high variance state, $\phi$ of the main state), now with $\nu$ per state; fit quality as in RC-9, with the bound broken down by parameter.

**RC2-4. Runtime estimate.** Rerun CRSP took about 11,000 s for the 30 stocks (6,450 s for 19 stocks, then 4,588 s for 11), about 370 s per stock, one process. Expected factors: the 200 iteration cap about 1.25 (it binds only where the 100 cap bound: 36% of C fits, 17% of B), Student t emissions 1.5 to 2 (the $\nu$ step per state per iteration). With 5 restarts: about 700 to 900 s per stock, **6 to 8 hours for 30 stocks**, or 2 to 3 hours for a random 10 of them. With 10 restarts, double. A timing test on one stock (about 15 minutes) comes first and replaces this estimate. One process at a time, as for every run.

**RC2-5. Licence:** as RC-10.
