# Final narrative: the master plan for the public version

*Draft by Claude, 30 November 2026, for Thies to go through in chat. It is the single source for the README and the three presentation notebooks. Written in my (Thies's) voice. Sentences Claude was unsure I would say carry `<!-- check -->`. Nothing here is a new result: every number comes from a results file or an executed notebook, named next to it. "Source" paths are relative to `residual-reversion/`.*

---

# Part A. The story

## A0. TL;DR (proposal, revised in chat on 30 November after an outside critique)

*Order: question, method in one plain line, finding, what the null result does and does not rule out, then the context. Numbers as in A2.*

Avellaneda and Lee (2010) model each stock's cumulative residual, after removing what stocks share (PCA factors or sector ETFs), as a mean reverting Ornstein Uhlenbeck (OU) process and trade its deviations. I tested the assumption underneath: **does a stock's residual spread revert in a way you can forecast?** On daily US large caps (CRSP, 1999 to 2025), OU forecasts did no better than on the same series with the sign of every daily move flipped at random, which keeps the size and timing of the moves (so the volatility) but destroys any reversion. That held across several residualization methods, window lengths and horizons. A CNN trained to predict when OU beats a random walk, and a hidden Markov model on CRSP residual spreads (and before that on stock pair spreads), failed the same kind of comparison: the CNN, for example, looked excellent (AUC 0.99) until its label turned out to be a function of its own input, and trained on the right target it did better on the flipped series than on real ones. On synthetic markets the OU test finds a constant OU share of about 0.3 in a fifth of stocks 80% of the time (about 0.5 through the PCA pipeline); against reversion that switches on only in stressed periods it reaches 80% on the true residual only when that reversion is strong there (an OU share of 0.8 in stress), and through the PCA pipeline not at all up to that strength. That is exactly what Nagel (2012) finds for short term reversal, which he explains as pay for providing liquidity that rises with the VIX, and it fits these results better than a stable per stock spread. <!-- check: one sentence too long for a TL;DR? -->

## A1. The question

Stat arb rests on spreads that revert: take out what stocks share, and what is left should spring back. The reference construction is Avellaneda and Lee (2010): regress each stock's returns on PCA factors or sector ETFs, cumulate the residual into a spread, fit an OU process to it on a rolling window, and trade its standardized distance from equilibrium (the s-score). Their PCA strategies earned a Sharpe ratio of 1.44 after costs over 1997 to 2007, but only 0.9 in 2003 to 2007. Two other papers frame what follows. Blitz, Huij, Lansdorp and Verbeek (2013, "Short-term residual reversal", *Journal of Financial Markets* 16(3)) residualize stock returns against the Fama-French factors and find that a cross sectional reversal strategy on those residuals (buy the recent residual losers, sell the winners) earns about twice the risk adjusted return of conventional reversal, net of costs, even in large caps after 1990. Guijarro-Ordonez, Pelger and Zanotti ("Deep Learning Statistical Arbitrage", arXiv 2106.04028) feed windows of cumulative factor model residuals to a convolutional transformer trained for a trading objective across the cross section, and report high out-of-sample Sharpe ratios. Both are cross sectional: they rank stocks against each other. This project asks a narrower question, the one per stock OU modelling needs: does one stock's residual spread revert in a way you can forecast? A null answer to that is consistent with their positive answers. This project tests the assumption underneath Avellaneda and Lee's construction. I wanted to know **when we can expect that mean reversion in US equity residual spreads, and whether machine learning can tell in advance**. The plan was an arrow: residualize returns, build a spread, fit a local OU model, turn it into a signal, and put an ML layer on top that says when the OU picture can be trusted.

## A2. The answer, with sizes

On daily data, it can't, within the setups I tested:

* **Per stock OU forecasts on CRSP residuals** did not beat a surrogate null (the same residual series with the sign of every daily move flipped at random: volatility kept, reversion destroyed), at any window or horizon tried (60 to 252 day windows, 5 to 21 days ahead). At short windows the gap is about zero (real minus null skill −0.003 at 60 days and 5 days ahead); at long windows real data is worse (−0.051 at 252 days and 21 days ahead, detrended; −0.021 without). *Scope:* daily CRSP, the point in time top 25% of US common stocks, delisted stocks included, 1999 to 2025, two stage rolling PCA residuals with $k = 18$. *Source:* `results/narrative/q6_null_grid.csv`, E2.
* **That "nothing" has a size.** At CRSP size, a constant OU share of about 0.3 in a fifth of stocks is detected 80% of the time on the true residual, about 0.5 through the PCA pipeline. Reversion that comes in episodes is nearly invisible (10% at 0.6). *Scope:* synthetic markets of CRSP size, with a **constant** OU share and Gaussian noise without volatility clustering. **Switching reversion**, the alternative Nagel's results point to (an OU share on only in stressed periods, 15% of days, with GARCH variance): detected at least 80% of the time on the true residual only from an OU share of 0.8 in stress, and through the PCA pipeline at no level up to 0.8, so switching reversion of that size would likely have been missed on CRSP (A6; *source:* `results/narrative/power_regime/summary.csv`, `narrative/power_regime/REPORT.md`). *Source:* `results/narrative/power_curve.csv`, `power_pca.csv`, E0. This size bound holds for the CRSP OU test (E2) and the group test (E6), not for the CNN or the HMM, which have no power check of their own. <!-- check -->
* **A CNN** trained to say, from the first 106 days of a window, whether OU beats a random walk on the next 20, ranks that outcome better on the null than on real data: rank correlation 0.216 real against 0.363 null, difference −0.146 (90% bootstrap interval resampling the 75 test months: −0.195 to −0.100). *Scope:* 381 Fama-French portfolio indices (not residualized) and 116 stocks residualized against the Fama-French five factors (Yahoo prices), 126 day windows, 14,508 test windows from 2020; on the residual spread stocks alone, 0.197 real against 0.338 null. *Source:* `results/narrative/cnn_oos/metrics.csv`, `differences.csv`, E1.
* **A hidden Markov model (HMM)** on CRSP residual spreads, with BIC choosing per fold among one regime, two OU states, and two OU states plus a random walk state, has a significantly better predictive density (log score, Benjamini Hochberg at 10%) than a Gaussian single regime model in 20 of 30 stocks and than a single regime model with Student t errors in none (0%, interval up to 8%; significantly worse in 8). Heavy tails, not regimes. *Scope:* 30 randomly drawn stocks of the CNN's test set, $k = 18$ PCA residuals, walk-forward with 504 training and 63 test days, tested from 2017; the most often chosen model failed to converge in 37% of folds. *Source:* `results/narrative/route/hmm_crsp_rule.csv`, `hmm_crsp_summary.csv`, `narrative/route/HMM_CRSP.md`. **The second construction**, stock pair spreads (Yahoo prices), gives the same: better than the Gaussian model in 52% of 42 pairs, never better than the Student t model (0%, interval up to 6%). *Scope:* 42 pairs screened on 2006 to 2014 within hand chosen industry datasets, tested 2017 to 2024. *Source:* `notebooks/hmm_procedure/hmm_procedure.ipynb` cell 23 (Rerun 3's stored scores, spread b), `results/narrative/route/hmm3_summary.csv`.
* **Every apparent success on the way dissolved under a stricter test** (A3).

So the honest one line answer: per stock, per spread, the reversion I could measure is not distinguishable from noise with the same volatility and tails; what reversion does exist looks short, time varying and common to all stocks, as cross sectional short term reversal is in the literature (A5).

## A3. The route, as it happened

Dates from the file history (`01_research_direction/code_review.md`, F10).

1. **Cointegration (April to October 2025).** My cointegration engine (Engle Granger, ECM, Kalman hedge ratio) on Yahoo pairs. It rarely held: 45 of 295 candidate pairs pass a full sample screen, and in rolling two year windows a pair was cointegrated at most 25% of the time, with drifting hedge ratios. *Scope:* within industry pairs, Yahoo, 2006 to 2024. *Source:* `results/narrative/route/coint_screen_counts.csv`, `coint_summary.csv`, E7.
2. **A spread engine and regimes (November 2025).** A 5 layer Kalman, ECM and GARCH spread engine, an HSMM, a Bayesian GMM for "spread reliability", a hyperparameter sweep. Kept in the cointegration repo; not part of the public story (Part C, gaps).
3. **The pairs ML layer (April 2026).** LightGBM on 16 pairs, walk-forward, predicting the next day's spread direction: AUC 0.65. A stricter look: 78% of that target was the drift of the rolling hedge ratio, and "tomorrow moves like today" scored 0.67. On the tradable return the edge was about that of a one day reversal (AUC 0.54). <!-- check --> *Source:* `results/narrative/pairs_reversal_check.csv`, E7. **Dissolved:** the layer learned the hedge ratio, not reversion.
4. **Regime models (April to May 2026, rerun November 2026).** My level HMM (two OU states and a random walk state) first looked better than one regime on a few pairs. The clean rerun, with pairs chosen without look-ahead (Rerun 3, 30 November), and the rerun on CRSP residual spreads (1 December) gave the result in A2. **Dissolved:** the advantage was heavy tails; a Student t AR(1)+GARCH matches or beats it in every pair and every CRSP stock. The earlier "sharper CRPS" was a computing error. *Source:* `narrative/route/HMM_EPISODE.md`, `narrative/route/HMM_CRSP.md`, E7, `hmm_procedure`.
5. **The CNN study (from May 2026), in three increasingly strict tests.** The question: can a CNN tell, from a window of a series, whether a one step OU forecast will beat a random walk? It is a regressor (it predicts how much better OU does), first meant as a filter that would select windows for a later ML layer, never used to select trades. *Source:* E1, `narrative/cnn_oos/REPORT.md`.
   * *The data, two kinds of series.* (a) **381 Fama-French sorted portfolios** (Ken French's library, 1990 to 2026), each turned into a log index of excess returns; they were **not residualized**. They supply most of the windows: 685,610 of 772,085, and 10,540 of the 14,508 out-of-sample test windows. I chose them because their construction is fixed and public, so the input does not depend on a residualization choice, because they give many long series for training, and because the sorts group firms of a similar type (size, value, industry), where I expected similar reversion behaviour that an ML layer could pick up as clusters. (b) **116 stocks residualized against the Fama-French five factors** (Yahoo prices; rolling regression, residual cumulated into a spread, as Avellaneda and Lee do with PCA or ETFs): 86,475 windows, 3,968 test windows. These are the residual spreads the question is about.
   * *What became of the reasons for the portfolios.* Fixing the construction removed one layer of choice and exposed the next: excess return indices carry the equity premium, so they trend, and the OU fit needed detrending, a second arbitrary choice that matters as much as the residualization (E4). The clustering idea was later tested properly on CRSP and found no stable clusters (E6); the CNN study never broke its results down by sort family, so I claim nothing about clusters there. And OU on a portfolio's own index is a different object from a stock's residual spread, so every CNN result below is also reported for the residual spread stocks alone.
   * *In the window:* my `Phase3CNN` predicted whether OU beats a random walk inside the window with AUC 0.987 (logistic baseline 0.916). But that label is an exact function of the window the network sees, and random walks pass it in 26.6% of windows against 25.0% for the portfolios. *Source:* `results/narrative/route/poc_summary.md`, `results/narrative/poc_label_null.csv`.
   * *Beyond the window:* a better in-window score went with a *worse* OU forecast over the next 21 days (mean gain −0.076 in the lowest score decile, −0.174 in the highest), as on the null (−0.218 at the top). *Source:* `results/narrative/poc_q5_deciles.csv`.
   * *Trained on the out-of-sample target:* better than both baselines on real data, but better still on the null (A2). About a third of the real result is in-window trend strength (a strong line, extended, predictably hurts OU); removing it leaves 0.136 against 0.293, still below the null (difference −0.157, −0.202 to −0.110). On the residual spread stocks alone the picture is the same: 0.197 real against 0.338 null (portfolios: 0.223 against 0.372). *Source:* `results/narrative/cnn_oos/trend_partial.csv`, `trend_breakdown.csv`.
   * **Dissolved** at each step.
6. **v0 (October 2026).** An OU "judge" on 95 surviving stocks. A visual check of the fits ended it (survivorship, fits that did not look like OU). Archived in `archive/v0/`.
7. **CRSP, done properly (November 2026).** Full CRSP daily data, a daily point in time universe (top 25% by market cap at the previous close, delisted stocks included), two stage rolling PCA that handles stocks entering and leaving, $k = 18$ from the Marchenko Pastur edge.
   * *Market level first:* reversion is predictable only at market level (a predictability ceiling of $R^2 = 0.25$, 0.05 to 0.35; the stock level ceiling 0.19, −0.08 to 0.32, is not above zero); the best model reached $R^2 = 0.054$ on 2019 to 2025 and a TCN added nothing; a within group 5 day reversal broke even at 8.5 bp per trade in 2000 to 2007 and 2.7 bp in 2020 to 2025. *Source:* `results/ceiling.csv`, `baselines.csv`, `tcn.csv`, `breakeven.csv`, `docs/README_v0.md`.
   * *Then per stock, which is the question:*
     * **No right residualization.** The counting rules' median $k$ is 18 (Marchenko Pastur), 2 (eigengap) or 1 (Ahn Horenstein); defensible methods rank stocks by OU speed with a median rank correlation of 0.75 (0.40 to 1.00), and their signals agree in a median share of 0.50. *Source:* `results/narrative/dependence_pairs_summary.csv`, `results/dependence_spectrum.csv` (excluded from the public repo, see Part C), E3.
     * **Detrending mostly adds bias here.** CRSP residual windows trend no more than noise (3.5% beyond the null's 95th percentile, 5% expected); on synthetic data a fitted trend biases $\phi$ ($-0.12$ against $-0.07$ without, true $\phi = 0.9$) and makes 97% of random walks look mean reverting (77% without). Detrending moved the per stock picture more than the residualization did (rank correlation 0.47 with and without detrending, against 0.76 between methods). *Source:* `results/narrative/trend_t3_crsp.csv`, `trend_t2_phi.csv`, E4.
     * **OU against the null:** A2. Gating on a stationarity test does not help (it passes 7.8% of real and 6.9% of null windows; skill −0.329 real, −0.314 null); no single residualization escapes it (real minus null −0.010 to 0.002 by method). *Source:* `results/narrative/q7_gated.csv`, `ou_by_method.csv`, E2.
     * **Last places to look.** Operating conditions add 0.78% (0.34 to 1.26) on real data and 0.34% (−0.18 to 0.86) on the null: the real gain lies inside the null's interval. Heterogeneity, pre-registered: 0 of 9 endpoints positive after Holm. *Scope:* train to 2014, validation 2015 to 2018, test period closed. *Source:* `results/narrative/env_models_pca18_d1c_d2a.csv` and its null, `results/narrative/heterogeneity/crsp_primary_endpoints.csv`, E5, E6.

## A4. Why the "nothing" can be trusted

* **The pipeline finds planted signal.** On synthetic markets with a known factor structure, the PCA residual correlates 0.91 with the true one, and about 87% (86% to 93%) of a planted reversion survives residualization. *Source:* `results/narrative/e0_recovery.csv`, `e0_vr.csv`, E0.
* **The nulls are surrogate data.** Every daily move gets a random sign: volatility clustering, fat tails and timing are kept, only the direction is removed. Block versions keep short term dependence. *Source:* E0, E2.
* **Detection limits, stated:** A2, plus a group effect with a per group $R^2$ of 0.024 detected 80% of the time, and a false alarm rate of 7% where 5% is nominal (the OU test with no planted reversion, on the true residual). *Source:* `results/narrative/heterogeneity/synthetic_h6_detection.csv`, `power_curve.csv`, E0.
* **Rules before results.** The heterogeneity tests, the HMM rerun and the CNN out-of-sample test each had a design note with a decision rule, dated before the run (`narrative/heterogeneity/DESIGN.md`, `narrative/route/HMM_DESIGN.md`, `narrative/cnn_oos/DESIGN.md`). The decision rules are locked in the configs.

## A5. The most probable explanation (a hypothesis)

Nagel (2012, "Evaporating Liquidity", *Review of Financial Studies* 25(7)) studies **cross sectional** short term reversal: each day, buy the stocks that fell over the past five days and short those that rose, weighted by their past returns. He reads its returns as the pay for providing liquidity: reversal traders absorb temporary order imbalances and are paid when prices bounce back. His main result is that this pay is **strongly time varying and highly predictable with the VIX**: expected returns and Sharpe ratios rise enormously in turmoil such as 2007 to 2009, and even reversal strategies on industry portfolios, which earn little unconditionally, earn high returns when the VIX is high. If that drives the reversion in residuals, it is short (days), time varying and common to all stocks at once (when liquidity evaporates, it evaporates everywhere). It is not a stable property of one stock's spread, which is what Avellaneda and Lee's per stock OU assumes; their own results weakened after 2002, which fits a payoff that comes and goes. Two consequences for this project: per stock OU fits average over calm and stressed periods and find little, and my power check (constant OU share) does not cover this alternative (A6). That fits what I found: nothing per stock or per spread, while short reversal is visible in aggregate: the lag 1 autocorrelation of daily CRSP residual returns is −0.020 (−0.024 to −0.014) over 1999 to 2025, and it weakens over time, from −0.030 in 1999 to 2006 to −0.008 in 2019 to 2025, as Nagel reports for reversal profits. *Source:* `results/narrative/q6_autocorrelation.csv` (averaged over months), E2. <!-- check: whether to use the trend over periods; it is descriptive -->

An earlier market level check is consistent with it, but was not audited to the standard of the evidence notebooks: a 5 day reversal portfolio on the PCA residuals earned about 11% a year before costs in 2000 to 2007 (11.3%), 3.9% in 2013 to 2019 and 3.6% in 2020 to 2025; after 5 bp per trade, 4.7%, −2.7% and −3.0%. *Scope:* the same CRSP universe, one group, stop on a winning day. *Source:* `results/reversal_summary.csv`. That check also has an unexplained number: its predictability ceiling on shuffled data (0.67) exceeds the real one (0.25). I present Nagel as the most probable reading, not as a finding.

## A6. Open questions

* **Power against time varying reversion.** Tested on synthetic markets (`narrative/power_regime/REPORT.md`): an OU share that is on only in stressed periods (15% of days, mean spell 60 days) with GARCH variance. On the true residual at CRSP size the per stock test detects it at least 80% of the time from an OU share of 0.8 in stress (pooled skill 100%, the same skill on high volatility days 92%), and it is easier to detect than a constant share with the same time average (33%). Through the PCA pipeline no statistic reaches 80% up to 0.8 (pooled skill 0%, high volatility days 25%). So the "nothing" covers strong switching reversion only on the true residual; on the PCA residuals that the CRSP tests use, switching reversion of that size would likely have been missed. Open: whether a CRSP size PCA arm, or a statistic built for episodes, does better.
* **Why the CNN finds the null easier.** Hypothesis: the sign flip keeps volatility clustering and fat tails but removes drift (the equity premium in the portfolios, residual drift in the stocks) and short lag autocorrelation, so the days after a null window are cleaner noise and the target depends more on the window's shape. Test: the drift preserving null and a block sign flip, on the same CNN. *Source:* `narrative/cnn_oos/REPORT.md`.
* **A properly estimated HMM.** The fits used one restart, EM did not always converge, and in the example pair one state was barely used (1.3%). Several restarts, converged EM, and Student t states would settle whether regimes add anything beyond heavy tails. *Source:* `hmm_procedure` cell 25. My prior is that it would not change the picture; that is a prior, not evidence.

## A7. What would reopen it

The thread through the whole project was a search for inputs whose meaning is fixed by construction, so that the first layer has a right answer: the Fama-French portfolios in the PoC were the first try (A3, point 5). Structural spreads (share classes, an ETF against its basket) at intraday frequency. There the spread is fixed by construction, so the first layer (residualization) has a right answer, and a window holds many observations. One structural pair, GOOG/GOOGL, was tried at daily frequency with the pairs ML layer; it is in E7's data, not a separate result. <!-- check: what I want to say about GOOG/GOOGL -->

## A8. Limitations

* Daily data; US large caps; a linear OU model (nonlinear reversion not tested).
* "Same as the null" holds at short windows; at long windows real data is worse, from slow components I did not identify.
* No power for skill that comes in episodes or shows only as persistence, and through the PCA pipeline none against an OU share that switches on only in stressed periods, up to a share of 0.8 in stress (A6).
* The CNN and HMM results have no power check of their own.
* The market level reversal check is unaudited, and its shuffled ceiling is unexplained.
* The pair work uses Yahoo prices on hand chosen tickers (industry datasets picked in 2025 from names that still trade).
* The CNN case study uses my PoC data (Fama-French portfolios and FF5 residuals from Yahoo prices), not CRSP.
* E2 compares real and null on 1999 to 2025, including the years after 2018 that the prediction tests keep closed; this is descriptive, nothing was fitted on them, but the market level prediction (2019 to 2025) did use them. <!-- check -->

## A9. How the work was done

* **Pre-registered designs and decision rules** for every late test, written before the runs (A4).
* **Config driven runs.** The CNN and HMM experiments run from one YAML config each, every setting with what it does, its original value and who chose it; the decision rule keys are locked, and a rerun must give a reason for every change. Exact reproduction is tested.
* **Tests.** 189 tests across `tests/`, `narrative/` and `environment/`, all passing on 30 November 2026, including tests that every number in the README matches its results file (`tests/test_readme_public_numbers.py`).
* **A run log.** Every run, with its command, time and exit status, in `narrative/RUNS.md`.
* **What was mine and what was AI assisted.** The cointegration engine, the pairs ML layer, the HMMs and the PoC CNN are mine, built with AI assistance. The `residual-reversion` package, the CRSP pipeline, the evidence notebooks and the late reruns were written by Claude (Anthropic's model) in sessions I directed: I set the questions, the designs and the decision rules, and checked the results. <!-- check: how I want to phrase this publicly -->
* **Licence discipline.** CRSP through WRDS under academic terms: only aggregate tables and figures are public; per stock examples live in private notebooks.

---

# Part B. The presentation notebooks

Common rules for all three: first person; every number read from a results file at run time (the hub through `evidence_numbers.py`); every figure aggregate, synthetic or public data; each section ends with a one line "Depth:" link to its E notebook; runs from the public repo without CRSP (CRSP numbers come from the committed aggregate files).

## B1. The hub: "Is there mean reversion in US stock residuals that a model can predict? The core test, and why to trust its answer."

* **Question.** The per stock CRSP test, end to end, and why its "no" is trustworthy.
* **Audience.** First a recruiter (section 0 and the conclusion are enough), then a quant researcher (sections 1 to 8, each with its weak spot stated).
* **Run time.** Under 2 minutes: it reads stored aggregates; the only live computation is a small synthetic market (about 300 days, 60 stocks) for sections 5 and 6. <!-- check: estimate, to be measured -->

| § | Section | Figure | Code it shows | Number it states | Depth |
|---|---|---|---|---|---|
| 0 | The answer first | `E2_hero_grid.png` (OU skill real minus null over windows and horizons, planted OU drawn in) | none | −0.003 (60 d, 5 d ahead), −0.051 (252 d, 21 d ahead); detected from an OU share of about 0.5 through the pipeline | E2, E0 |
| 1 | The question and the plan | the arrow, residualization → spread → OU fit → signal → ML layer (a drawn diagram) | none | none | README |
| 2 | The data done properly | universe size and delistings per year (from `methods/01`, aggregate) | `universe.build_panel` (signature and the point in time rule, not run) | top 25% at the previous close; delisted stocks included; 1999 to 2025 | `notebooks/methods/01_universe.ipynb` |
| 3 | Residualization, the first choice without a right answer | `E3_k_rules.png` and `E3_hero_disagreement.png` | `factor_residuals.two_stage_residuals`, `factor_count.all_counts` run on the synthetic market | median $k$ 18 / 2 / 1; rank correlation 0.75 | E3 |
| 4 | The OU fit and detrending, the second choice | `E4_hero_detrend_vs_method.png` | `dependence.window_ou` and `narrative/detrend.py` on one synthetic window | 3.5% of CRSP windows trend beyond noise; bias −0.12 against −0.07; 0.47 against 0.76 | E4 |
| 5 | The surrogate null | a synthetic series next to its sign flipped version (new, small) | the sign flip in three lines | none (it is a definition) | E0, E2 |
| 6 | Does the pipeline find planted signal | `E0_recovery.png`, `E0_power.png` | `synthetic.simulate_market`; `narrative/power_check.py` summarized | 0.91; 87%; 80% power at 0.3 and 0.5; episodes 10% at 0.6 | E0 |
| 7 | The core result | `E2_hero_grid.png` with planted OU, plus `E2_gated.png` | reading `q6_null_grid.csv` | skill gaps by window and horizon; gating −0.329 against −0.314 | E2 |
| 8 | Last places to look | `E5_hero_gain.png`, `E6_endpoints.png` | none | 0.78% inside (−0.18%, 0.86%); 0 of 9 | E5, E6 |
| 9 | What reversion does exist | `results/reversal_cumulative.png` or a bar of gross and net per period from `reversal_summary.csv`, marked "earlier check, unaudited" | none | 11.3%, 3.9%, 3.6% gross; 4.7%, −2.7%, −3.0% net | `methods/04`, README_v0 |
| 10 | Conclusion | none | none | the A2 bullets | links to the CNN and HMM case studies |
| 11 | How the work was done | none (or a small table of design notes and their dates) | a config excerpt with a locked rule; one README number test | number of tests; designs and dates | A9 |

* **Leaves out:** the market level prediction work (ceiling, ridge, TCN), v0, the cointegration era, the operating conditions' feature list, per method tables.
* **Flags for the build:**
  * You named `reversion.py` for the OU fit; in the code the per window OU fit is `residual_reversion/dependence.py` (`window_ou`), and `reversion.py` holds the market level variance ratios. I planned with `dependence.py`. <!-- check -->
  * `power_check.py` is in `narrative/`, not the package.
  * The hero: README uses `E1_oos.png` (CNN); for the hub, whose subject is CRSP, `E2_hero_grid.png` fits better. Pick one hero for the README and the hub.

## B2. The CNN case study

* **Built from** `notebooks/cnn_procedure/cnn_procedure.ipynb` (31 cells, 8 figures, executes in about 66 s with the quick retrain), adding a presentation layer like the HMM notebook's: a question title, "where this sits", a conclusion with what held, what dissolved and what stays open, scope line.
* **Question.** "Can a CNN tell, from a window of a spread, whether OU will work after it?"
* **Audience.** An ML interviewer: the leakage story is the point.
* **Sections.**

| § | Section | Figure | Code it shows | Number | Depth |
|---|---|---|---|---|---|
| 0 | Answer first | `E1_oos.png` | none | 0.216 against 0.363 | E1 |
| 1 | Data and windows | one Fama-French portfolio window, days 1 to 106 and 107 to 126 marked (exists in cnn_procedure) | `build.py` window builder, config excerpt | 772,085 windows; 14,508 test windows | E1 |
| 2 | Test 1, in the window | `E1_label_null.png` | the label as a function of the window (5 lines) | AUC 0.987 against 0.916; random walks pass 26.6% | E1 |
| 3 | Test 2, beyond the window | `E1_hero_deciles.png` | none | −0.076 to −0.174; null −0.218 | E1 |
| 4 | Test 3, trained on the right target | `E1_oos.png` per variant | `train.run` (quick retrain, small sample) | V1 −0.146 (−0.195 to −0.100); V2, V3 do not count | E1, `REPORT.md` |
| 5 | How much is trend strength | `E1_oos_trend.png` | partial rank correlation | about a third; 0.136 against 0.293 | E1 |
| 6 | Why the null is easier (open) | none | none | the hypothesis and the test that would decide it | `REPORT.md` |
| 7 | Conclusion, scope, how to rerun | none | config save cell | none | |

* **Leaves out:** V2 detail (thin: 748 against 347 windows), Baseline 1's negative $R^2$, training curves.
* **Still needs:** clear the stderr output of cell 18 (local path); rewrite "Points for you to check" as a conclusion; first person voice; links to E1 and `REPORT.md`; a note that the PoC code (`Phase3CNN`, window builders) lives in my PoC repo, with a link, since without it the notebook cannot rebuild windows. <!-- check: whether the PoC repo goes public -->

## B3. The HMM case study

`notebooks/hmm_procedure/hmm_procedure.ipynb` is presentable (29 cells, 7 figures, no errors, no local paths, about 85 s). It still needs:

* **Voice:** it says "your industry datasets" and "your level HMM"; change to first person.
* **Links:** to E7 and `HMM_EPISODE.md` (none now), and to the hub.
* **The rerun cell:** "Save for a rerun" cannot run publicly without the Yahoo database; say so at the top of that section.
* **Numbers:** it uses 42 pairs (spread b, CRK/RRC dropped); `HMM_EPISODE.md`, `STOP_REPORT_2.md` and `narrative_draft_v2.md` §10 say 43 (both spreads). Add one sentence explaining the 42.
* **Run time** stated at the top.
* **Remove** `hmm_procedure_v1.ipynb` and the `_to_delete/` folder from the public set.

---

# Part C. Coverage map of the codebase

*Columns:* **Public now** = where it appears today (README, an E notebook, a procedure notebook, methods or story notebooks, or nowhere); the planned hub is noted as "hub §n". **Built by** follows `01_research_direction/code_review.md`: everything in `residual-reversion/` was written by Claude in sessions I directed ("Claude, my idea" where the idea was mine); PoC and Cointegration-Algorithm code is mine (AI assisted, counted as mine). **Publishable** = under the WRDS rule (code is always publishable; the question is its outputs). **Verdict:** shown, linked, missing (should be shown), archive.

## C1. Package `residual_reversion/`

| Module | What it does | Public now | Built by | Publishable | Verdict |
|---|---|---|---|---|---|
| `universe.py` | daily point in time top 25% universe, delisted included | methods/01 | Claude | yes (aggregates only) | missing (hub §2) |
| `factor_residuals.py` | two stage rolling PCA residuals for a changing universe | methods/02 | Claude | yes | missing (hub §3) |
| `factor_count.py` | counting rules for $k$ (MP, eigengap, Ahn Horenstein, Bai Ng, Onatski) | story/01, 01b; E3 numbers | Claude, my idea | yes | missing (hub §3) |
| `residualizers.py` | sixteen causal residualizations in one pass | story notebooks; E3 | Claude, my idea | yes | linked (E3) |
| `residuals.py` | `mp_edge`; balanced panel PCA reference | methods/02, story/01 | Claude | yes | linked |
| `decorrelation.py` | out of sample residualization scores, choice of $k$ | E3 (decorrelation figure) | Claude | yes | linked |
| `clusters.py` | correlation clusters against the noise edge | nowhere (inside decorrelation) | Claude | yes | linked (dependency) |
| `dependence.py` | per window spread, OU fit (`window_ou`), signal | story; behind E2, E3 | Claude, my idea | yes | missing (hub §4) |
| `synthetic.py` | synthetic market with planted residual | E0, story | Claude | yes | shown (E0; hub §5, §6) |
| `reversion.py` | variance ratios, two component VR, nulls (market level) | methods/01, 03 | Claude | yes | archive (off the story) <!-- check --> |
| `reversal.py` | within group reversal portfolio with costs | methods/04; README (A5 numbers) | Claude | yes (aggregates) | linked (hub §9) |
| `labels.py`, `reliability.py`, `report.py` | monthly labels and ceiling; Kalman reliability; old README figures | methods/05, 07; README_v0 | Claude | yes | archive |
| `config.py`, `data.py`, `plotting.py` | paths, CRSP loader, style | indirectly | Claude | yes | linked (infrastructure) |

## C2. `scripts/`

| Script(s) | What it does | Public now | Built by | Publishable | Verdict |
|---|---|---|---|---|---|
| `wrds_download.py` | CRSP download from WRDS (username from env) | README | Claude | yes | linked |
| `run_choose_residualization.py`, `run_residualization_dependence.py`, `run_onatski_dynamic.py` | $k$ choice; the sixteen method comparison; daily $k$ diagnostic | E3 inputs | Claude (the second my idea) | yes, but their time series outputs are excluded | linked |
| `run_reversion_replication.py` | market level VR; writes the residual file `environment/` reads | nowhere | Claude | yes | linked (dependency) |
| `run_reversal_test.py` | the reversal portfolio | README numbers (A5) | Claude | yes | linked (hub §9) |
| `run_ceiling.py`, `run_baselines.py`, `run_placebo.py`, `run_tcn.py`, `run_reliability.py`, `reproduce.py`, `make_results.py` | market level prediction work and its entry point | README_v0 only | Claude | yes | archive (or keep, labelled "earlier market level work") |
| `make_method_notebooks.py`, `make_overview_notebook.py`, `make_story_notebooks.py` | builders of earlier notebooks | nowhere | Claude | yes | archive |

## C3. `narrative/` (by group)

| Group | Files | What it does | Public now | Built by | Publishable | Verdict |
|---|---|---|---|---|---|---|
| Evidence builders | `make_evidence_notebooks.py`, `evidence_content.py`, `evidence_figs.py`, `evidence_numbers.py`, `evidence_examples.py`, `evidence_pairs.py`, `evidence_synthetic.py`, `figstyle.py` | build E0 to E7 from results files | E0 to E7 | Claude | yes | shown |
| Synthetic validation | `e0_synthetic.py`, `power_check.py`, `power_pca.py`, `crsp_residual_stats.py` | recovery, VR survival, power, CRSP-like synthetic series | E0, E2 | Claude | yes (aggregate stats) | shown (hub §6) |
| OU against the null | `ou_null_diagnosis.py`, `ou_gated.py`, `ou_by_method.py` | E2's grid, gating, per method | E2 | Claude | yes | shown (hub §7) |
| Detrending | `detrend.py`, `trend_analysis.py`, `run_dependence_detrended.py` | detrended OU fit, trend tests | E4 | Claude | yes; `run_dependence_detrended` writes an excluded time series | shown (hub §4) |
| Residualization | `residualization_consistency.py` | history dependence of the residualization | E3 | Claude | yes; reads excluded files | linked |
| PoC checks | `poc_lib.py`, `poc_label_invariance.py`, `poc_label_null.py`, `poc_beyond_window.py`, `poc_positive_control.py`, `poc_honest_label.py`, `poc_drift_null.py` | the in-window and beyond-window tests of my CNN | E1 | Claude, on my PoC | yes | shown (CNN case study §2, §3) |
| Route | `pairs_reversal_check.py`, `route_export.py` | pairs layer check; aggregates of my cointegration era results | E7 | Claude, on my code | yes | linked |
| Results export | `export_results.py` | aggregates of phase 2 and 3 runs | results files | Claude | writes some excluded files | linked |
| Private examples | `make_private_examples.py` | per stock CRSP example notebooks | private only | Claude | code yes, outputs never | linked (code only) |
| HMM (`route/`) | `clean_screen.py`, `hmm_lib.py`, `hmm_summary.py`, `hmm_summary3.py`, `run_hmm_step1.py` to `step3.py`, `pairs_data.py` | the HMM episode, Steps 1 to 3 | E7 | Claude; the HMM and baselines mine | yes | linked |
| HMM config (`route/`) | `hmm_general.py`, `hmm_cfg.py`, `run_hmm_config.py`, `hmm_walk.py`, `make_hmm_presentation.py` | config driven rerun; the procedure notebook | hmm_procedure | Claude, port of my `hmm_level.py` | yes | shown |
| | `make_hmm_procedure_notebook.py` | the first version's builder | nowhere | Claude | yes | archive |
| Heterogeneity | `heterogeneity/hetlib.py`, `run_het.py` | pre-registered group tests | E6 | Claude, my idea | yes | shown (hub §8) |
| CNN out of sample | `cnn_oos/build.py`, `train.py`, `report.py`, `analysis.py`, `cnn_cfg.py`, `cnn_walk.py`, `make_cnn_procedure_notebook.py` | the CNN on the right target | E1, cnn_procedure | Claude, with my `Phase3CNN` and window builders | yes | shown |
| Write-ups | `STOP_REPORT.md`, `STOP_REPORT_2.md`, `narrative_draft_v2.md`, `OVERNIGHT.md`, `RUNS.md`, `RUNS_NOTES.md`, `*/DESIGN.md`, `*/REPORT.md`, `route/HMM_*.md` | reports, designs, log | README links STOP_REPORT_2 and the designs | Claude | yes (no personal details found, except PUBLISH_AUDIT) | linked; `OVERNIGHT.md` and `RUNS_NOTES.md` are working notes, consider archive |
| Publishing notes | `PUBLISH_AUDIT.md`, `PUBLISH_TODAY.md` | licence and publishing notes | nowhere | Claude | no (affiliation, local path) | exclude |

## C4. `environment/` and `tests/`

| Piece | What it does | Public now | Built by | Publishable | Verdict |
|---|---|---|---|---|---|
| `envlib.py`, `e1_features.py`, `e2_episodes.py`, `e6_models.py`, `DEFINITION.md`, `PLAN.md`, `LOG.md` | operating conditions check | E5 | Claude, my idea | yes | shown (hub §8) |
| `e8_skill_diagnostics.py` | OU skill over windows and horizons, real against null | E2 | Claude | yes | shown (hub §7) |
| `e8b_direction_and_regimes.py`, `e8c_direction_persistence.py` | direction diagnostics | nowhere | Claude | yes | archive |
| `tests/` (8 files) and the `test_*.py` in `narrative/`, `environment/` | unit tests, README number tests | README | Claude | yes | linked (hub §11) |

## C5. Notebooks

| Notebook | What it is | Public now | Built by | Publishable | Verdict |
|---|---|---|---|---|---|
| `evidence/E0` to `E7` | the evidence, one question each | README | Claude, from my questions | yes (checked: no per stock CRSP) | shown |
| `cnn_procedure/cnn_procedure.ipynb` | CNN step by step | README | Claude | yes after clearing cell 18 | shown (becomes the CNN case study) |
| `hmm_procedure/hmm_procedure.ipynb` | HMM step by step | README | Claude (chat) | yes | shown |
| `hmm_procedure/hmm_procedure_v1.ipynb`, `_to_delete/` | first version and stray figures | nowhere | Claude | yes | archive (exclude) |
| `methods/01` to `07` | the market level plan, one notebook per method | README ("earlier work") | Claude | yes (aggregate figures) | linked; archive after the hub takes 01's figures |
| `story/00`, `01b` | the original idea, counting factors (synthetic) | README ("earlier work") | Claude, my idea | yes | archive (hub §3, §5 replace them) |
| `story/01`, `02` | not executed | README ("earlier work") | Claude, my idea | yes | archive |
| `00_project_overview.ipynb` | the market level framing, ten minutes | nowhere | Claude | yes (aggregates) | archive (its framing contradicts Part A's order) |

## C6. Gaps: work that matters but is not shown anywhere public

* **My PoC code** (`Phase3CNN`, `build_stock_windows.py`, `build_ff_portfolio_windows.py`) lives in `Desktop/Never give up/never_give_up/` and in GitHub `proposalPoC`; the CNN case study depends on it and cannot rebuild windows from this repo. Decide: link the PoC repo, or vendor the three files (they use public and Yahoo data). <!-- check -->
* **The cointegration era code** (the engine, the pairs ML layer, the HMMs, the OU diagnostics): 63 of 89 files exist only on this laptop, uncommitted. Only aggregates reach E7 via `route_export.py`.
* **GOOG/GOOGL**, a structural spread tried at daily frequency, matters for "what would reopen it" (A7) and is not discussed anywhere public.
* **The Bayesian GMM "spread reliability" clustering** (November 2025), my first try at clustering scenarios; not shown.
* **The hyperparameter sweep** (November 2025) that motivated a learned controller; not shown.
* **The market level work** (ceiling, ridge, TCN, placebo, costs) is only in `docs/README_v0.md` and `methods/`; the new README mentions only the reversal returns.
* **The block sign flip and drift preserving nulls** exist for the PoC (`poc_drift_null.py`) but were not run on the CNN out-of-sample target, which is what A6 asks for.

## C7. What to move to `archive/` (or exclude) before the commit

* Exclude (not archive): `hmm_procedure_v1.ipynb`, `notebooks/hmm_procedure/_to_delete/`, `results/narrative/route/cfg_*/`, `results/narrative/cnn_oos/run1_check/`, `run1_report_check/`, `narrative/PUBLISH_AUDIT.md`, `PUBLISH_TODAY.md`, and the 8 CRSP time series CSVs (`PUBLISH_TODAY.md` §3).
* Move to `archive/market_level/` <!-- check: or keep in place with a label -->: `notebooks/00_project_overview.ipynb`, `notebooks/methods/`, `scripts/make_method_notebooks.py`, `make_overview_notebook.py`, `run_ceiling.py`, `run_baselines.py`, `run_placebo.py`, `run_tcn.py`, `run_reliability.py`, `reproduce.py`, `make_results.py`, and `residual_reversion/labels.py`, `reliability.py`, `report.py` with their tests (`tests/test_ceiling.py`, `test_reliability.py`, `test_reversal_and_labels.py`, `test_readme_numbers.py`). Keep `reversal.py` and `run_reversal_test.py` (hub §9). Moving these breaks `docs/README_v0.md`'s links; it would move with them.
* Move to `archive/story/`: `notebooks/story/` and `scripts/make_story_notebooks.py`.
* Move to `archive/`: `environment/e8b_direction_and_regimes.py`, `e8c_direction_persistence.py`; `narrative/route/make_hmm_procedure_notebook.py`.
* Fix, not move: the local path in `archive/v0/package/cnn.py` line 20.

## C8. Results or claims in the codebase that contradict Part A

1. **The README's TL;DR overstates the HMM.** It says the regime model "found nothing beyond a surrogate null"; the HMM was compared with a Student t single regime model, not a surrogate null. Part A says "nothing beyond a null or a simpler model". Fix the README.
2. **The README's power claim is unscoped.** "The tests were shown to have power" holds for E2 and E6; the CNN and HMM have no power check. Fix the README (A2 scopes it).
3. **Power bounds differ:** `STOP_REPORT_2.md` §7 and `narrative_draft_v2.md` §2 say an OU share of "0.4 to 0.6"; E0 (later) says about 0.3 on the true residual and 0.5 through the pipeline. Part A uses E0.
4. **42 against 43 pairs:** `HMM_EPISODE.md` Step 3, `STOP_REPORT_2.md` §7, `narrative_draft_v2.md` §10 and E7 say 43 pairs and both spreads; the procedure notebook and README say 42 (spread b, CRK/RRC dropped for its negative hedge ratio). The headline (0 pairs beat the Student t model) is the same.
5. **"EM often stopping before convergence"** (README) rests on one example pair's checks (`hmm_procedure` cell 25), not on all 42. Part A says "did not always converge". Check across pairs or soften the README.
6. **The test period.** `CLAUDE.md` says the test period (2019 onward) stays closed, but E2 compares real and null over 1999 to 2025, and the market level prediction (`docs/README_v0.md`) reports test results on 2019 to 2025. Part A states this as a limitation; decide how to phrase it.
7. **`00_project_overview.ipynb` and `docs/README_v0.md`** tell the market level story (reversion predictable at market level, a ceiling of 0.25) as the main result. Part A treats it as an earlier step and Nagel as context. Archive or relabel them.
8. **"What would reopen it" and GOOG/GOOGL:** Part A and the README propose structural spreads, while one was already tried at daily frequency (code review F7). Not a contradiction if the claim stays "at intraday frequency", but the reader should be told.
9. **`narrative_draft_v2.md` §1** keeps the old title ("An interpretable ML layer for stat arb: when can a local OU approximation be trusted?"); the README title is now the question in A1.
10. **The reversal check's unexplained ceiling** (shuffled 0.67 against real 0.25): flagged in A5, unresolved.
