# R1 and R2: the regime history behind the residual (synthetic)

*Fixed 5 December 2026, before any computation. Plan: `narrative/NOTEBOOK_PLAN_v2.md` (R1, R2). Changes after this note are listed at the bottom with their reason.*

## Question

**R1.** The PCA uses the last 252 days, so what it removes depends on the regimes in those days and their order. How much does that move the OU fit on a stock's residual, when the stock itself is the same?

**R2.** Can the residualization signals of the assessment design (`narrative/cnn_assess/DESIGN.md`, group B) see that move?

## The market

`residual_reversion.synthetic.simulate_market`, unchanged: 300 stocks, a market factor, 14 industry factors and 3 style factors, so 18 factors in all and the PCA with $k = 18$ uses the true number. Every stock's idiosyncratic part is a random walk plus a planted OU part.

* **Two plants:** OU share 0 (pure random walk) and OU share 0.3 with $b = 0.9$ (half life 6.6 days).
* **Five seeds:** 0 to 4. A seed fixes all shocks: the factor shocks and every stock's own shocks.

## The histories

Days 1 to 252 are calm. Then come five spells of 50 days, each of one of three types:

* **A, calm:** as `simulate_market`.
* **B, stress:** the market factor's moves are 3 times larger, so one market mode dominates.
* **C, rotation:** every stock loads on the next industry factor (industry $j$ moves to $j + 1$, the last to the first), with the same loading.

All $3^5 = 243$ orders are run. Within a seed every history uses the same shocks; only the factor part of the returns changes. So any difference between histories comes from the residualization.

## The fit

The residuals are those of `two_stage_residuals` (rolling PCA on the 252 days before each date, $k = 18$, all stocks in the core), computed for the last 116 days, the fit days of the assessment windows. OU is fitted to each stock's cumulative residual over these days as in `cnn2lib.window_block` (demeaned, no intercept, $\hat\phi$ clipped to 0.01 and 0.999). The **oracle** is the same fit on the stock's true idiosyncratic part. It is the same in every history.

## R1: measures

For each plant and seed:

1. **How far the history moves a stock's fit:** for each stock, the sd of $\hat\phi$ over the 243 histories, then the mean over stocks. It is set against the fit's own sampling error: the sd over stocks of the oracle $\hat\phi$ (every stock has the same planted $b$).
2. **The shift of the average:** the mean over stocks of $\hat\phi$ in each history: its range and sd over histories, next to the oracle's mean. Also the median half life.
3. **The screen:** the share of stocks that pass the A&L screen ($\tau < 30$ days, half life at least 1 day) in each history, and the overlap (Jaccard) of the screened sets between all pairs of histories.
4. **Which spells matter:** a regression of the history's mean $\hat\phi$ on whether each of the five spells is B or C (10 indicators, A the reference).

**Reading rule.** We say the history moves the OU fit if, in the planted market, measure 1 is at least a quarter of the fit's own sampling error in every seed.

## R2: measures

On the last day of each history, the B signals of the assessment design, computed the same way (`narrative/cnn_assess/features.py`):

* market level: the first eigenvalue share in each of the five 50 day blocks; the share of the top 18 eigenvalues; the distance between the 252 day and the last 50 day factor spaces; the residual correlation over the last 20 days;
* stock level: the stock's $R^2$ on the factors; how far its loadings moved over the fit days; leakage.

The target is the history part of each stock's fit: $\hat\phi$ in a history minus the stock's mean $\hat\phi$ over all 243 histories. The stock level signals are demeaned the same way.

* **Signals:** linear regression and gradient boosting (`HistGradientBoostingRegressor`, default settings) of the target on the signals.
* **Ceiling:** the same models on what is true: the type of each of the five spells and the stock's true loadings (market, industry, style). A stock's response to a history depends on its loadings, so the history alone is not a ceiling.
* Five fold cross validation, grouped by history; the score is the out of sample $R^2$, as a mean over seeds with their spread.

**Reading rule.** We say the signals see the history if their out of sample $R^2$ is at least half the ceiling's, in the planted market, for the better of the two models.

## R1b: other $k$ (added 5 December 2026, while R1 ran, before any R1 result was seen)

The new $k$ text of the plan says that what the residualization removes changes with the history at any $k$. To check it, R1 is repeated in the planted market with $k = 6$ (too few factors) and $k = 50$ (too many), same seeds and histories. Measures 1 to 3 only; the same reading rule as R1, for each $k$.


## R1c: the history's effect on OU's performance (added 5 December 2026, 22:01, before the run)

The question (5 December): \"think about the demonstration of effect of residualization (synth data, different regime path e.g. AABCA, ABBACA, effect on fitted halflife, effect on OU performance etc.)". R1 measured the fit. R1c measures what the fit does next.

* **Market:** as R1 (300 stocks, 14 industries, 3 styles, $k = 18$; plants "ou", OU share 0.3 with $b = 0.9$, and "rw", no reversion; seeds 0 to 4), with 10 more days after the five spells, $T = 512$. The longer market draws new shocks, so R1c's fits differ from R1's; R1's fit measures are repeated as a check.
* **Histories:** the same 243 orders of five 50 day spells. The 10 days after the spells are calm (type A) in every history, so the future is the same in every history and only the past differs.
* **The fit:** OU on the residuals of the last 116 days of the spells, as in R1. Each day's residual comes from the rolling PCA of the 252 days before it, also on the 10 days after.
* **OU's prediction and its outcome, per stock:** the spread $Y$ is the cumulative residual, demeaned over the fit days. $\sigma$ is the sd of the fit days' residual moves. OU's predicted closure is $\hat c = g\,(1 - \tfrac{1}{10}\sum_{h=1}^{10} \hat\phi^h)$ with $g = |Y_{\text{last}}|/\sigma$. The realised closure is $y = (|Y_{\text{last}}| - \tfrac{1}{10}\sum_{h=1}^{10} |Y_{\text{last}+h}|)/\sigma$. OU's error is $a = |y - \hat c|$, as in R3.
* **The oracle:** the same on the true residual, which is the same in every history.

**Measures.**

1. OU's skill per history: the rank correlation of $\hat c$ with $y$ over the 300 stocks. Its spread over the 243 histories (sd; 5th to 95th percentile), against the oracle's skill.
2. The skill's sampling sd at one history: the sd over 200 draws of the 300 stocks with replacement, averaged over the histories.
3. OU's skill on the stocks that pass the A&L screen in that history, and the mean realised closure $y$ of those stocks, which is what a trader who follows the screen gets.
4. Per stock: the sd over the histories of its $\hat c$ and of its error $a$, against the sd of $\hat c$ and $a$ over stocks.
5. The spell effects: OU's skill regressed on the spell types by position (as R1's measure for $\hat\phi$).
6. A few named paths for the figure: AAAAA, BBBBB, CCCCC, AABCA, CABBA, BCACB.

**Reading rule.** We say the history moves OU's performance if, in the planted market, the sd of OU's skill over the histories is at least 0.25 times its sampling sd at one history (measure 2) in every seed. The same rule as R1 used for $\hat\phi$. All other measures are reported.

**Result (5 December 2026, 23:37): the rule holds.** In the planted market the sd of OU's skill over the 243 histories is 0.030 to 0.040, 0.53 to 0.70 of its sampling sd (0.055 to 0.058), in every seed. With no reversion planted: 0.42 to 0.69. Numbers in `REPORT.md`, R1c; aggregates `results/narrative/regime_history/r1c_summary.csv`.

Code: `narrative/regime_history/run_perf.py`; files `outputs/narrative/regime_history/p_<plant>_<seed>_<block>.npz`; aggregates `results/narrative/regime_history/r1c_summary.csv`.

## R1c at other $k$ (added 6 December 2026, 01:15, before the run)

As R1b did for the fit: R1c's runs repeated with the PCA at $k = 6$ and $k = 50$, planted market only, the same 5 seeds, 243 histories and 10 days after the spells (`run_perf.py --k 6`, `--k 50`; files `p_ou_<seed>_<block>_k<k>.npz`; rows `ou_k6`, `ou_k50` in `r1c_summary.csv`). **Reading, as R1c:** at each $k$, the history moves OU's performance if the sd of OU's skill over the histories is at least 0.25 of its sampling sd at one history in every seed. All other measures are reported.

**Result (6 December 2026, 03:06): the rule holds at both $k$.** Ratio 0.62 to 0.92 at $k = 6$ and 0.45 to 0.65 at $k = 50$ (0.53 to 0.70 at $k = 18$). Aggregates: rows `ou_k6`, `ou_k50` of `results/narrative/regime_history/r1c_summary.csv`.

## R1d: the PCA's memory alone (added 6 December 2026, 01:53, before the run)

The question (6 December): does the PCA's memory of earlier regimes alone change a stock's OU fit, when the fit days and the scoring days are in the same regime for every history? In R1 and R1c the fit days lie in the spells, so the regime on the fit days itself differs between histories. R1d removes that.

* **Market:** as R1 (300 stocks, 14 industries, 3 styles, 18 factors; plants "ou", OU share 0.3 with $b = 0.9$, and "rw", no reversion; seeds 0 to 4), $T = 528$: 252 calm days, three spells of 50 days, then 126 calm days. The longer market draws new shocks, so R1d's fits differ from R1's. Within a seed every history has the same factor shocks, the same own shocks and the same planted OU.
* **Histories:** the three spells in all $3^3 = 27$ orders of A (calm), B (stress) and C (rotation), as R1. The last 126 days are calm (type A) in every history, so their returns are identical in every history. Only the days before them differ.
* **The fit:** each of the last 126 days gets its residual from the rolling PCA of the 252 days before it ($k = 18$, all stocks in the core), as R1c. OU is fitted to the first 116 of them (the fit days); its predicted closure $\hat c$, realised closure $y$ and error $a = |y - \hat c|$ use the 10 days after (the scoring days), exactly as R1c. The oracle is the same on the true residual.
* **Where the PCA windows reach (a property of the design, no result):** the spells are days 253 to 402 and the fit days 403 to 518, so the window of every one of the 116 fit days still holds spell days: 150 on the first fit day, 137 on the last; on the scoring days 136 to 127 of 252. The run computes and prints these counts.

**Measures, as R1 and R1c, for each plant and seed:**

1. The ratio: for each stock the sd of $\hat\phi$ over the 27 histories, the mean over stocks, divided by the fit's sampling error (the sd over stocks of the oracle $\hat\phi$). R1's measure 1.
2. The half life spread: per stock the 5th to 95th percentile of the fitted half life over the histories, divided by the oracle half life; the median over stocks. Also the range over histories of the mean $\hat\phi$ and of the median half life.
3. The A&L screen: the share of stocks passing in each history, and the overlap (Jaccard) of the screened sets over all pairs of histories.
4. OU's skill: the rank correlation of $\hat c$ with $y$ over the 300 stocks in each history; its sd over the histories against its sampling sd at one history (200 draws of the stocks), as R1c; the oracle's skill.
5. Also reported: per stock, the sd over the histories of $\hat c$ and $a$ against their sd over stocks; the spell effects (the mean $\hat\phi$ regressed on the spell type by position).

**Reading rule.** The PCA's memory alone moves the OU fit if, in the planted market, the ratio (measure 1) is at least 0.15 in every seed. As in R1 and R1c the rule reads the planted market; the market with no reversion is reported beside it. The threshold is lower than R1's 0.25 because only the memory acts here. All other measures are reported.

**Result (6 December 2026, 03:16): the rule holds.** In the planted market the ratio is 0.20 to 0.28 in the five seeds; with no reversion 0.21 to 0.25. As designed, every one of the 116 fit days' PCA windows holds spell days (150 to 137 of 252). Numbers in `REPORT.md`, R1d.

Code: `narrative/regime_history/run_memory.py` (foreground, one job, after any other heavy run). Files `outputs/narrative/regime_history/m_<plant>_<seed>.npz` (synthetic); aggregates `results/narrative/regime_history/r1d_summary.csv`.

## Files

Code: `narrative/regime_history/run.py` (both parts in one pass), `report.py`. Per history arrays: `outputs/narrative/regime_history/` (synthetic, kept local for size). Aggregates: `results/narrative/regime_history/`. Figure: `results/narrative/evidence/E10_regime_history.png`.

## Changes after this note

* **5 December, after the R1 and R2 results (reported, does not change a reading):** R2 adds one more model, the signals together with the stock's true loadings. The reason: the ceiling knows which stock it is through its loadings, and a stock's response to a history depends on them; the signals alone do not say which stock it is. This model separates "the signals carry no information about the history" from "the model does not know the stock".
* **5 December, after the R1 and R2 results (reported only):** one more R2 model, the signals with the stock level ones not demeaned (their raw values, as the CRSP networks see them). The reason: demeaning per stock removes the level of the stock's $R^2$ on the factors, which partly says which stock it is.
* **5 December, after the R2 results (reported only):** one more R2 model, the signals with only what CRSP can give about the stock's place: its market loading and its industry (no style loadings). The reason: to see whether a CRSP judge could use the history with inputs it can have.
* **5 December, after the R1 results:** the figure shows each stock's fit across the histories instead of the average over stocks, because the average barely moves while each stock's fit does (`r1_summary.csv`).
