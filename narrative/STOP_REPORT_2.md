# Stop report 2 (supersedes STOP_REPORT.md)

*Written by Claude, 2026-11-29, after Q4 to Q7, the heterogeneity run and the HMM rerun. No notebook written except the evidence notebooks you asked for; narrative.md not changed; nothing committed. Run log: `narrative/RUNS.md` and `RUNS_NOTES.md`. All outputs are aggregates in `results/narrative/`. Points refer to your research problems (3 to 6), mapped to narrative.md sections as you gave them.*

**Read every result within its scope.** Unless a row says otherwise:
* **CRSP:** the point in time top 25% of US common stocks, daily, 1999 to 2025; PCA $k = 18$; the detrended fit D1 (c), D2 (a); $W = 60$, $H = 5$; the outcome is the squared error of the OU forecast of the $H$ day move against the random walk; the sign flip null.
* **PoC:** your Fama-French portfolio and FF5 stock windows, 126 days.
* **Pairs:** your Yahoo pair data, 2007 to 2018.

Nothing is called proven.

**Q7.** Your evidence brief refers to "Q7"; that message did not reach me. I read it as "OU skill on windows that pass a mean reversion gate, real against null" and ran that (below). Please check this is what you meant.

---

## 1. Obstacle 2: per stock OU skill against the null (Q4, Q6, Q7)

| What | Key number | Verdict |
|---|---|---|
| Q6: the $W \times H$ grid, real minus sign flip | short windows (30, 60): within about ±0.01 at every horizon; long: $W = 252$, $H = 21$: −0.051 detrended, −0.021 without | real does not beat the null anywhere; it falls behind at long windows and horizons |
| Q6: autocorrelation of daily residual returns | lag 1: −0.020 (90% CI −0.025 to −0.014); lag 2: −0.009; lags 3 to 5 about 0 | slight reversal, **not continuation** |
| Q6: nulls that keep dependence within 5 or 21 days | at $W = 252$, $H = 21$ detrended the gap narrows from −0.051 to −0.030 and −0.028 | part of the long window gap is dependence within a month; the rest is slower |
| Q6: with against without detrending | the long window gap roughly doubles with detrending | the detrended fit adds to it |
| Q7 (as read): gated windows | Dickey Fuller gate passes 7.8% real, 6.9% null; OU skill on passing windows −0.329 real, −0.314 null (detrended) | gating does not help |
| By residualization | real minus null, detrended: −0.010 to +0.002 over PCA 6, 18, 50 and a 60 day market beta | not one bad residualization |
| Power, true residual, CRSP size (D2 a; D2 b alike) | planted OU in 20% of stocks: 60% detected at share 0.2, 100% at 0.4 (D2 b: 50%, 100%) | size bound |
| Q4: power through the PCA pipeline (10 years, 300 stocks, 10 simulations per level) | constant OU: 0% at 0.2, 40% at 0.4, 100% at 0.6 (true residual: 10%, 100%, 100%); episodes: at most 10% through PCA, 70% on the true residual at 0.6 | the pipeline costs power; episodes are nearly invisible |
| Persistence statistic | never above its false positive rate in any power setting | no power |

**What this rules out, and what it leaves open.**
* **Less likely:** a constant per stock OU skill large enough to detect (an OU share of about 0.4 in 20% of stocks on the true residual, about 0.5 to 0.6 through the pipeline: detection probability 0.8 or more). Also less likely: short term continuation as the reason real data does worse, and one bad residualization as the reason.
* **Cannot distinguish:** what the slow component behind the long window gap is (residual drift that persists beyond a month, slowly moving factor exposure, or both).
* **Untested or without power:** skill visible only as persistence; skill in episodes; nonlinear reversion; intraday data.

## 2. Point 4: the CNN filter (4b to 4f, Q5)

| What | Key number | Verdict |
|---|---|---|
| 4e: deciles by CNN score | real portfolios: from −0.076 (lowest decile) to −0.174 (highest); sign flip −0.218, drift preserving −0.225 at the top | a better in-window score goes with a worse future, also in both nulls |
| 4b: invariance | largest label difference $10^{-11}$ under shift, scale, trend, z-scoring (3,048 windows) | the label is a function of the input |
| 4c: label on noise | random walks pass 0.03 in 26.6% (126 days); your windows 25.0% (portfolios), 22.3% (stocks) | your windows look like random walks to the label |
| 4d: positive control | OU better after the window in 68% of windows at $\phi = 0.8$, 39% at $\phi = 1$; your windows 36% | the measurement can see reversion; yours sit at the random walk end |
| 4f: honest label | rank correlation with the future: real −0.009, null 0.027 (H 21) | no better than the null |
| Q5: drift preserving null | CNN score against the future: real −0.050, sign flip −0.103, drift preserving −0.097 (portfolios); stocks −0.094 real, −0.092 sign flip | drift does not explain the falling curve; stocks equal the null |
| **CNN on the out-of-sample target** (30 November; `narrative/cnn_oos/REPORT.md`, design before the run) | trained on the gain over days 107 to 126 from days 1 to 106: rank correlation 0.216 real, 0.363 on the sign flip null (real minus null −0.146, −0.195 to −0.100); it beats both baselines on real data | **does not count** under the rule: nothing beyond the null |

**What this rules out, and what it leaves open.**
* **Less likely:** that the CNN's AUC of 0.987 reflects more than recomputing a function of its input; that a good in-window fit carries OU skill into the next 21 days; that the measurement is blind (size bound: windows with $\phi \le 0.9$ would show OU better in 57% or more of windows); that drift explains it.
* **Cannot distinguish:** why real portfolios are slightly less negative than the nulls at high scores.
* **Untested:** other labels (a likelihood, a score function); this CNN on CRSP residual windows.

## 3. Point 5: detrending (T0 to T6, Q5)

| What | Key number | Verdict |
|---|---|---|
| Detrending against switching residualization | rank correlation of $\phi$: between methods 0.76, same method with and without detrending 0.47 | detrending moves the per stock picture more |
| T3: CRSP trends against noise | 3.5% of windows beyond the null's 95th percentile at $W = 60$ (CI 3.4% to 3.6%), 2.7% at 126 | not larger than noise |
| Q5: your PoC trends | portfolios 6.5% ($W$ 60) and 7.1% (126) against the sign flip null, 3.8% and 3.0% against a drift preserving null; your FF5 stock residuals 4.1% and 3.0% | **your hypothesis holds**: trends beyond noise only on the portfolios (excess returns), explained by their drift; not on any residuals |
| T2: what a trend does | bias of $\phi$ (true 0.9): −0.07 without, −0.12 with a fitted trend; random walks pass 77% without, 97% with | a trend costs |
| T1 (5 seeds): spurious drift from estimation | excess trend variance over the oracle about +35% without loading drift, about +60% calibrated, about +110% at twice that | estimation alone makes spurious trends in synthetic data |
| T6c: leakage on CRSP | fingerprint −0.18 (95% CI −0.26 to −0.11), explains 0.23% of the drift variance | present, small |

**What this rules out, and what it leaves open.**
* **Less likely:** that the CRSP PCA residual windows need detrending; that leakage drives their trends.
* **Leaves open:** "no drift" against "drift masked by reversion" (the null removes both), and which detrending is right (not identified).
* **Supported:** your PoC needed detrending because the portfolios carry the equity premium.

## 4. Point 6: the residualization (R0 to R3)

| What | Key number | Verdict |
|---|---|---|
| Per stock disagreement | rank correlation of $\phi$ between the 16 methods: median 0.75 (0.40 to 1.00); same signal 0.50 | methods disagree per stock |
| No rule picks $k$ | counting rules from 1 to about 20; decorrelation improves up to $k = 200$ | holds |
| Disagreement after stress (R2) | PCA 18 against market: −0.014 after a burst, null −0.009 | no more after stress than the null |
| History dependence (R1) | $\phi$ −0.006 after a burst beyond the null's −0.001 to −0.002 | evidence for, small |

**What this rules out, and what it leaves open.**
* **Less likely:** that disagreement is mainly a stress phenomenon.
* **Leaves open:** which method is closest to the truth on real data.
* **Note:** the disagreement is about as large on the null, so it is a property of the methods and the window fit, not of reversion.

## 5. Point 3: heterogeneity (pre-registered, H1 to H6; full report in `narrative/heterogeneity/REPORT.md`)

| What | Key number | Verdict |
|---|---|---|
| CRSP, detrended, 9 primary endpoints, Holm | 0 positive; closest: spread of effects across stocks ($p$ 0.048, Holm 0.44), BH discoveries ($p$ 0.058) | favours no signal |
| CRSP, without detrending | 0 positive; spread across years $p$ 0.024 (Holm 0.22) | inconclusive hint of time variation |
| Global ridge on CRSP | $R^2$ 0.056 real, 0.052 null | the global "signal" is mechanical |
| H1 clusters | GMM time-split ARI 0.24 (null 0.30), bootstrap ARI 0.55; k-means silhouette 0.19; HDBSCAN finds no clusters | no stable, useful clusters |
| H6 positive control | P6 detects a cancelling group effect of per group $R^2$ 0.024 with probability 0.8 (0.014: 0.4); the pooled model never | size bound |
| Your pairs (secondary) | ridge $R^2$ 0.0056 against 0.0004 and 18 BH discoveries against 1.5, both positive after Holm; heterogeneity endpoints not | evidence for a weak global relation, not heterogeneity |

**Verdict for point 3: no signal in any group on CRSP**, within the size bound.

**What this rules out, and what it leaves open.**
* **Less likely:** a cancelling group effect with a per group $R^2$ of about 0.02 or more; usable clusters with these features.
* **Cannot distinguish:** no signal from smaller group effects.
* **Untested:** the control at CRSP size; other outcomes and groups.
* **On your pairs:** in-window reversion strength relates weakly to future skill, but in that null the features stay fixed, and their normalization cannot be checked.

## 6. §10: the route, and the HMM rerun (full report: `narrative/route/HMM_EPISODE.md`)

| What | Key number | Verdict |
|---|---|---|
| Step 1: CRPS in `hmm_level.py` | wrong even for one Gaussian (−0.295 against a true 0.269); stored HMM CRPS negative in 40% to 51% of folds | a bug; the "much sharper CRPS" was an artifact; `emission_models.py` is correct |
| Step 1: hedge ratios | screen 0.85, 0.88, 0.17 against the 1 used; only EQR/ESS passes the screen | the original ran on unhedged spreads |
| Step 1: level following | OU equilibria track the training trend in CPT/MAA (0.64, −0.60), weakly elsewhere | mixed |
| Replication | EQR/ESS HMM log scores reproduced exactly (fold means identical) | the rerun is the same model |
| Log score, 44 pairs, 63 day step | HMM better (BH 10%) than AR(1)+GARCH in 91% (hedge 1) and 89% (Engle Granger); than + trend in 93%, 86%; than + local mean in 86%, 75%; median lifts 0.04 to 0.07 per day, intervals exclude zero | **robust** by the pre-registered rule; **not drift following** |
| CRPS, 44 pairs | lifts near zero; better than the random walk in 7% and 2% of pairs, worse in 18% (Engle Granger) | no gain where the spread goes |
| Pairs ML layer (4a) | AUC 0.65 against 0.67 for "tomorrow like today"; 78% of the target is the hedge ratio's drift; LightGBM early stopped on the test fold | the AUC was mostly the hedge ratio |
| **Look-ahead in the 44 pairs** (found 30 November) | the screen used every test day, and the 295 candidates came from a 2006 to 2024 search | the rows above are on pairs selected with look-ahead |
| **Rerun 3: split sample** (screen on 2006 to 2014, test from 2017, 43 pairs from 413 industry candidates; design written before the run) | log score: HMM better than AR(1)+GARCH in 65% (hedge 1) and 53% (screen hedge ratio) of pairs; than a **Student t AR(1)+GARCH in 0% of pairs in both** (90% interval to 6%), worse in 12% and 7%, median lift −0.024; CRPS: no gain | **does not survive** the pre-registered rule (0 of 43 pairs count); the density gain was heavy tails, not regimes |

**What this rules out, and what it leaves open.**
* **Less likely:** that the HMM's log score gain is drift following (it survives trend and local mean baselines, an estimated hedge ratio and the corrected variance); that it comes from regimes (a single regime Student t model matches it in every clean pair); that it came from the look-ahead selection (the gain over Gaussian AR(1)+GARCH remains on clean pairs); that the pairs layer predicted spread moves beyond a one line rule.
* **Cannot distinguish:** whether a regime model with Student t states would add anything beyond heavy tails (not tested).
* **Untested:** intraday data; structural spreads.
* **The 21 day step** on the three original pairs gives the same picture: log score better in all 3 pairs against every baseline, CRPS better than the random walk in none.

## 7. What the narrative should now claim

*One or two sentences per point, in the conditional style. They are proposals for you to rewrite; narrative.md is not changed.*

* **Obstacle 2 (§1).**
  * *Claim:* "Within daily CRSP large caps and PCA residuals, per stock OU forecasts did not beat spreads whose reversion was removed at any window or horizon tried, and fell behind them at long windows and horizons. A test of this design detects a constant OU share of about 0.4 to 0.6 in a fifth of stocks; smaller or episodic per stock skill would likely have been missed."
  * *Moved from claim to limitation:* "behaved the same as" (they behave the same only at short windows); "no per stock state" (the persistence test has no power, and episodes are nearly invisible through the pipeline).
* **Point 3, heterogeneity (§1 "My path", §2, §10 "Now").**
  * *Claim:* "Within this setup, no stable, useful clusters of windows were found, and no group effect that cancels when pooled stood out from the null; a planted effect of a per group $R^2$ of about 0.02 would have been seen with probability about 0.8."
  * *Moved to limitation:* smaller group effects, and the hint of variation over time, remain open.
  * *New and optional:* on your pair spreads, a weak global relation of in-window reversion strength to future skill.
* **Point 4, the CNN filter (§5, §6, §10 row D).**
  * *Claim:* "The CNN predicted the in-window fit well, but that label is an exact function of the window it sees, scores real windows like random walks, and a better in-window score went with worse OU skill afterwards, as it also does on spreads without reversion."
  * *Added:* "Trained on the out-of-sample target itself, the CNN found nothing beyond the null: it predicted the gain after the window somewhat, but better on spreads without reversion than on real ones."
  * *Moved to limitation:* the §6 safeguard "label on the detrended window, network on the raw window" (not a separation).
* **Point 5, detrending (§1 layer 2, §6 first bullet, §8).**
  * *Claim:* "Detrending was needed on the proof of concept's portfolio data, whose excess returns carry the equity premium; on the CRSP PCA residuals window trends were not larger than noise, and a fitted trend there biases $\phi$ and lets most random walks pass. Detrending moved the per stock picture more than the choice of residualization did."
  * *Moved to limitation:* "almost always needed" holds for the PoC portfolios only.
* **Point 6, the residualization (§1 layer 1, §2 item 2, §10 "Now").**
  * *Claim:* "No counting rule or decorrelation curve picked $k$, and defensible residualizations disagreed per stock; the disagreement was as large on spreads without reversion and did not grow after market stress."
  * *Moved to limitation:* "even one fixed method shifts over time" (not shown to depend on stress; the history dependence found is small).
* **§10 the route.**
  * *Regime models (row C):* "On 43 pairs chosen without look-ahead (screened on 2006 to 2014, tested from 2017), a 3-state level HMM gave a better predictive density than Gaussian single regime models, but no better than a single regime model with heavy tailed (Student t) errors, in any pair; and it forecast where the spread goes no better than a random walk. What looked like regimes was heavy tails."
  * *Moved to limitation:* "the fit did not hold consistently" (it held in log score against Gaussian baselines); the earlier CRPS advantage (a computing error); the Step 2 result on 44 pairs (selected with look-ahead).
  * *Pairs ML layer:* "an ML layer on 16 pairs reached AUCs of 0.6 to 0.7 for the next day's spread direction, but most of that target was the rolling hedge ratio's change, which a one line rule matched; on the tradable return the edge was about that of a one day reversal."

## 8. Deviations from the designs, all logged before results

* **Burst definition:** a burst day needs at least 1.5 times the median volatility.
* **Heterogeneity:** 9 primary endpoints (the text said 12); H2 to H5 on both feature sets; the H6 null reference from $\delta = 0$ simulations; H6's contrast is pure OU against a random walk, which reaches a per group $R^2$ of about 0.025 at most; the pairs have no sector field; the pairs walk-forward skips years with fewer training windows than the largest $k$; the pairs split years are adapted to 2007 to 2018.
* **HMM:** a 63 day main step, with 21 days as a check on the three original pairs; robust criterion 3 is not evaluable.
* **Q4** was reduced to 4 strength levels and 10 simulations per level for run time.
