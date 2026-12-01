# Stop report: phases 1 to 4 and the additions (4b to 4f, T0 to T6, R0 to R3)

*Written by Claude, 2026-11-29. Nothing committed. No notebook written. narrative.md not changed. All code is in `residual-reversion/narrative/` (Claude's; the code it checks is marked per script). All outputs are aggregates in `results/narrative/` (listed in `MANIFEST.csv`). Run log: `narrative/RUNS.md`, notes: `narrative/RUNS_NOTES.md`. Tests: 103 of 103 pass (54 package, 3 environment, 46 narrative).*

**Scope of every CRSP result below, unless stated:**
* data: the point in time top 25% of US common stocks, daily, 1999 to 2025;
* residualization: two stage rolling PCA, $k = 18$;
* fit: the detrended OU fit D1 (c) with D2 (a), a 60 day window ($W = 60$), the 5 day move ($H = 5$);
* outcome: squared error of the OU forecast against the random walk;
* null: the sign flip null.

Nothing below is claimed outside that scope, and nothing is called proven.

**Your research problems (points), as mapped by you on 2026-11-29.** The "For narrative.md" columns refer to these:
* **Point 3, heterogeneity** ("the scenarios were too varied to train on"): §1 "My path", §2 TL;DR candidate, §10 "Now" row.
* **Point 4, the CNN filter learned the in-window fit, not the future:** §5 (design, "what came out"), §6 (what could fool me), §10 row D.
* **Point 5, detrending was forced (layer 2):** §1 obstacle 1 layer 2, §6 first bullet, §8 "What was fitted".
* **Point 6, the residualization has no right answer (layer 1):** §1 obstacle 1 layer 1, §2 TL;DR item 2, §10 "Now" row.

Results that do not fall under these points (obstacle 2, the operating conditions check, the pairs ML layer) are marked with their section.

---

## 1. Phase 1: the detrended fit

| What | Key number | For narrative.md |
|---|---|---|
| `detrend.py`: D1 (c) main, D1 (a) check, D2 (a) and (b) | Without a trend it reproduces `window_ou` and `ou_errors` exactly. Planted $\phi$ and trend recovered. Causal (tested). | tool only |
| D1 (a) against (c) | $\phi$ correlation 0.999 to 1.000 at $W$ = 30, 60, 126 | the choice does not matter for $\phi$ |
| D1 (a) with D2 (a) | Unusable: pooled skill about $-50$ to $-10^5$, because the line's level is $c / (1 - \phi)$ and explodes as $\phi \to 1$ | the D1 answer in `notebook_plans.md` §1.1 predicted this |

**What this rules out, and what it leaves open.** It makes it unlikely that later results depend on choosing (a) or (c) for $\phi$. It leaves open whether a different detrending (endpoint line, local mean) would change them; T5 and T2 below say something about that.

## 2. Phase 2: reruns with the detrended fit

| What | Key number | For narrative.md |
|---|---|---|
| Defaults reproduce the old files | identical, except the e6 boosting row: unseeded early stopping, an existing nondeterminism, not from the flags | tool check |
| e8, detrended (one flip) | pooled skill: real $-0.24$ to $-0.26$, null about the same; persistence real about 0, null about 0 | supports "per stock skill like the null" at first sight; refined by §3 |
| e2 and e6, operating conditions, D2 (a) | log loss gain of the environment over OU internal: real +0.78% (90% CI 0.34 to 1.26), null +0.34% (−0.18 to 0.86); boosting real +2.15%, null +1.64%; univariate AUCs 0.48 to 0.53 in both | supports §1 operating conditions ("no difference from the null") |
| e2 and e6, D2 (b) | real +1.16% (0.69 to 1.60), null +1.24% (0.47 to 1.92) | same |
| Caveat on e2 under detrending | the episode threshold $\theta$ (90th percentile of $S_{126}$) falls to −0.002 (D2 a) and −0.067 (D2 b), so "OU working" now means "OU less bad than usual" | weakens the meaning of an episode; not yet in the narrative |
| Dependence rerun (16 residualizations) | the "none" rows reproduce all 9,440 rows of the original exactly. Detrended: share admissible rises from 81% to 98%; median rank correlation of $\phi$ between methods 0.75 (range 0.40 to 1.00); same signal 0.50 | supports obstacle 1, layer 1 |
| Same method with and without detrending | rank correlation of $\phi$ 0.47, same signal 0.28 | **point 5 and point 6: detrending moves the per stock picture more than switching residualization does** (supports layer 2 as a source of inconsistency, next to layer 1) |

**What this rules out, and what it leaves open.** For this one environment design, detrending does not create an operating conditions effect that stands out from the null. That leaves open the other formulations of the operating conditions idea (the heterogeneity design in §8 tests some). It cannot tell "no information in the features" apart from "information that cancels when pooled".

## 3. Phase 3: power check

*Synthetic markets via `simulate_market`, with OU ($\phi = 0.9$) planted in 20% of stocks. They have the CRSP number of stock days, use the true residual (a perfect residualization, so an upper bound on power), and go through the same e8 statistics and a sign flip test with 19 flips.*

| What | Key number | For narrative.md |
|---|---|---|
| False positive rate (no planted skill) | pooled 6.7%, persistence 13% (30 simulations each; nominal 5%) | calibration acceptable |
| Pooled skill, D2 (a) | detected 60% at an OU share of 0.2 (excess 0.004 skill units), 100% at 0.4 (excess 0.009) | gives the size bound |
| **Size bound** | an excess pooled skill of about **0.006 skill units (about 3.3 null sds) or larger would have been detected with probability about 0.8** (interpolated). In CRSP's own null spread (sd 0.0024) the same z is about 0.008. | bound for obstacle 2 |
| **Persistence (the per stock statistic)** | **never detected**, even at an OU share of 0.4 (13%, the false positive rate) | **the e8 statement "persistence same as null" carries no evidence about per stock skill of this kind** |
| CRSP, the same test, 5 settings | pooled skill real **below** the null in every setting: $z = -2.2$ (D2 a, W 60), −1.6 (D2 b), −4.1 (no detrending), −8.4 and −9.1 (W 252, H 21). Persistence above the null with $p = 0.05$ (the smallest possible with 19 flips) in 3 of 5 settings ($z$ 2.0 to 3.3), not in the main one ($z = 1.3$, $p = 0.15$). | **contradicts "behaved the same as the null"**: OU does worse on real residuals than on flipped ones |
| D2 (b) power curve | not available: the run was stopped by Claude Code because the machine ran low on memory while the session was idle. Not restarted; it can be rerun on request (`bash narrative/power_runs_synthetic.sh`, D2 (b) part, about 50 minutes). | |

**What this rules out, and what it leaves open.**
* It makes a pooled OU skill excess of 0.008 or more on CRSP unlikely.
* It does not make per stock skill that shows up only as persistence unlikely: that test has no power here.
* "OU worse than the null" fits structure the null removes (short term continuation, drift, leakage). It does not separate those; T3 and T6 below speak to drift and leakage.
* Untested: power for skill that switches on and off over time (episodes) rather than a constant planted OU.

## 4. Phase 4: the checks on your own work (point 4 and §10)

### 4a. The pairs ML layer (your `run_models_all_pairs.py`)

| What | Key number | For narrative.md |
|---|---|---|
| One day reversal baseline, same folds (as asked) | AUC 0.33 to 0.34 (pooled 0.19 to 0.21): far *below* 0.5 | changes F1 |
| Why | the layer's target is the change of $\log a - \beta_t \log b$ with a daily rolling $\beta_t$. About 75% of its variance (74% at 252 days, 78% at 504) is the daily change of the hedge ratio times the log price; lag one autocorrelation 0.62 to 0.69 | changes F1 |
| "Tomorrow moves like today" | AUC 0.66 to 0.67, at least as good as LightGBM (0.63 to 0.65) in 55% to 57% of folds | changes F1: the reported AUC of about 0.6 to 0.7 is mostly the rolling hedge ratio, not the spread |
| On the tradable return (hedge fixed over the day) | one day reversal AUC 0.54; with hedge ratio 1, 0.53. Your q_t and meta-gate experiment (hedge ratio 1, other folds) reached 0.546 | the meta-gate result stands; its base AUC is about what a one line reversal gives |
| Early stopping | the layer's LightGBM uses the test fold as its early stopping set, which can only raise its test AUC; the logistic regression does not | a weakness of the original evaluation |

**What this rules out, and what it leaves open.** It makes it unlikely that the AUC of 0.6 to 0.7 reflects predictable spread moves; it is largely the mechanics of the hedge ratio. It leaves open whether a fixed hedge layer has a small edge over the one line reversal (0.546 against 0.533, on different folds, untested for significance).

### 4b to 4f and 4. The PoC (`Desktop/Never give up`)

*Scope: the 381 public Fama-French portfolio windows (126 days, every 5 days, 1990 to 2026), rebuilt with your functions; they reproduce your parquet exactly. Your CNN weights. Beyond-window: the window's fit frozen, one step forecasts over the next 21 days.*

| What | Key number | For narrative.md (point 4: §5, §6, §10 row D) |
|---|---|---|
| 4b: the label is a function of the input | max absolute label difference under shift, positive scale, linear trend and z-scoring: $10^{-11}$ (3,048 windows); from the stored z-scored stock series: $9 \times 10^{-8}$ (5,000 windows, float32 rounding) | **changes §6**: "label on the detrended window, network on the raw window" is not a separation. The label is an exact function of the CNN's input, so the network can learn the fit itself (the risk §6 describes). |
| 4c: the label on pure noise | random walks pass 0.03 in 61% (60 days), **27% (126 days)**, 3% (252 days); a planted linear trend changes no label (max difference 0); real windows pass in **25% (portfolios) and 22% (stocks)**, with medians 0.017 and 0.015 against 0.018 for random walks | **the label distribution of your real windows is that of pure random walks** |
| 4c: never negative in MSE? | not quite: negative in 0.2% to 0.5% of random walk windows, only through the clip at 0.999 (when the estimate is above 0.9995); the MAE label is negative in 7% to 9% | corrects the premise |
| 4: beyond the window | mean OU gain after the window $-0.100$ (H 21), OU better in 36% of windows; CNN score against it: Spearman $-0.050$ (yearly se 0.015), null $-0.103$ | supports "no predictive power beyond the window", but sharper: see 4e |
| 4e: deciles | the higher the CNN score or the label, the **worse** OU does after the window: from −0.07 (bottom decile) to −0.17 (top decile); the null shows the same shape (−0.07 to −0.22) | **changes the wording**: a good in-window fit predicts a worse fit after, mechanically. Real is slightly less bad than the null in the top deciles (−0.17 against −0.22, intervals not overlapping). |
| 4d: positive control | the same measurement sees reversion: OU better after the window in 68% of windows at $\phi = 0.8$ against 39% at $\phi = 1$; mean gain +0.013, −0.026, −0.053, −0.076, −0.089 for $\phi$ = 0.80, 0.90, 0.95, 0.98, 1.0. Label and CNN rank windows by $\phi$ (Spearman 0.55, AUC 0.76 for $\phi \le 0.95$ against the random walk) | **size bound**: your real portfolio windows (−0.100, label 0.019) sit at the random walk end ($\phi = 1$: −0.089, label 0.021). A population of windows with $\phi \le 0.95$ would have shown a mean of −0.053 or better. |
| 4f: an honest label | fit on the first 100 days, score the last 26: mean −0.16, positive in 30% (null 31%). It ranks the future slightly better than your label (Spearman +0.05 against +0.03 at H 5), but the null does the same or better (+0.07) | the gain is mechanical, not reversion |
| Route export | 16 aggregate files of your work in `results/narrative/route/` (no prices, per pair rows only as counts and means) | |

**What this rules out, and what it leaves open.**
* It makes it unlikely that the CNN's AUC of 0.987 reflects anything beyond recomputing a deterministic function of its input. It also makes it unlikely that the "admissible" windows of your PoC were rarer than among random walks.
* It leaves open why real windows are slightly less bad than the null at high scores. Real reversion and the drift the null removes are both possible; a drift preserving null would separate them, and it was not run.
* The stock windows (Yahoo) were checked only through the label, not beyond the window.

## 5. Detrending (T0 to T6, point 5)

| What | Key number | For narrative.md (point 5: §1 layer 2, §6 first bullet, §8) |
|---|---|---|
| T0 | `simulate_market` has drifting loadings; it has no factor mean, and it does not residualize. Added in `narrative/trend_analysis.py` without changing the package | |
| T6d: calibration | CRSP market betas, yearly change net of estimation noise: sd 0.32, matched by a synthetic loading drift of 0.026 per day. The OLS standard errors understate noise under fat tails, so this is an upper estimate. The monthly change of the rolling beta (your suggestion) is mostly estimation noise (0.03 with or without drift), so it was not used. | |
| T1: spurious drift (synthetic, pure OU residuals, zero true drift) | estimated residualizations add slope variance over the oracle of +36% to +41% with no loading drift, +55% to +63% calibrated, +105% to +112% at twice that. A factor mean adds nothing. The PCA pipeline shows a small constant drift of −0.00013 per day (the Jensen term of log residuals). | supports "estimation alone creates drift" in synthetic data |
| T1: planted alpha | the oracle sees it (0.0005 per day); **the pipeline removes it entirely**, because its rolling mean absorbs a constant alpha | new: a true constant drift is invisible in these residuals |
| T2: what the trend does to $\phi$ (true 0.9, $W = 60$) | bias: no trend −0.05, fitted trend −0.11, demeaned −0.07; sd largest with the trend (0.094); random walks admissible 77% (no trend), 97% (trend), 99% (demeaned) | **contradicts "detrending is needed"** for data like this: it adds bias and lets random walks pass |
| T3: CRSP, trend larger than noise? | share of real windows with a trend slope beyond the null's 95th percentile: **3.5%** (90% CI 3.4 to 3.6) at $W = 60$, **2.7%** (2.6 to 2.8) at $W = 126$, against 5% by construction; variance ratio 0.86 and 0.79. Random walk null: the same. | **contradicts point 5 on CRSP**: real window trends are smaller than noise, not larger |
| T4: in-window loadings | with the factor basis fixed over the window, lagged loadings give 5.0% (excess 0.0); in-window loadings 6.2% to 6.8%; with an intercept 0% by construction. The pipeline's own residuals (daily refit, log): 3.4% | no excess to remove; the shrinkage below noise comes with the daily refit or the log residual, not with the fixed basis (a finding to check, not a conclusion) |
| T5: every fix is detrending | algebra in the `trend_analysis.py` docstring (demeaned returns and an intercept both remove the line through the endpoints). On CRSP windows: $\phi$ correlation, trend against demeaned 0.82 (mean difference −0.036); demeaned against in-window loadings with intercept 0.49 (mean difference −0.004); in-window loadings without intercept against the trend 0.28 | the fixes agree on the level of $\phi$ only when they remove a line; per window they differ a lot |
| T6a: residual on market plus 3 PCs | drift contribution sd 0.63 (real) against 0.59 (null), in units of the window's residual sd times $\sqrt W$; correlation with the drift 0.04 against 0.00 | small |
| T6b: aggregate excess | mean square of the standardized drift: real 0.88, null 1.02, excess −0.15 (90% CI −0.17 to −0.12) | no systematic part; the opposite sign |
| T6c: fingerprint | drift on (prior beta − 1) times the cumulative market return: −0.18 (95% CI −0.26 to −0.11), null +0.04 (−0.01 to 0.08). It explains **0.23%** of the drift variance (null 0.01%). | **evidence for leakage**, but it is tiny |

**What this rules out, and what it leaves open.**
* On CRSP PCA residuals, it makes it unlikely that window trends are larger than noise, or that leakage drives them. There is evidence of a leakage fingerprint, but at 0.23% of the drift variance it is not what makes detrending matter.
* If the trends are mostly noise and not leakage, then on these residuals detrending fits noise and costs (T2). That runs against §1 layer 2 and §8 as written, for the CRSP pipeline.
* It leaves open your PoC data: FF5 residuals of Yahoo stocks, and Fama-French portfolios that are excess returns and not residualized, so they carry the equity premium. There drift may be real; this was not tested here.
* It cannot separate "no drift" from "drift masked by reversion", since the sign flip null removes both; the variance ratio below 1 says reversion or the residualization's daily refit dominate.
* Untested: a drift that changes over time, which the rolling mean would not absorb.

## 6. Residualization consistency (R0 to R3, point 6)

*Burst day, changed from your example before any result: the 504 day 80th percentile of 21 day market vol **and** at least 1.5 times its 504 day median, because the percentile alone flags about 20% of days even when volatility is constant. "After burst" means a burst day 21 to 63 days before the window end, so with $W = 60$ part of the burst lies inside the window.*

| What | Key number | For narrative.md (point 6: §1 layer 1, §2 item 2, §10 "Now") |
|---|---|---|
| R0: the existing evidence | Marchenko Pastur count 16 to 20 (median 18); eigengap 2 to 3; Ahn Horenstein 1; Bai Ng 3 to 6; Onatski 1 to 4; decorrelation keeps improving up to $k = 200$ with no turning point; between methods, detrended rank correlation of $\phi$ 0.75 (0.40 to 1.00), same signal 0.50 | supports "no rule picks $k$" and "methods disagree per stock" |
| R1: same conditions now, different history (CRSP) | $\phi$ after a burst against after calm: −0.0064 (90% CI −0.0082 to −0.0047), with size, beta and sector controls −0.0056; null −0.0008 (X 20) and −0.0022 (X 60). Residual vol +0.005 in real and null alike. Trend slope: no difference. | **evidence for a history dependence of $\phi$**, but small: about 0.05 of the spread of $\phi$ across stocks |
| R2: agreement after stress (CRSP) | rank correlation of $\phi$, after burst minus after calm: PCA 18 against market −0.014 (null −0.009); PCA 6 against market −0.021 (null −0.012); PCA 18 against PCA 50 +0.010 (null +0.007); same signal changes within ±0.015, also in the null | **no evidence that methods disagree more after stress** beyond the null; the claim narrows to "methods disagree, but not more after stress" |
| R3: synthetic, planted regime change | oracle: no history dependence ($\phi$ −0.001, CI covers 0); estimated methods: −0.002 to −0.006 in $\phi$, +0.009 in the trend slope for the market method. Agreement drops after bursts (oracle against market 0.73 to 0.57), but the null drops nearly as much (0.74 to 0.62). | the design detects history dependence where it is planted, and shows how much of the agreement drop is volatility scale |

**What this rules out, and what it leaves open.**
* It makes it unlikely that stress periods make the residualizations disagree much more than calm ones (CI width about ±0.01 in rank correlation).
* It leaves open disagreement that does not depend on regime; R0 shows that disagreement is large anyway.
* It cannot separate a history dependence caused by the residualization from one in the stocks themselves on real data; only R3 does that, in synthetic data.
* Untested: other regime definitions, and $k$ chosen per period.

## 7. Contradictions with narrative.md, plainly

1. **Obstacle 2 (§1), not one of points 3 to 6.** The claim is "behaved the same on real spreads as on spreads whose reversion was removed". On CRSP, OU's pooled skill is significantly *worse* on real residuals than on the null, in every setting tested, and per stock persistence is slightly *higher* in 3 of 5 settings. The per stock persistence test has no power against planted OU of up to 40% of the variance in 20% of stocks.
2. **Point 5 (§1 layer 2, §8).** The claim is "fitting OU to a window almost always needed detrending". On CRSP PCA residuals, window trends are smaller than noise (T3). Leakage is detectable but explains 0.23% of drift (T6c). Detrending adds bias to $\phi$ and lets 97% of random walks pass (T2). This holds for the CRSP pipeline, not necessarily for your PoC data.
3. **Point 4 (§6, the PoC safeguard), and point 5 (§6 first bullet).** "Label on the detrended window, network on the raw window" is not a separation: the label is an exact function of the network's input (4b). That strengthens the risk §6 itself describes (the network can redo the small fit).
4. **Point 4 (§5 "what came out", §10 row D).** Not just "no predictive power beyond the window". A higher in-window score goes with *worse* OU after the window, and the null shows the same; and your real windows' labels are distributed like those of random walks (4c).
5. **§10, the pairs ML layer (F1 in code_review.md), not in narrative.md yet.** The AUC of about 0.6 to 0.7 is mostly the rolling hedge ratio's change, not the spread (4a).

**Point 3 (heterogeneity)** is not tested yet; the pre-registered design is in §8. **Point 6 (layer 1)** is supported by R0 and the dependence rerun, refined by R2 ("methods disagree, but not more after stress").

## 8. Designs waiting for your approval (nothing run)

* `narrative/heterogeneity/DESIGN.md`: H1 to H6, with 12 primary endpoints on CRSP and 6 on your pairs (Holm), and the test period kept closed. Your GMM inputs (`snapshots/feature_snapshots.parquet`) are used as they are.
* `narrative/route/HMM_DESIGN.md`: three decisions for you (D-H1 step 21 or 63, D-H2 local mean window, D-H3 the HMM's variance formula), the definition of "robust", and BH across the 45 pairs.

## 9. Questions

1. *(answered: the mapping of points 3 to 6 is at the top.)*
2. Approve or change `heterogeneity/DESIGN.md`.
3. Approve or change `route/HMM_DESIGN.md`, in particular D-H1 (your message says 21 days, `hmm_level.py` has 63).
4. The power check used the true residual (an upper bound). Should a version through the PCA residualization be added, at a smaller size?
5. Point 4c showed your real PoC labels look like random walk labels. Do you want the drift preserving null for the PoC (4e's open point) before the notebooks?
