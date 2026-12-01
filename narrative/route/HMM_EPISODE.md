# The regime model episode, rerun as a clean experiment

*Written by Claude, 2026-11-29, on the design approved the same day (`HMM_DESIGN.md`, decisions and changes logged there before any Step 2 result). Your model: `Cointegration-Algorithm/scripts/hmm_level.py` (16 April 2026), used unchanged through `narrative/route/hmm_lib.py`. Aggregates in `results/narrative/route/hmm_*.csv`.*

**Scope:**
* your Yahoo pair data, 2006 to 2024;
* the 45 pairs that pass your static cointegration screen;
* one step ahead density forecasts of the spread level;
* walk-forward with 504 training days and a 63 day step (the step `hmm_level.py` ran with);
* log score and a corrected CRPS;
* Diebold Mariano per pair, Benjamini Hochberg at 10% across the 45 pairs.

## Step 1: the original run (no rerun)

**Hedge ratios** (`hmm_step1_hedge.csv`). The original used a hedge ratio of 1.

| Pair | Screen estimate | Rolling 504 day Engle Granger: median (10th to 90th percentile) |
|---|---|---|
| EQR/ESS | 0.85 | 0.95 (0.46 to 1.11) |
| CPT/MAA | 0.88 | 1.03 (0.66 to 1.35) |
| COP/DVN | 0.17 | 0.56 (0.07 to 0.99) |

Only EQR/ESS passes the static screen.

**Level following** (`hmm_step1_level_following.csv`, figures `hmm_level_following_<pair>.png`):
* In CPT/MAA the OU states' equilibria track the training trend's end level (correlation 0.64 for state A, −0.60 for state B).
* In COP/DVN moderately (0.29 to 0.38).
* In EQR/ESS hardly (0.01 to 0.22).

**CRPS: a bug** (`hmm_step1_crps.csv`).
* The mixture formula in `hmm_level.py` (and in `hmm_phase1.py` and `hmm_nh_level.py`, and through an import in `run_walkforward_nh.py`) adds each component's full CRPS and then subtracts the spread term again. It is wrong even for one Gaussian: −0.295 where the true value (Monte Carlo) is 0.269.
* The stored HMM CRPS is negative in 40% to 51% of folds, and its mean is 5% to 8% of the AR(1)+GARCH CRPS. So the HMM's "much sharper CRPS" was an artifact.
* The corrected closed form matches Monte Carlo to within 0.001 (tested).
* `emission_models.py` (the junk state comparison) uses a correct mixture CRPS.

## Step 2: the clean rerun

**Pairs.** The screen lists 45 rows but 44 distinct pairs: GOOG/GOOGL appears twice (two tables, 2014 to 2025 and 2014 to 2026). Both write the same output file, so it was computed once.

**Replication.**
* On EQR/ESS, the only original pair that passes the screen, the rerun reproduces your 16 April HMM log scores exactly: fold means correlate 1.000, maximum difference 0.000.
* AR(1)+GARCH differs slightly (correlation 0.999), because `fit_garch` draws its starting values from an unseeded generator.
* CPT/MAA and COP/DVN are not in the 44 (they fail the screen); they ran only in the 21 day check.

**Main result** (63 day step, `hmm_summary.csv`, `hmm_verdicts.csv`). The table shows the share of the 44 pairs where the HMM is significantly better (BH 10%), with its 90% interval, and in brackets the median lift.

| Baseline | Log score, hedge ratio 1 | Log score, Engle Granger | CRPS, hedge ratio 1 | CRPS, Engle Granger |
|---|---|---|---|---|
| AR(1)+GARCH | 91% (81% to 96%) [0.059] | 89% [0.050] | 45% [0.0001] | 45% |
| + linear trend | 93% [0.071] | 86% [0.052] | 84% | 64% |
| + 63 day local mean | 86% [0.053] | 75% [0.040] | 23% | 7% |
| best AR, chosen on the first half | 73% [0.049] | 36% [0.042] | 27% | 9% |
| random walk + GARCH | 77% [0.049] | 68% [0.032] | 7% | 2% (worse in 18%) |

* **Robust in log score,** by the pre-registered rule: criteria 1 and 2 hold in both variants, for the HMM as coded and with the corrected variance. Criterion 3 is not evaluable.
* **Not drift following:** the lift against the trend and local mean baselines is as large as against plain AR(1)+GARCH.
* **In CRPS, almost no gain:** median lifts near zero, and against the random walk the HMM is better in only 2% to 7% of pairs.
* The pre-registered rule flags the CRPS result for the Engle Granger variant as "drift following" (the local mean baseline erases the small CRPS lift there).

**What this rules out, and what it leaves open.**
* Within this scope (44 screened Yahoo pairs, daily, one step ahead), it makes it unlikely that the HMM's log score advantage comes from following the drift: it survives trend and local mean baselines, an estimated hedge ratio, and the corrected variance.
* It leaves open where the advantage comes from. The log score rewards a better shape of the predictive distribution (variance regimes, heavy tails); the CRPS, which weighs where the distribution is centred, shows almost nothing.
* A single regime model with heavy tails (a Student t AR(1)+GARCH) was not in the pre-registered set and could take much of the log score gain.
* **The 21 day step** (secondary, the three original pairs EQR/ESS, CPT/MAA, COP/DVN, both variants): the same picture. In log score the HMM is significantly better than every AR(1) baseline and the random walk in all 3 pairs (median lifts 0.06 to 0.09), and than the best AR baseline in 2 of 3. In CRPS it is better than the random walk in none of the 3. So the refit frequency does not change the verdict.

**What this says about why the regime route was dropped.** The earlier conclusion "the fit did not hold consistently" does not describe this rerun. Across 44 pairs, the regime model gives a consistently better predictive *density* than single regime models, and that is not drift following. But it does not forecast *where the spread goes* better than a random walk (CRPS), and that is what a mean reversion trade needs. A fairer summary for §10 C: the regimes captured the spread's changing volatility, not a usable pull back to equilibrium. Part of the earlier enthusiasm also rested on a CRPS that was computed wrongly (Step 1).

## Step 3: split sample rerun, after the look-ahead finding (Rerun 3)

*Run on 30 November 2026 to the design written before it ran (`HMM_DESIGN.md`, "Rerun 3", R3-1 to R3-10). Aggregates: `results/narrative/route/clean_screen.csv`, `clean_pairs.csv`, `clean_screen_events.csv`, `hmm3_summary.csv`, `hmm3_per_pair.csv`, `hmm3_rule.csv`, `hmm3_nu.csv`.*

**Why.** The 44 pairs of Step 2 were selected by a screen that used every test day. The candidate list itself also came from a whole period search: the 295 pair tables were built from `go_signals_summary.txt` (5 November 2025), which kept a within industry pair if it passed a correlation and ADF/KPSS check at any date from 2006 to 2024.

**The clean screen.**
* Candidates: every pair within each of your 22 industry datasets, 413 pairs (no hand added pairs such as MCD/YUM or GOOG/GOOGL).
* Eligible (at least 504 common days in 2006 to 2014 and at least 567 from 2015): 352.
* Passing your screen (same functions and thresholds) on **2006 to 2014 only**: 45.
* Dropped: CTRA/FANG (screen hedge ratio 0.18) and AEM/NGD (hedge ratio 0.04; NGD excluded explicitly, R3-5). No pair was dropped for stale prices (at most 2.8% unchanged days) or a data error in the screen period.
* **The test set: 43 pairs.** 14 of the old 44 are among them; 23 of the old 44 fail the clean screen, 4 have too little history before 2015, 2 were never industry candidates, 1 (AEM/NGD) is dropped.

**Data notes.**
* The per ticker tables hold rows with a close of 0 on US market holidays from 2018 on (41 to 56 per ticker); they are dropped (logged in the design before any model ran). The pair tables of Step 2 did not contain them.
* Large moves in the test period, listed and not used for selection (R3-5): SITC on 2024-09-23 (−1.21 in log terms, not reversed, likely its spin-off) and 2018-01-31 (+0.45), which enter KIM/SITC; CRK on 2016-01-25 (−0.48, reversed the next day), which enters CRK/RRC; PCG in 2018 and 2019 (its bankruptcy), which enters IDA/PCG, PCG/PNW and PCG/XEL.

**Folds.** Data from 2015-01-01; the first 504 days train the first fold, so test days run from early 2017 to the end of 2024 (August 2025 for the oil and gas pairs), about 32 folds per pair and spread. 86 tasks, no failed fold.

**Result** (63 day step; share of the 43 pairs where the HMM is significantly better, BH 10%, with its 90% interval; median lift in brackets):

| Baseline | Log score, hedge ratio 1 | Log score, screen hedge ratio | CRPS, hedge ratio 1 | CRPS, screen hedge ratio |
|---|---|---|---|---|
| AR(1)+GARCH | 65% (53% to 76%) [0.055] | 53% (41% to 65%) [0.066] | 28% | 14% |
| + linear trend | 79% | 77% | 72% | 51% |
| + 63 day local mean | 70% | 53% | 23% | 21% |
| best AR, chosen on the first half | 72% | 70% | 53% | 28% |
| random walk + GARCH | 58% | 53% | 14% (worse in 12%) | 12% (worse in 16%) |
| **Student t AR(1)+GARCH (new)** | **0% (0% to 6%)** [−0.024], worse in 12% | **0% (0% to 6%)** [−0.023], worse in 7% | 0% | 0% |

The Student t degrees of freedom have a median of 6.4 (hedge ratio 1) and 6.8 (screen hedge ratio) across folds: the spreads' daily changes are heavy tailed.

**Verdict under the rule (R3-9).** A pair counts if the HMM beats both AR(1)+GARCH and the Student t AR(1)+GARCH after BH: **0 of 43 pairs in both spreads. The log score claim does not survive.** The corrected predictive variance gives the same result (0 pairs against the Student t, median lift −0.017).

**What this rules out, and what it leaves open.**
* *Less likely:* that the HMM's log score advantage comes from regimes. On pairs chosen without look-ahead, a single regime model with heavy tailed errors matches and slightly beats it in every pair. *Also less likely:* that the advantage over Gaussian AR(1)+GARCH came from the look-ahead selection; it is still there (65% and 53% of pairs).
* *Cannot distinguish:* whether a regime model with Student t states would add anything beyond heavy tails (not in the pre-registered set).
* *Still true:* no CRPS gain over a random walk.
* *Scope:* 43 pairs from your industry datasets (hand chosen tickers), Yahoo prices, daily data, 2017 to 2024.

**What this says about the route.** Step 2's reading ("a better density, not a better point forecast") narrows further: the better density was heavy tails, which one Student t model captures without regimes.
