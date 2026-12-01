# The CNN on CRSP residual spreads, target 2: report

*Written by Claude on 1 December 2026, after the run. Design and decision rule: `DESIGN.md`, "Target 2" (recorded before any computation with the target), including Thies's override of precheck 4b, recorded before training. Prechecks: `PRECHECKS.md`, "Target 2". Code: `build_t2.py`, `train_t2.py`, `report_t2.py`, run by `run_t2.sh`. Aggregates: `results/narrative/cnn_crsp/v2/t2_metrics.csv`, `t2_differences.csv`, `t2_verdict.csv`, `t2_train_{real,sign_flip}.json`. Figure: `results/narrative/evidence/E1_cnn_target2.png`. Per window predictions stay private in `outputs/narrative/cnn_crsp/v2/`. Runs: `narrative/RUNS.md`, 1 December 2026.*

## What was run

* **Windows:** CRSP residual spreads ($k = 18$ PCA, point in time top 25%), 126 days every 20 days, fit days 1 to 116, demeaned on the fit days, no detrending; the 8 $\sigma_{\text{pre}}$ jump filter and the half life under 10 days screen on the fit days.
* **Target:** the closure over the next 10 days in $\sigma_{\text{pre}}$ units,
$$y = \frac{|\tilde Y_M| - \tfrac{1}{10}\sum_{k=1}^{10} |\tilde Y_{M+k}|}{\sigma_{\text{pre}}}.$$
* **Model:** the volatility aware CNN, one horizon, two trainings: real CRSP and the sign flip null. Huber loss ($\delta = 1$) on the target clipped to its training 1st to 99th percentiles and divided by its training sd; early stopping on the validation loss, patience 3, at most 30 epochs.
* **Baselines:** (1) the closure baseline $\frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(1 - \tfrac{1}{10}\sum_{k=1}^{10}\hat\phi^{k}\right)$, no training; (2) the four window features ($\hat\phi$, hit rate, zero crossings, $|t_b|$), linear regression on the training windows.
* **Evaluation:** test stocks, windows from 2019; Spearman rank correlation with $y$; 90% intervals from 2,000 bootstrap resamples of the 84 test months, real and null drawn with the same months.

## Counts and training

| | Real | Sign flip |
|---|---|---|
| windows (126 days every 20 days, 252 days of history) | 251,105 | 251,105 |
| pass the jump filter | 221,885 | 221,813 |
| also pass the half life screen | 60,764 | 51,690 |
| training (stocks) | 30,194 (1,336) | 25,216 (1,324) |
| validation (stocks) | 840 (103) | 777 (102) |
| **test (stocks)** | **1,615 (103)** | **1,321 (100)** |
| epochs run (best epoch) | **10 (7)** | **12 (9)** |
| validation rank correlation | 0.258 | 0.291 |

The rest of the screened windows fall outside the time split (for example training stocks after 2014). Each training took about 20 s, with a peak of 1.4 GB.

## Results

**Rank correlation with the target on the test windows** (90% intervals):

| Predictor | Real | Sign flip null | Real minus null |
|---|---|---|---|
| CNN (volatility aware) | 0.344 (0.305 to 0.381) | 0.255 (0.208 to 0.301) | **+0.089 (+0.033 to +0.145)** |
| closure baseline | 0.344 (0.309 to 0.379) | 0.226 (0.176 to 0.275) | +0.118 (+0.060 to +0.176) |
| four window features | 0.087 (0.044 to 0.130) | 0.049 (0.002 to 0.096) | +0.039 ($-0.024$ to +0.101) |
| CNN, partial given trend strength | 0.343 (0.306 to 0.380) | 0.256 (0.211 to 0.301) | **+0.088 (+0.033 to +0.144)** |

**CNN against the baselines:**

| Comparison | Difference |
|---|---|
| CNN minus closure baseline, real | $-0.001$ ($-0.025$ to +0.023) |
| CNN minus closure baseline, null | +0.029 (+0.004 to +0.054) |
| CNN minus four features, real | +0.256 (+0.211 to +0.301) |
| CNN minus four features, null | +0.206 (+0.153 to +0.260) |

The target itself: mean $-0.54$ on real against $-0.71$ on the null; share positive 0.364 against 0.308.

## The decision rule

| Condition | Holds |
|---|---|
| 1. beats both baselines on real data | **no**: beats the four features, not the closure baseline |
| 2. real minus null above 0 | yes (+0.089, +0.033 to +0.145) |
| 3. condition 2 given trend strength | yes (+0.088, +0.033 to +0.144) |

**The CNN does not count as finding residual structure.** It fails condition 1.

**Does it beat the closure baseline? No.** On real CRSP it matches it (difference $-0.001$, interval $-0.025$ to +0.023), as it did on the positive control. On the null it beats it slightly (+0.029), so what it learns beyond the closure baseline is the null's mechanics, not reversion. Everything the CNN finds on real data is already in two numbers from the fit days: the gap at the last fit day and $\hat\phi$.

## What the numbers say beyond the rule

* **On the closure target, real clearly beats the null on CRSP.** The earlier CRPS based OU comparisons gave about zero or negative real minus null gaps (`final_narrative.md` A2). Both the CNN (+0.089) and the closure baseline without training (+0.118) rank the 10 day closure better on real residual spreads than on their sign flips, and controlling for trend strength changes nothing. The target is also less negative on real data: spreads come back more often (36% against 31% of windows).* **What this does not settle.** The sign flip destroys every serial dependence of the daily residual, not only OU reversion. A negative autocorrelation of daily residual returns at short lags (bid ask bounce, one day reversal) would also make gaps close more often on real data and make the closure baseline work better there. This run cannot tell a slow OU pull from short lag reversal. It also cannot tell whether the effect is per stock or common to all stocks in the same weeks, as cross sectional short term reversal is (A5). Neither was checked here.
* **Scope:** 1,615 test windows of 103 stocks, from 2019, only windows passing the half life under 10 days screen (about a quarter of the windows); one horizon (10 days), one input set. The test was opened once.

## What was not done

Only the volatility aware model at $H = 10$ (as instructed); no other inputs or horizons, no AUC, no figure beyond the one above. `final_narrative.md` is not edited.
