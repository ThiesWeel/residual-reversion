# The CNN on an out-of-sample target: design

*Written by Claude on 30 November 2026, on your instructions of the same day, before any code of this experiment ran. Changes after this point are logged at the end with their date, and before any result they could be tuned to.*

## Why this experiment

Your proof of concept was stage one of a staged plan: first detect windows where OU fits, then move to a target on a future horizon (your design notes: "evaluate predictive adequacy, not in-sample fit"). The CNN's in-window result alone does not support the plan: its label is an exact function of the window (E1, 4b), and a plain AR(1) fit computes it. So far, "out of sample failed" rests only on a correlation between the in-window score and the gain after the window (E1, the deciles). This experiment closes that gap: it trains the CNN on the out-of-sample target itself and compares it with two baselines and with the same pipeline on the sign flip null.

* If it fails, E1 can say: trained on the right target too, it found nothing beyond the null (within this setup).
* If it works, it is a real result, within this setup.

Neither outcome is stated more strongly than that.

## The question

Can a CNN predict, from the first 106 days of a 126 day window, whether a one step OU forecast beats the random walk over the 20 days after them (days 107 to 126)?

## Data and windows

* Your PoC series, rebuilt with your functions through `narrative/poc_lib.py`: the 381 Fama-French portfolios as log indices of excess returns (`ff_portfolio_series`), and the FF5 rolling OLS residual log indices of your 116 stock tickers (`stock_series` in `narrative/poc_drift_null.py`, which reproduces all 86,475 stored stock windows exactly).
* Windows of 126 days every 5 days (`windows_of`), as the PoC slides them. Each window is split: **days 1 to 106** (the input and the fit) and **days 107 to 126** (the target).

## Input

Days 1 to 106 only, z-scored with the mean and sd of those 106 days, then the PoC's three channels (the z-scored series, its first difference, the difference squared; `Phase3Dataset`). The same input in every variant.

## Target

Fit on days 1 to 106 only, then freeze. Twenty one step forecasts over days 107 to 126, each from the actual previous value, OU against the random walk.

* **Primary: relative MAE gain**, the original label's formula on the target days: $(\text{MAE}_{RW} - \text{MAE}_{OU}) / \text{MAE}_{RW}$, with $e^{OU}_k = Z_k - \phi Z_{k-1}$ and $e^{RW}_k = Z_k - Z_{k-1}$ on the series $Z$ detrended as the variant says, the line extended over the target days.
* **Secondary: relative CRPS skill**, $1 - \sum \text{CRPS}_{OU} / \sum \text{CRPS}_{RW}$, with Gaussian forecasts whose standard deviations are frozen from days 1 to 106: $\sigma_{OU}$ the sd of the in-window OU errors, $\sigma_{RW}$ the sd of the in-window random walk errors.

## Three trend variants, each run fully

* **V1, unfiltered (the main result).** The in-window least squares line on days 1 to 106, as the PoC detrends, extended over days 107 to 126; $\phi$ by the PoC's formula on the detrended, demeaned days 1 to 106, clipped to $[0.01, 0.999]$. For V1 the target is exactly `honest_label` of `poc_lib.py` with $m = 106$.
* **V2, realistic trend filter.** V1's fit and target, on the windows that pass a filter computed on days 1 to 106 only, identical for real and null:
  1. the annualized in-window drift $|b| \cdot 252$ ($b$ the line's daily slope, in log units) is at most $\min(0.20,\ 2\,|\mu_{pre}| \cdot 252)$, where $\mu_{pre}$ is the mean daily increment of the series over all days before the window; windows with fewer than 252 days before them are dropped. *Reading:* the 20% cap and the "twice the series' own long-run drift" bound both apply, the smaller one wins, for portfolios and stocks alike;
  2. lines fitted separately on days 1 to 53 and 54 to 106 have slopes of the same sign whose absolute values differ by at most a factor 3.
  Reported: the share of windows passing, real against null, and the filter's false pass rate on simulated random walks, each matched to one real window in length (106 days), daily sd and the window's $\mu_{pre}$ (one simulated walk per real window, seed 7).
* **V3, pre-window drift.** No in-window trend. The drift $\mu$ is the mean daily increment over the 756 days (3 years) before the window; windows without that history are dropped. $Z_k = Y_k - \mu k$, demeaned with its mean over days 1 to 106; $\phi$ as in V1 on days 1 to 106; the target on days 107 to 126 with the same $\mu$ and mean, frozen.

## Split

* Your ticker split: all tickers of both window files, shuffled with seed 42, 80% train, 10% validation, 10% test (`poc_split_sets`).
* Train and validation tickers: only windows whose **last target day** (day 126) is before 2020-01-01. Test tickers: only windows whose **first target day** (day 107) is on or after 2020-01-01. Windows that cross the cutoff are dropped.
* Early stopping on the validation tickers (pre 2020) only; the test set is never used for any choice.

## Models

* **CNN:** your `Phase3CNN`, unchanged (its adaptive pooling takes any input length, so the 106 day input needs no change). Your training settings: batch 512, Adam at $10^{-3}$, a cosine schedule to $10^{-5}$ over at most 30 epochs, Huber loss with $\delta = 0.02$, early stopping with patience 5 on the validation loss, seed 0. **One adaptation:** your target clip $[-0.05, 0.30]$ was set for the in-window label; the out-of-sample target has a different range, so it is clipped to its 1st and 99th percentiles on the training windows of that run. Retrained per variant and per sample (real, null).
* **Baseline 1:** the in-window relative MAE gain of the same AR(1) fit on days 1 to 106 (the variant's own detrending), used directly as the prediction. No training.
* **Baseline 2:** your simple model on your four window features (`phi_clipped`, `hit_rate`, `zero_crossings`, $|$`trend_tstat`$|$, computed on days 1 to 106 as `compute_window_diagnostics` does): logistic regression (balanced classes, as yours) on target $> 0$ for the AUC, and a linear regression on the same features for the rank correlation and $R^2$. Trained on the training windows.

## Null

Every portfolio and stock series is sign flipped (`flipped` in `narrative/poc_beyond_window.py`: every daily increment gets a random sign, seed fixed per series), the windows rebuilt, and everything above (targets, variants, filter, split, the three models) repeated on the null, with its own trained CNN.

## Metrics, intervals and the decision rule

* On the test windows, per variant, model and sample: Spearman rank correlation and $R^2$ of the prediction with the primary target; AUC for target $> 0$; the same for the secondary target (reported, not used by the rule).
* Intervals: 90%, from 2,000 bootstrap draws of the calendar months of the test windows' first target day; real and null are drawn with the same months.
* **Decision rule.** The CNN counts only if, on the test set of V1, (1) its rank correlation with the primary target beats Baseline 1 and (2) beats Baseline 2, each meaning that the 90% interval of the difference (CNN minus baseline) lies above 0, and (3) its real rank correlation beats the same pipeline's on the sign flip null, the 90% interval of the difference (real minus null) above 0. V2 and V3 are judged by the same rule and reported next to V1; the main verdict is V1's.

## Output

Windows, targets and predictions in `outputs/narrative/cnn_oos/` (private: the stock series derive from Yahoo prices); aggregates in `results/narrative/cnn_oos/`; the write-up in `narrative/cnn_oos/REPORT.md`; a part "Trained on the right target" in E1.

## Changes after this note

*(none yet)*

* 30 November 2026, before any run: on your instruction the CNN runs while the HMM rerun continues. Memory guards (no effect on results): windows loaded per variant in float32, memory freed between runs, a check before each run that pauses the CNN if less than 2 GB is free, PyTorch on the GPU with at most 2 CPU threads, the window builder with 2 BLAS threads. Order: V1 real, V1 null, then V2 and V3.
