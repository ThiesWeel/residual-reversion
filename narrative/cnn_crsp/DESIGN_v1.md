# The out-of-sample CNN on CRSP residual spreads: design

*Written by Claude on 30 November 2026, on Thies's instructions of the same day, before any build, training or evaluation of this experiment ran. The only computation before this note: counting the windows the data allows (from which stock days have a residual; no values, targets or results were looked at), to fix the window step. Changes after this point are logged at the end with their date. Code: `narrative/cnn_crsp/`; `narrative/cnn_oos/` is not changed (its functions are imported).*

## Why

The previous run (`narrative/cnn_oos/`) trained mostly on the 381 Fama-French portfolio log indices: 685,610 of its 772,085 windows. Those are cumulated **excess returns**, drifting indices that were never residualized, so they are not the object of an OU or stat arb study, and even its stock-only numbers came from a model trained mostly on portfolios. That run stays as it is and becomes a documented mistake in the narrative. This run asks the same question of the object the project is about: CRSP residual spreads.

## The question

Can a CNN predict, from the first 106 days of a 126 day window of a stock's **residual spread**, whether a one step OU forecast beats the random walk over the 20 days after them (days 107 to 126), better than simple baselines and better than on the same spreads with the reversion removed?

## Data

**Primary: the existing CRSP pipeline's residuals.** `outputs/crsp/residuals_daily_k18.pkl` (written by `scripts/run_reversion_replication.py`): the daily point in time universe (top 25% of US common stocks by market cap at the previous close, delisted stocks included), two stage rolling PCA with $k = 18$, as used by E2 and E6. 6,791 days (1999-01-04 to 2025-12-31), 4,776 PERMNOs, NaN unless the stock is eligible and has a fitted residual. No new residualization.

* **The spread.** The residuals are already exact log residuals, $dY_t = \log(1 + r_t) - \log(1 + \hat r_t)$ (`factor_residuals.py`), so they are cumulated directly, $X_t = \sum_{s \le t} dY_s$, without the PoC's Jensen correction (which `build_log_index` needs because its residuals are simple returns).
* **Stretches.** A stock's maximal runs of consecutive trading days with a finite residual (in the universe, with a return and a fitted value); only stretches of at least 126 days. The spread restarts at 0 in each stretch.
* **Windows.** 126 days every 5 days from each stretch's first day, as the PoC slides them. Counted before this note: 3,076 stocks, 4,806 stretches, 1,187,870 windows. Inputs at float32 are about 0.5 GB per sample, which fits when stored as a memory mapped array and read by rows, so the step stays at 5.

**Secondary (only if time and memory allow after the primary and its sign flip null): CRSP stocks residualized on the five Fama-French factors.** For the same stock days, the daily simple excess return regressed on a constant and the five daily factors (Ken French's library) by rolling OLS over 252 days (at least 200 observations), the residual on day $t$ using the coefficients from the window ending at $t-1$; cumulated with the PoC's `build_log_index` (Jensen correction with a 252 day rolling variance). Then the same pipeline. *Note:* Thies's instruction says "betas from the window ending at $t-1$, as the PoC's build_stock_windows does", but the PoC's `rolling_ols_idiosyncratic` fits on the window ending at $t$ **including** day $t$ (its line `idio[t] = y[-1] - X[-1] @ theta`). The causal version ($t-1$) is used here; the difference is stated in the report. This links the result to the PoC construction and to Blitz et al. (2013, residual momentum on FF residuals).

## Everything else as `cnn_oos` V1 (imported, not copied)

* **Fit on days 1 to 106, then frozen** (`cnn_oos/build.v1_fit`, run 1 constants): the least squares line on days 1 to 106, extended over days 107 to 126; the residual from it demeaned with its days 1 to 106 mean; $\hat\phi = \sum y_{k-1} y_k / \sum y_{k-1}^2$ on days 1 to 106, clipped to $[0.01, 0.999]$.
* **Target:** the relative MAE gain of the one step OU forecast over the random walk on days 107 to 126, $(\text{MAE}_{RW} - \text{MAE}_{OU}) / \text{MAE}_{RW}$, with $e^{OU}_k = Z_k - \hat\phi Z_{k-1}$ and $e^{RW}_k = Z_k - Z_{k-1}$; clipped for training to its 1st and 99th percentiles on that run's training windows.
* **Input:** days 1 to 106 z-scored with their own mean and sd (`zscore_inputs`); channels $(z, \Delta z, \Delta z^2)$, computed per batch on the GPU (the same values as `cnn_oos/train.channels`; only memory differs).
* **Model:** the PoC's `Phase3CNN` unchanged (through `poc_lib.train_defs`); Huber loss $\delta = 0.02$; Adam $10^{-3}$ with a cosine decay to $10^{-5}$ over 30 epochs; batch 512; at most 30 epochs; early stopping with patience 5 on the validation loss; torch seed 0; at most 2 CPU threads; GPU (RTX 3060, 6 GB).
* **Baseline 1:** the in-window relative MAE gain of the same fit on days 1 to 106, used directly.
* **Baseline 2:** the four window features on days 1 to 106 (`phi_clipped`, `hit_rate`, `zero_crossings`, $|$`trend_tstat`$|$): a linear regression (rank correlation, $R^2$) and a balanced logistic regression on target $> 0$ (AUC), trained on the training windows.
* **V3:** no in-window line; the drift $\mu$ is the mean daily increment over the 756 days before the window **within the same stretch** (windows without that history are dropped); $Z_k = X_k - \mu k$ demeaned on days 1 to 106; $\hat\phi$, target and Baseline 1 as V1 (`cnn_oos/build.v3_fit`). V2 (the trend filter) is not run.
* **Trend strength** per window, for the partial correlation (as `cnn_oos/analysis.py`): $|t|$ of the in-window slope, and $|b| \cdot 106 / \sigma$ with $\sigma$ the sd of the daily increments on days 1 to 106.

## Split: by stock, never by window

* All PERMNOs with at least one window, sorted, shuffled with `numpy.random.default_rng(42)`, split 80% train, 10% validation, 10% test.
* **Train:** train stocks, windows whose last day (day 126) is on or before 2014-12-31.
* **Validation (early stopping only):** validation stocks, windows whose target days lie in 2015-01-01 to 2018-12-31 (day 107 on or after 2015-01-01, day 126 on or before 2018-12-31).
* **Test:** test stocks, windows whose first target day (day 107) is on or after 2019-01-01.
* Windows whose target days cross a boundary, and windows of a stock outside its own period, are dropped.
* **This opens the project's closed test period (2019 onward) once, for this pre-registered test only.** Nothing else is fitted or tuned on it, and the test set is used for no choice.

## Nulls: each repeats data, training and evaluation in full

1. **Sign flip (primary).** Every daily residual $dY$ of every stock gets an independent random sign (seed per PERMNO), then the spreads, windows, targets, split, three models and evaluation are rebuilt and rerun. It keeps every move's size and timing (volatility clustering, fat tails) and removes direction (reversion, drift, autocorrelation).
2. **Drift preserving (if time allows, V1 only).** Per stretch, $\mu_t$ the centered 252 day rolling mean of $dY$ (at least 126 days, filled at the ends); increments $\mu_t + s_t (dY_t - \mu_t)$ with random signs $s_t$ (as `poc_drift_null.drift_preserving`, per stretch). Keeps slow drift, removes reversion.
3. **Block sign flip, 5 day blocks (if time allows, V1 only).** One random sign per block of 5 consecutive days, blocks aligned to each stretch's first day. Keeps dependence inside a week, removes it across blocks.

Nulls 2 and 3 also test the open hypothesis from `cnn_oos/REPORT.md` on why the sign flip null was easier for the CNN: if it was because the sign flip removes drift and short lag autocorrelation, the CNN should find these nulls about as hard as real data.

## Evaluation

* On the test windows, per variant, model and sample: Spearman rank correlation and $R^2$ of the prediction with the target; AUC for target $> 0$ (the logistic model for Baseline 2).
* **Partial rank correlation given trend strength:** the CNN's rank correlation with the target after regressing the ranks of both on the ranks of $|t|$ and $|b| \cdot 106/\sigma$ (linearly, with a constant), on real and null.
* **Intervals:** 90%, from 2,000 bootstrap draws of the calendar months of the test windows' first target day (seed 0); real and null are drawn with the same months.
* Reported: the number of training, validation and test stocks and windows, per sample and variant.

## The decision rule (fixed here)

On the primary data, variant V1, the CNN counts as **finding residual structure** only if all three hold:

1. **It beats both baselines on real data:** the 90% intervals of (CNN minus Baseline 1) and of (CNN minus Baseline 2, linear) in Spearman rank correlation both lie entirely above 0.
2. **Real beats the sign flip null:** the 90% interval of (CNN on real minus CNN on the sign flip null) in Spearman rank correlation lies entirely above 0.
3. **Condition 2 survives trend strength:** the same difference in the partial rank correlation given trend strength has a 90% interval entirely above 0.

V3, the secondary data and the demo are judged by the same rule and reported next to V1; the verdict is V1's on the primary data. The extra nulls are reported with conditions 2 and 3 computed against them; they are not part of the verdict.

## Public demonstration (Yahoo), labelled as a demo

The same pipeline (windows, fit, target, models, the sign flip null, evaluation) on the PoC's 116 FF5 residual stocks alone (Yahoo prices, Ken French factors; `poc_drift_null.stock_series`, the PoC's own residualization and `build_log_index`), split by ticker with seed 42 (80/10/10) and the same dates. Anyone can rerun it without WRDS. **It is a demonstration, not the result:** the tickers were hand chosen in 2025 from names that still trade (survivorship bias), and the test set has about a dozen stocks.

## Licence and memory

* WRDS rule: windows, targets and per window predictions derive from CRSP and stay in `outputs/narrative/cnn_crsp/` (gitignored). Only aggregates (counts, metrics, intervals, verdicts) go to `results/narrative/cnn_crsp/`, and one figure to `results/narrative/evidence/`.
* Memory: one process builds (no parallel workers), stocks in chunks, inputs as float32 in a memory mapped `.npy`; training reads only its rows; memory freed between runs; a check before each training pauses if less than 2 GB is free. No other heavy job at the same time: the builds and trainings start after the regime power check (`narrative/power_regime/`) ends.

## Output

`narrative/cnn_crsp/REPORT.md` (selection, counts, the results table for the primary data, the secondary if run and the demo, the extra nulls if run, the verdict); a figure in `results/narrative/evidence/`; then the CNN sentences of `narrative/final_narrative.md` A0, A2 and A3 point 5.

## Changes after this note

*(none yet)*

## Window inspection (before any training)

*Added by Claude on 1 December 2026, from `notebooks/private/cnn_crsp_windows.ipynb` (built by `make_windows_notebook.py`; computations in `windows_inspect.py`). No model was trained. Aggregate numbers only.*

**Setup.** 126 day windows every 5 days; for $H = 5$ the fit uses days 1 to 121 and days 122 to 126 are scored, for $H = 10$ days 1 to 116 and 117 to 126. Options: None (demean on the fit days), V1 (least squares line on the fit days, extended), V2 (V1 kept only if it passes `cnn_oos`'s trend filter), V3 (drift of the 756 days before the window removed, then demeaned). Target: CRPS skill of the one step OU forecast over the random walk on the scored days (as `cnn_oos`); also the share with MAE gain above 0. Real against the sign flip null. To keep the test period closed, all stocks come from the split's train and validation stocks and every window ends by 2018-12-31: 4 random stocks with at least 10 years plus 200 random stocks, of which 183 have such windows; 62,740 windows per sample and horizon. Real minus null intervals: 90%, 1,000 bootstrap draws of stocks.

| | None | V1 | V2 | V3 |
|---|---|---|---|---|
| windows kept (real) | 62,740 (100%) | 62,740 (100%) | 2,298 (3.7%) | 39,537 (63%) |
| median $\hat\phi$, real / null ($H = 5$) | 0.959 / 0.963 | 0.919 / 0.924 | 0.897 / 0.895 | 0.962 / 0.967 |
| mean CRPS skill (winsorized), real, $H = 5$ / $H = 10$ | $-0.022$ / $-0.026$ | $-0.057$ / $-0.075$ | $-0.060$ / $-0.083$ | $-0.023$ / $-0.028$ |
| share of target above 0, real, $H = 5$ | 52.7% | 48.2% | 50.4% | 51.2% |
| share OU beats RW (MAE), real, $H = 5$ | 48.2% | 44.7% | 45.3% | 47.2% |
| real minus null, mean CRPS skill, $H = 5$ | $+0.0005$ ($-0.0003$, $0.0013$) | $+0.0005$ ($-0.0009$, $0.0019$) | $+0.0012$ ($-0.0067$, $0.0098$) | $+0.0016$ ($0.0006$, $0.0026$) |
| real minus null, share above 0, $H = 5$ | $+1.1$ pts ($0.7$, $1.5$) | $+0.5$ ($-0.1$, $1.0$) | $-0.1$ ($-2.2$, $2.0$) | $+1.4$ ($0.8$, $2.0$) |
| real minus null, share OU beats RW, $H = 5$ | $+0.2$ pts ($-0.2$, $0.7$) | $+0.3$ ($-0.2$, $0.9$) | $-2.0$ ($-3.9$, $0.0$) | $+1.0$ ($0.3$, $1.6$) |
| $R^2$ of the target on $\lvert t_b \rvert$, $\lvert t_b \rvert^2$, real, $H = 5$ / $H = 10$ | 0.7% / 1.5% | 1.8% / 3.7% | 0.6% / 0.8% | 0.8% / 1.6% |

V2's pass rate: 4.4% real and 5.3% null at $H = 5$ (windows with 252 days of history). At $H = 10$ the real minus null differences for V3 are $+0.0020$ ($0.0008$, $0.0031$), $+1.6$ points ($0.7$, $2.4$) and $+1.0$ point ($0.3$, $1.7$); for None only the share above 0 differs ($+1.0$ point).

**What it says.** The target is below 0 on average under every option, on real and null alike. Only V3 differs from the sign flip null on all three statistics at both horizons, and by little (about 0.002 in mean CRPS skill, 1 to 1.5 points in the shares); None differs only in the share above 0; V1 not at all; V2 keeps too few windows to tell. Trend strength explains at most 3.7% of the target's variance under any option, most under V1 (as much on the null as on real), and V1's extended line lowers the target by about 0.035 relative to None. V3 keeps 63% of the windows (those with 756 days of history in the stretch), V2 about 4%. The volatility aware input separates calm from volatile windows; the old z-scored input does not.
