# The CNN on CRSP residual spreads: design (second version)

*Written on 1 December 2026, on Thies's instructions of 1 December (given before he went to sleep), before any training of this design. It replaces the earlier V1/V2/V3 setup, which is kept unchanged in `archive/cnn_crsp_v1/DESIGN_v1.md` (with its window inspection summary). Nothing of this design has been built or trained when this note is written; the only CRSP computations before it are the two window inspection notebooks (`notebooks/private/cnn_crsp_windows_v1.ipynb`, `cnn_crsp_windows.ipynb`), on train and validation stocks and windows ending by 2018. Changes after this point are logged at the end. Code: `narrative/cnn_crsp/` (new files `cnn2lib.py`, `context2.py`, `build2.py`, `train2.py`, `report2.py`, `prechecks2.py`, `test_cnn2.py`, `figure2.py`, `run_overnight.sh`).*

## The question

Among the residual spread windows a desk would consider for an OU trade (a fast enough fitted reversion), can a CNN predict, from the fit days alone, whether the one step OU forecast beats a plain random walk over the next $H$ days, better than simple baselines and better than on the same spreads with the reversion removed?

## Data

* **Spreads:** the CRSP residuals of the existing pipeline (`outputs/crsp/residuals_daily_k18.pkl`): daily point in time universe (top 25% of US common stocks by market cap at the previous close, delisted stocks included), two stage rolling PCA, $k = 18$. Exact log residuals, cumulated within each stretch: $Y_t = \sum_{s \le t} \Delta Y_s$.
* **Stretches:** maximal runs of consecutive days with a residual, that is, days on which the stock is continuously in the universe with a fitted residual. Windows never cross a gap.
* **Windows:** 126 days, one every 10 days from each stretch's first day. A window needs the 252 days before it inside the same stretch (for $\sigma_{\text{pre}}$, the turnover and the volatility levels), so a stretch's first 252 days start no window. **No 756 day history requirement.**

## Filters, on the fit days only, identical for real and null

* **Jump filter:** drop the window if any daily residual move on its fit days (days 1 to $126 - H$, including the move into day 1) exceeds $8\,\sigma_{\text{pre}}$, where $\sigma_{\text{pre}}$ is the sd of the stock's daily residual over the 252 days before the window.
* **OU screen**, on the demeaned fit days: $\hat\phi = \sum y_{k-1} y_k / \sum y_{k-1}^2$ clipped to $[0.01, 0.999]$, $\tau = -1/\ln\hat\phi$ trading days, half life $\tau \ln 2$.
  * **Primary:** half life under 10 days ($\tau < 14.4$, $\hat\phi < 0.933$).
  * **Secondary:** Avellaneda and Lee's $\tau < 30$ days ($\kappa > 252/30$, $\hat\phi < 0.9672$).
  * Both with the lower bound used in the inspection: half life at least 1 day ($\hat\phi \ge 0.5$).
* Pass rates are reported, real against null.
* **Where the screen comes from:** it was chosen in the window inspection notebook (`notebooks/private/cnn_crsp_windows.ipynb`, 1 December 2026), on train and validation stocks and windows from 1999 (the first residual day; in practice from 2000, after the 252 day history) to 2018. The test stocks and the test period were untouched.

## Detrending and target

* **No detrending.** The fit days are demeaned; $\hat\phi$ and the error sds $\hat\sigma_{OU} = \sqrt{\overline{(e^{OU}_{\text{in}})^2}}$, $\hat\sigma_{RW} = \sqrt{\overline{(e^{RW}_{\text{in}})^2}}$ come from the fit days' one step errors and are frozen. The benchmark is a plain random walk.
* **Horizons:** $H = 5$ primary (fit days 1 to 121, scored days 122 to 126); $H = 10$ secondary (fit 1 to 116, score 117 to 126). A separate single output model per horizon.
* **Target, CRPS skill only:** one step rolling forecasts from the actual previous value, $e^{OU}_k = y_k - \hat\phi\, y_{k-1}$, $e^{RW}_k = y_k - y_{k-1}$ on the scored days (in demeaned units), and
$$y = 1 - \frac{\sum_k \mathrm{CRPS}\big(N(0, \hat\sigma_{OU}^2), e^{OU}_k\big)}{\sum_k \mathrm{CRPS}\big(N(0, \hat\sigma_{RW}^2), e^{RW}_k\big)}.$$
  Computed by `cnn_oos.build._scores` (closed form Gaussian CRPS), as in both inspection notebooks.

## Inputs (all known by the last fit day)

$\sigma_{\text{pre}}$: sd of the stock's daily residual over the 252 days before the window. $v_t$: market wide residual volatility, the root mean square of all universe stocks' residual returns over the 20 days up to $t$; $\bar v_{\text{pre}}$ its mean over the 252 days before the window. $\Delta$ of the first fit day is set to 0 (as in run 1's channels).

| Input set | Channels on the fit days | Scalars |
|---|---|---|
| **volatility aware (primary)** | $(Y_k - \bar Y_{\text{window}})/\sigma_{\text{pre}}$; $\Delta Y_k/\sigma_{\text{pre}}$; $v_k / \bar v_{\text{pre}}$ | |
| shape only | $z_k = (Y_k - \bar Y)/s_Y$ (the window's own mean and sd); $\Delta z_k$; $\Delta z_k^2$ | |
| without market | the first two volatility aware channels | |
| plus context | the three volatility aware channels | (1) $\log$ of the stock's mean turnover over the last 20 fit days divided by its mean over the 252 days before the window; (2) market cap rank within the universe on the last fit day (0 smallest, 1 largest); (3) $\log$ of the mean cross sectional dispersion of residual returns over the last 20 fit days divided by its mean over the 252 days before the window |

$\bar Y_{\text{window}}$ is the mean over the fit days. Details fixed here:

* **Turnover** is CRSP's daily volume over shares outstanding (`dlyvol / shrout`, `dsf_v2`); only the ratio enters, so units cancel.
* **Market cap rank:** the percentile rank of `dlycap` at the last fit day's close among the stocks in the universe that day (the pipeline's `eligible` set).
* **Dispersion:** the cross sectional sd of the residual returns of the stocks with a residual that day.
* $v_t$ and the dispersion are market wide and taken from the real residuals for both real and null windows. The root mean square $v_t$ is unchanged by sign flips anyway.
* **Standardisation:** each scalar is standardised with the training windows' mean and sd only and clipped at $\pm 5$ sd. A scalar that cannot be computed (missing volume) is set to 0 after standardisation, the training mean; the share is reported.

## Model and training

* **Model:** the PoC's `Phase3CNN`, adapted only as far as the inputs require.
  * The first convolution takes 3 channels, or 2 for "without market".
  * For "plus context", the three scalars are concatenated with the 128 pooled convolutional features before the head's first linear layer (131 inputs instead of 128).
  * Everything else is unchanged (`cnn2lib.CNN`, tested to have `Phase3CNN`'s layers when it has 3 channels and no scalars).
* **Training:** Huber loss $\delta = 0.02$ on $y$ clipped to its training windows' 1st to 99th percentiles; Adam $10^{-3}$ with a cosine decay to $10^{-5}$ over 30 epochs; batch 512; at most 30 epochs; early stopping with patience 5 on the validation loss; torch seed 0; GPU; at most 2 CPU threads.

## Split

* **By PERMNO,** seed 42, 80/10/10, over the same stock list as the earlier design and both inspection notebooks: all PERMNOs with at least one stretch of 126 days, sorted and then shuffled with `numpy.random.default_rng(42)`. So the test stocks are exactly the ones the inspection never looked at.
* **Training:** training stocks, windows whose last day is on or before 2014-12-31.
* **Validation:** validation stocks, windows whose first scored day is on or after 2015-01-01 and whose last day is on or before 2018-12-31.
* **Test:** test stocks, windows whose first scored day is on or after 2019-01-01.
* **The closed test period opens once, for this pre-registered test.**

## Baselines and null

* **Baseline 1:** the in-window CRPS skill of the same fit: the same formula on the fit days' own one step errors ($e^{OU}_{\text{in}}$, $e^{RW}_{\text{in}}$ with the frozen $\hat\sigma$s).
* **Baseline 2:** the four window features on the fit days:
  * $\hat\phi$;
  * the hit rate (share of days where $|y_k| < |y_{k-1}|$);
  * the number of zero crossings of the demeaned spread;
  * $|t_b|$ of a least squares line fitted to the fit days (a feature only, nothing is detrended).

  Fitted on the training windows as a linear regression (for the rank correlation) and a balanced logistic regression on $y > 0$ (for the AUC).
* **Null:** the sign flip. Every daily residual of every stretch gets an independent random sign, seeded per stock and stretch (`cnnlib.transform`). The windows, filters, screen, inputs, split, training, baselines and evaluation are all rebuilt from it, for every run.

## Runs (each real and null: 10 trainings)

1. $H = 5$, volatility aware, primary screen (**the primary run**).
2. $H = 5$, shape only, primary screen.
3. $H = 5$, without market, primary screen.
4. $H = 5$, plus context, primary screen.
5. $H = 10$, volatility aware, primary screen.

Also, from run 1's models with no retraining: the test windows passing the secondary (A&L) screen, a superset of the primary's.

## Evaluation

* On the test windows, per run and sample:
  * Spearman rank correlation of the prediction with $y$;
  * AUC for $y > 0$ (the CNN's prediction as the score; Baseline 2 through its logistic model);
  * the partial rank correlation given trend strength: ranks of the prediction and of $y$ each regressed on the ranks of $|t_b|$ and of $|b| \cdot M / \sigma$, with $\sigma$ the sd of the fit days' moves, then correlated.
* **Intervals:** 90%, from 2,000 bootstrap resamples of the calendar months of the test windows' first scored day (seed 0). Real and null are drawn with the same months, and so are all runs within one bootstrap.
* **Differences:** real minus null per run; each run minus the primary, on real and on null.
* **Counts:** windows and stocks per split, sample and run; the screen and jump filter pass rates.

## The decision rule (fixed here)

On run 1 ($H = 5$, volatility aware, half life under 10 days), the CNN counts as finding residual structure only if all three hold:

1. **It beats both baselines on real data:** the 90% intervals of (CNN minus Baseline 1) and of (CNN minus Baseline 2, linear) in Spearman rank correlation lie entirely above 0.
2. **Real beats the null:** the 90% interval of (CNN on real minus CNN on the sign flip null) in Spearman rank correlation lies entirely above 0.
3. **Condition 2 survives trend strength:** the same difference in the partial rank correlation given trend strength has a 90% interval entirely above 0.

Everything else is reported, not tested.

## Prechecks (before any real training; results in `results/narrative/cnn_crsp/v2/prechecks/`)

If any precheck fails, the CNN run is skipped and the reason written down. Pass criteria, fixed here:

1. **Leakage tests** (`pytest narrative/cnn_crsp/test_cnn2.py`):
   * changing any value after the last fit day leaves the inputs, the context scalars, the screen and the jump filter unchanged;
   * no PERMNO in two sets;
   * no training window's scored days after 2014;
   * the standardisation uses training rows only.
2. **Target and null tests** (same file):
   * the closed form CRPS against a Monte Carlo estimate (within 1%);
   * the sign flip keeps $|\Delta Y|$ exactly;
   * $\tau$ and the half life against a hand example ($\hat\phi = 0.5$: $\tau = 1/\ln 2 = 1.4427$, half life 1 day).
3. **Shuffled labels:** run 1's real data on a small set (20% of the training stocks, 5 epochs), training and validation targets permuted. **Passes if** $|\rho_{\text{val}}| \le 3/\sqrt{n_{\text{val}}}$.
4. **Positive control on synthetic windows.** E0's OU construction (`simulate_market_regime`'s formula, true residual, no PCA), with the same window construction, filters, screen, inputs and training settings, and a split by synthetic stock (80/10/10, with time cut points at the same shares of the sample as 2014 and 2018). This is the CNN's power check.
   * **(a) OU with per-window strength:** each stock's series is built from 252 day segments, each with its own OU share ($\pi \sim U(0, 0.8)$) and speed ($b \sim U(0.80, 0.97)$).
     * Must reach a clearly positive test rank correlation: $\rho \ge 0.10$, with the 90% interval from a bootstrap over test stocks above 0.
     * Real minus sign flip must have a 90% interval above 0.
     * **Interpretation fixed here:** the sign flip version is not required to be near 0 by itself. Under a random walk, the demeaned OU forecast predictably loses when the last fit day is far from the window mean, and that distance is in the input. So the null's own rank correlation is expected to be positive, and the comparison that measures reversion is real minus null. The null's own value is reported plainly.
   * **(b) Reversion switched on only when market volatility is high:** `simulate_market_regime` with $\pi_{\text{stress}} = 0.8$ in every stock, true residual. **Passes if** the volatility aware input beats shape only on the test windows: the 90% interval (bootstrap over test stocks) of $\rho_{\text{vol}} - \rho_{\text{shape}}$ lies above 0.
5. **Smoke run:** run 1 on 5% of the training stocks (all validation and test stocks), 3 epochs, real and null; report peak memory and run time.
   * **Passes if** it completes with at least 1 GB of memory left free.
   * **And if** the model overfits one batch: on 256 training windows, 500 steps at learning rate $10^{-3}$ bring the Huber loss below 10% of its first value.

## Outputs

* **Private** (`outputs/narrative/cnn_crsp/v2/`): windows, inputs, targets, context, predictions.
* **Aggregates** (`results/narrative/cnn_crsp/v2/`): counts, pass rates, metrics, differences, verdict.
* The prechecks and the report (aggregates in `results/narrative/cnn_crsp/v2/`), and a figure in `results/narrative/evidence/`.
* Then the CNN sentences of the README.

## Memory

* One heavy job at a time, one process.
* Inputs stored as float32 memory mapped arrays.
* Every heavy step checks free memory first and pauses (exit 3, retried by the driver) below 2 GB.

## Changes after this note

* **1 December 2026, after the prechecks:** no change to the design. Prechecks 4a and 4b failed, so by the rule above the full CNN run was not made (`results/narrative/cnn_crsp/v2/prechecks/`, with the diagnostic). Also corrected after this note was written, before any result: the screen thresholds in $\hat\phi$ read "$\hat\phi >$" where they mean "$\hat\phi <$" (a faster reversion is a smaller $\hat\phi$); the code always used the correct direction, as the test of the hand example checks.

## Target 2 (recorded 1 December 2026, on Thies's instructions, before any computation with it)

**Why.** The 5 day CRPS target failed the positive control (`results/narrative/cnn_crsp/v2/prechecks/`). CRPS mixes reversion with variance fit: fitted to reverting data, the random walk explains the reversion as extra variance, and one day forecast errors bury the small pull in noise. The second target measures the reversion directly, with no fitted variance.

**What changes; everything else is as above.**
* **Windows every 20 days** (for run time); the counts are reported.
* **Horizon:** $H = 10$ only. Fit days 1 to 116, demeaned on the fit days; the screen (half life under 10 days, on the fit days), the jump filter (8 $\sigma_{\text{pre}}$, fit days) and the inputs are unchanged, no detrending.
* **Target:** with $\tilde Y_t$ the spread minus its fit day mean and $M = 116$ the last fit day,
$$y = \frac{|\tilde Y_M| - \tfrac{1}{10}\sum_{k=1}^{10} |\tilde Y_{M+k}|}{\sigma_{\text{pre}}},$$
  how much the gap closed on average over the 10 days, in units of the stock's normal daily volatility. Positive means the spread came back. Clipped to the training windows' 1st to 99th percentiles.
* **Loss scale (fixed here):** $\delta = 0.02$ was set for the CRPS skill's scale. For target 2 the clipped target is divided by its training windows' sd before the Huber loss, with $\delta = 1$ (in sd units). Rank based results do not depend on this scaling.
* **Early stopping:** patience 3 on the validation loss, at most 30 epochs; the stopping epochs are reported. Used in the prechecks too, so that they mirror the CRSP training.
* **Step 1, positive controls only** (`results/narrative/cnn_crsp/v2/prechecks/t2_pos_a.json`, `t2_pos_b.json`): prechecks 4a (volatility aware, real and sign flip) and 4b (volatility aware against shape only), same synthetic setups and pass criteria as above. Under a random walk the target is predictably negative and depends on $|\tilde Y_M|$ (a random walk drifts away from the fit day mean on average), so the null's own rank correlation may again be positive; real minus null is the measure, as in 4a's interpretation above. **If either fails, stop: no CRSP training.**
* **Step 2, only if both pass:** the volatility aware model on CRSP, real and sign flip null (2 trainings).
  * **Baseline 1 (replaced):** the in-window fit's predicted closure, $\frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(1 - \tfrac{1}{10}\sum_{k=1}^{10}\hat\phi^{k}\right)$.
  * **Baseline 2:** the four window features, as above (linear regression on the training windows).
  * **Evaluation and decision rule:** as above (conditions 1 to 3, rank correlation, real minus null, the partial rank correlation given trend strength, 90% intervals from 2,000 bootstrap resamples of test months), on this run. Then the report (`results/narrative/cnn_crsp/v2/t2_*.csv`), and stop.
* **Override of precheck 4b (Thies's decision, 1 December 2026, recorded before any CRSP training with target 2):** step 2 runs although 4b failed. Reason, in Thies's words: 4a, the power check, passes (real 0.455, real minus null +0.097, from +0.029 to +0.168). 4b cannot separate the market channel from the stock's own volatility, because `simulate_market_regime` doubles idiosyncratic variance in stress, so the shape only input already sees the stress; its failure is uninformative about the CNN. Step 2 is exactly as above: the volatility aware model only, $H = 10$, real and sign flip null (2 trainings); no other inputs or horizons. In the evaluation, "CNN minus the closure baseline" is reported on real and on null, and the report says plainly whether the CNN beats the closure baseline (on the control it only matched it).
