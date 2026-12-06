# Assessing the OU fit with a CNN and a TCN: design

*Fixed 4 December 2026, before any computation with the new target or the new signals. Changes after this note are listed at the bottom with their reason.*

## Question

The residual has no ground truth, and what the residualization removes depends on the regimes before each date. So the OU fit gets a different input each time. Can a network tell, from signals about the data, the residualization and the OU fit, how wrong OU's prediction will be? And can it do that better on real data than on the sign flip null?

The old networks (`narrative/cnn_crsp/`, notebook 02) predicted how much of the gap closes, with OU's prediction as the baseline to beat. Here the networks predict OU's error.

## Windows

The same windows as the old pick (`narrative/cnn_crsp/EXPLORE.md`, CNN `screen_al`):

* residuals: `residuals_daily_k18.pkl` (two stage rolling PCA, $k = 18$);
* 126 day windows, step 20, with 252 days of history in the same stretch;
* fit days 1 to 116, scored days 117 to 126 ($H = 10$);
* jump filter: no fit day move above $8\,\sigma_{\text{pre}}$, where $\sigma_{\text{pre}}$ is the sd of the 252 daily moves before the window;
* screen: $\tau < 30$ days and half life at least 1 day (Avellaneda and Lee);
* stocks split 80/10/10 with seed 42; date parts as in `cnn2lib.part_of`.

## Target

$\tilde Y$ is the cumulative spread minus its mean over the fit days, $M = 116$, and $g = |\tilde Y_M| / \sigma_{\text{pre}}$ is the gap at the last fit day. OU predicts that the gap shrinks to $g\,\hat\phi^{h}$ after $h$ days. The target is OU's error on the average gap over the next 10 days:

$$a = \left|\, \frac{1}{H}\sum_{h=1}^{H} \left( g\,\hat\phi^{h} - \frac{|\tilde Y_{M+h}|}{\sigma_{\text{pre}}} \right) \right|$$

This equals $|y - \hat c|$, with $y$ the realised closure and $\hat c$ OU's predicted closure of the old design (`prechecks_t2.py`). Small $a$ means OU's prediction held. For training, $a$ is clipped at the training 1st and 99th percentiles and divided by its training sd, as before.

## Inputs

Five input sets. Scalars are taken at the last fit day and standardized with the training rows (`cnn2lib.standardize`).

* **base:** the old three channels over the fit days: the demeaned spread and its daily moves, both divided by $\sigma_{\text{pre}}$, and the market residual volatility relative to its level before the window.
* **+A, outside the OU model** (6 scalars, from `environment/e1_features.py`): the stock's 21 day volatility, 5 day turnover, 5 day bid ask spread, 21 day illiquidity (Amihud) and 21 day correlation with the market, all but the correlation in logs; and the market's 21 day dispersion.
* **+B, the residualization** (2 channels and 11 scalars, from a PCA redone per date on the same returns, core and window as `two_stage_residuals`):
  * channels over the fit days: the first eigenvalue share of the stocks' 20 day correlation matrix; how far the factor space moved in the last 20 days;
  * the first eigenvalue share of the 50 day correlation matrix in each of the five 50 day blocks that end at the last fit day;
  * the share of the top 18 eigenvalues in the 252 day window;
  * how far the factor space of the last 50 days is from that of the 252 day window;
  * the stock's $R^2$ on the 18 factors in the window;
  * how far the stock's loadings moved between the first and the last fit day;
  * leakage: the $R^2$ of the stock's residuals over the fit days on the factor returns of the last fit day's PCA;
  * how correlated the residuals still are: the mean squared correlation of all stocks' residuals over the last 20 days, minus its noise level $1/19$.

  The distance between two factor spaces with loadings $V_a$, $V_b$ (rows restricted to the stocks in both, then orthonormalized) is $\sqrt{1 - \lVert V_a^{\top} V_b \rVert_F^2 / k}$: 0 for the same space, 1 for orthogonal spaces. The stock's loading move is $\lVert (P_a - P_b)\, e_i \rVert$ with $P = V V^{\top}$.
* **+C, the OU fit** (10 scalars): $\hat\phi$; log half life; the standard error of $\hat\phi$; the share of the daily moves the OU pull explains, $1 - \sum e_{\text{OU}}^2 / \sum (\Delta \tilde Y)^2$; the gap $g$; OU's predicted closure $\hat c$; $\hat\phi$ on the last 40 fit days minus $\hat\phi$; the hit rate; the zero crossings; the trend $|t|$.
* **all:** base, A, B and C (5 channels, 27 scalars).

## Null

The per stock sign flip, as in the old design: every daily residual move gets an independent random sign, and the windows, filters, screen, target and OU signals are rebuilt from the flipped series. A and B describe the data and the residualization, so they come from the real returns and the real residuals in both arms, like the old market channel. C describes the series OU is fitted to, so in the null arm it comes from the flipped series.

## Models and training

The CNN (`cnn2lib.make_cnn`) and the TCN (`explore_t2.make_tcn`), unchanged, with the number of input channels and scalars of each input set. Training as in `explore_t2`: Huber loss with $\delta = 1$, Adam at $10^{-3}$ with cosine decay, batch 512, at most 30 epochs, early stopping with patience 3, seed 0.

## Score

Spearman $\rho$ between the predicted and the actual $a$ on held out windows.

## The decision rule (fixed here)

Development data: training and validation stocks, windows whose last scored day is on or before 2018-12-31. Five fold cross validation grouped by stock, with the same folds for real and null (`explore_t2.folds_of`, seed 0), early stopping on 10% of the training folds' stocks (seed $1 + \text{fold}$). Intervals over folds: mean $\pm\, 2.1318 \cdot \text{sd} / \sqrt{5}$ (90%).

For each architecture, the new signals count only if both hold:

1. **Finds something:** the 90% interval of real minus null $\rho$ for "all" lies above 0.
2. **The signals add it:** the 90% interval of (real minus null, all) minus (real minus null, base) lies above 0.

Everything else is reported, not tested:

* the input sets +A, +B and +C, each against base;
* the test period (2019 on): train on the training windows, stop on the validation windows, score the test windows, with a 2,000 draw bootstrap over months. We have looked at this period before, so it is a robustness check;
* $\rho$ given trend (the partial rank correlation of `report_t2`);
* a linear regression of $a$ on the C scalars.

## Order of the runs

1. base and all, CNN and TCN, real and null, 5 folds. This decides.
2. The test period run for base and all.
3. +A, +B and +C, both architectures.

## Files

Code in `narrative/cnn_assess/`. Per window and per stock arrays are CRSP derived and stay in `outputs/narrative/cnn_assess/`. Aggregates (per input set, architecture and fold) go to `results/narrative/cnn_assess/`.

## Follow up: OU's track record and a rolling target

*Fixed 5 December 2026, after R3 and before any computation with these signals or this target. Windows, folds, null, models, training and score are as above. Each part decides on its own.*

### Part 1: OU's track record on the same stock

A new group **D** of 7 scalars at the last fit day. Like C, they come from the sample's own series (flipped in the null). They use days up to the last fit day only, and are in units of the window's $\sigma_{\text{pre}}$.

* **Past windows.** Six earlier windows of the same stock, built with the same rules (126 days, OU fitted on the first 116, closure over the last 10), starting $10 + 20m$ days before this window, $m = 0, \dots, 5$. The latest one ends on the last fit day. No screen or jump filter on them. Each gives OU's predicted closure $\hat c_m$, the realised closure $y_m$ and $\hat\phi_m$. From them:
  * the mean of $|y_m - \hat c_m|$;
  * the latest, $|y_0 - \hat c_0|$;
  * the mean of $y_m - \hat c_m$ (positive: the gap closed more than OU said);
  * the mean of $y_m$;
  * the sd of the six $\hat\phi_m$.
* **One day record over the last 60 fit days.** On each day $t$, OU fitted on the 116 days before $t$ predicts the level of day $t$ from day $t - 1$. Its error $e^{OU}_t$ is compared with predicting no change, whose error $e^{RW}_t$ is the move of day $t$:
  * the mean of $(|e^{OU}_t| - |e^{RW}_t|) / \sigma_{\text{pre}}$;
  * the share of days with $|e^{OU}_t| < |e^{RW}_t|$.

Input sets: **all+D** (5 channels, 34 scalars) and **+D** (base and D). Target: $a$, as in R3.

**Decision rule.** For each architecture, the track record counts only if both hold:

1. the 90% interval of real minus null $\rho$ for all+D lies above 0;
2. the 90% interval of (real minus null, all+D) minus (real minus null, all) lies above 0.

The base and all rows are R3's (same windows, folds, target and seeds), not trained again. Reported, not tested: +D against base; the test period for all+D; $\rho$ given trend.

### Part 2: a rolling target

In R3, OU is fitted once on the last fit day and predicts the gap for the 10 days ahead. In use, OU would predict one day ahead, move one day, refit and predict again. For $h = 1, \dots, 10$, OU is fitted on the 116 days before day $M + h$, with mean $\mu_h$ and $\hat\phi_h$, and predicts the gap of day $M + h$ from the actual gap of day $M + h - 1$. With $X$ the cumulative spread:

$$e_h = \frac{\hat\phi_h\,|X_{M+h-1} - \mu_h| - |X_{M+h} - \mu_h|}{\sigma_{\text{pre}}}, \qquad a_{\text{roll}} = \left|\frac{1}{H}\sum_{h=1}^{H} e_h\right|$$

For $h = 1$ this is the first term of $a$. As in $a$, the errors are averaged before the absolute value, so only the rolling changes. The network still judges once, on the last fit day, with R3's inputs.

The old one day target (CRPS skill, `narrative/cnn_crsp/DESIGN.md`) failed its positive control: one day errors bury the small pull in noise. $a_{\text{roll}}$ averages ten errors, as $a$ does. There is no positive control for it here.

Input sets: base and all. **Decision rule:** conditions 1 and 2 of R3, with $a_{\text{roll}}$ in place of $a$. Reported, not tested: the test period for base and all; $\rho$ given trend; the linear model on C.

### Part 3: a check of the report's reading (no training)

`REPORT.md` says the networks learn how big the coming moves will be. That was not checked. On the development windows, real and null, over R3's folds:

* the rank correlation of $a$ with the size of the coming moves: the mean absolute move over the 10 scored days over $\sigma_{\text{pre}}$ (not a predictor);
* the rank correlation of $a$ with recent volatility: the sd of the last 20 fit day moves over $\sigma_{\text{pre}}$;
* the rank correlation of $a$ with OU's predicted closure $\hat c$.

On the test windows: the rank correlation of each network's prediction (base and all) with recent volatility and with $\hat c$.

The sentence stays only if recent volatility goes with $a$ in both arms (90% interval above 0) and with each network's predictions in both arms (rank correlation at least 0.3). Otherwise it is rewritten to what these numbers show.

### Part 4: the stock's place in the factor structure (added 5 December 2026, 07:50, before any computation with it)

*Why, from R2 (`narrative/regime_history/REPORT.md`, synthetic): how a regime history moves a stock's OU fit depends on the stock's place in the factor structure. The residualization signals alone predict almost none of the move (R2 0.01; 0.05 with the stock level ones raw, as these networks get them). With the stock's market loading and industry they reach 0.24 to 0.26, of a ceiling of 0.46. On CRSP the networks never got that place. Thies, 5 December: "you get permission to do calculations of whatever you want, if you think it's aligned with my plan".*

A new group **E** of 13 scalars at the last fit day, from real data in both arms (like A and B):

* the stock's Fama French 12 industry (one indicator per industry, from the panel's industry codes);
* its market beta: the slope of its excess return on the market's excess return over the 252 days that end on the last fit day (at least 200 of them present, else missing).

Input set: **all+E** (5 channels, 40 scalars). Target: $a$, as in R3.

**Decision rule.** For each architecture, E counts only if both hold:

1. the 90% interval of real minus null $\rho$ for all+E lies above 0;
2. the 90% interval of (real minus null, all+E) minus (real minus null, all) lies above 0.

R3's all rows are reused. Reported, not tested: the test period for all+E. Order: all+E, CNN and TCN (20 trainings), then the test period (4 trainings).

### Part 5: a positive control (synthetic; added 5 December 2026, 08:33, before any computation with it)

*Why: R3 and parts 1, 2 and 4 found nothing. That is only a result if the judge can find something where it exists. The old networks had a positive control for the closure target (`narrative/cnn_crsp/PRECHECKS.md`, 4a); the error target $a$ had none.*

* **Data:** precheck 4a's synthetic market (`prechecks2.segments_panel`: 400 stocks on CRSP's trading day calendar, 252 day segments, each with its own OU share $\pi \sim U(0, 0.8)$ and speed $b \sim U(0.80, 0.97)$), and its per stock sign flip.
* **Windows and target:** as above (126 days, every 20 days, jump filter, the A&L screen), $a = |y - \hat c|$. Stocks split 80/10/10 with seed 42; train, validation and test periods as on CRSP.
* **Models:** the CNN and the TCN with the base inputs, trained on the training windows and stopped on the validation windows, as in R3's test period run.
* **Score:** rank correlation with $a$ on the test windows; 90% intervals from 1,000 draws of test stocks (as precheck 4a).

**Rule.** The judge has power if, for the CNN, the 90% interval of real minus null lies above 0. Reported: the TCN; OU's predicted closure $\hat c$ as a predictor of $a$ (no training).

**Result (08:37): no power** (`results/narrative/cnn_assess/poscontrol.json`). Corrected by part 7: the control scored only its 2,500 test windows; on all its windows an oracle judge passes the same measure.

### Part 5b: a measure that can show a working judge (added 5 December 2026, 08:37, after part 5's result, before computing it; synthetic only)

*Why: on the null, OU's error is largely its own wrong bet on a closure that never comes, which is easy to predict; where OU works, its error is mostly noise. So ranking OU's error rewards the null.*

**Candidate measure, selection gain:** OU's closure skill (rank correlation of its predicted closure $\hat c$ with the realised closure $y$) on the half of the test windows the judge rates best (lowest predicted $a$), minus OU's closure skill on all test windows. Real minus null of this gain, 90% intervals from 1,000 draws of test stocks. If the judge knows when OU works, OU should do better where it points, and more so where there is reversion to get right.

**Rule:** the measure can show a working judge if, on part 5's positive control, the CNN's real minus null selection gain has a 90% interval above 0. Same trained models as part 5 (retrained with the same seeds, with the predictions kept). No CRSP run with this measure until Thies decides.

**Result (08:41): the measure does not show a working judge either** (`poscontrol.json`, `selection_gain`): CNN real minus null −0.093 (−0.158 to −0.032). A check after the result, no training: the judge's predictions go with OU's predicted closure (0.55 to 0.71 on the test windows), and its best rated half has smaller predicted closures (mean 0.49 to 0.57 against 0.80 to 0.83). A judge of $a$ learns to avoid OU's big bets. The target, not only the measure, needs a new design; that is Thies's call.

### Part 5c: targets without the bet size, on the positive control only (added 5 December 2026, 08:45, before computing them)

*Why: to give Thies a tested option for the next CRSP design. Synthetic only; no CRSP run with these targets until Thies decides.*

Two candidate targets, each in place of $a$ on part 5's positive control (same market, windows, inputs, models and training):

* **share:** the share of OU's predicted closure that came true, $y / \hat c$ (clipped at the training windows' 1st and 99th percentiles, as $a$ is). High means OU's bet held.
* **half:** 1 if the gap closed at least half of what OU predicted ($y \ge \hat c / 2$), else 0.

For both, a high prediction means the judge expects OU to work. Measures as in parts 5 and 5b: real minus null rank correlation of the prediction with the target, and the selection gain, with the best rated half now the half with the highest predictions.

**Rule:** a target passes if, for the CNN, the real minus null selection gain has a 90% interval above 0. The rank measure and the TCN are reported.

**Result (08:53): neither passes** (`poscontrol_share.json`, `poscontrol_half.json`). Selection gain, CNN: share +0.009 (−0.057 to +0.066), half −0.036 (−0.093 to +0.020). The rank measure is above 0 for both (CNN: share +0.051, +0.014 to +0.089; half +0.035, +0.002 to +0.068), but OU's own predicted closure, with no training, gives the same (+0.044 and +0.045). Stopped here: further measures would be chosen after seeing these results.

### Part 6: how well the judge fits its own training windows (added 5 December 2026, 10:27, before computing it)

*Why: Thies asked for the results in training. If the networks find OU's error predictable on the windows they learn from, more on real data than on the null, but not on new windows, they learn something that does not carry over. If they find nothing even there, these inputs give them nothing to learn.*

* **CRSP:** R3's test period setup (train on the training windows, stop on the validation windows), base and all, CNN and TCN, real and null, the same seeds. Rank correlation of the prediction with $a$ on the training, validation and test windows, and real minus null, with 90% intervals from 1,000 draws of months. The validation loss of every epoch.
* **Synthetic:** the same for part 5's positive control (base inputs), with 1,000 draws of stocks.
* **Reference:** OU's predicted closure $\hat c$ as the predictor, no training.

No rule; a check. Reading: real minus null above 0 on the training windows but not on the validation and test windows means the networks learn something that does not carry over; about 0 on the training windows too means they find nothing to learn.

### Part 7: power at CRSP's scale, and a control where the regime is visible (added 5 December 2026, 10:39; synthetic)

*Why: part 5 scored only the 2,500 test windows of the control. The CRSP decision uses 5 folds over all development windows.*

**Found first (`power.py`, no training):** on all windows of part 5's market (about 45,000 real), an oracle judge that knows the planted OU share passes R3's measure: real minus null +0.066 (+0.054 to +0.078). So R3's measure has power at CRSP's scale. A boosting judge on the stock's own statistics (variance ratios, autocorrelation, AR(1) over 116, 252 and 504 days, OU's closure) fails: these statistics go with the planted share at only 0.13 to 0.19. In that market the regime changes every 252 days and nothing outside the stock shows it.

**The control (`regime_control.py`):** a market whose regime is visible from outside the stock, as in the story. Every 63 days the whole market is calm (probability 0.6) or under stress. Calm: each stock's OU share $\pi_j \sim U(0.3, 0.8)$. Stress: OU share $0.1\,\pi_j$ and the random walk part's volatility times 1.6, so market volatility rises. Speed $b_j \sim U(0.80, 0.97)$ and scale $s_j$ per stock, 400 stocks, CRSP's trading day calendar. The null is its per stock sign flip. Windows, screen and target $a$ as in R3; development windows are those that end before 2019; 5 folds by stock (seed 0), 10% of the training stocks for early stopping, as in R3.

**Rule:** the pipeline has power if, for the CNN with the base inputs, the 90% interval of real minus null (rank correlation with $a$, mean ± 2.1318 sd/√5 over folds) lies above 0. Reported: the TCN; the oracle judge; a boosting judge on the market channel's summary.

**Result (10:55): the pipeline has power** (`regime_control_cv_cnn.json`). CNN with the base inputs, real minus null +0.028 (+0.023 to +0.033); real 0.286, null 0.259.
TCN (11:07): +0.032 (+0.023 to +0.040); real 0.288, null 0.256.

**Part 9c (added 11:08, before computing it):** part 9's month check on this control's development windows, to see that it finds a regime when there is one.
Result (11:10): it does (`regime_control_months.json`). Spread beyond sampling 0.044 real, 0.007 null; lag one autocorrelation 0.33 real, −0.05 null; with the market channel −0.58 real, 0.00 null.

### Part 8: the boosting judge on CRSP (added 5 December 2026, 10:40, after part 7's quick result, before any CRSP computation with it)

*Why: on part 7's control a boosting judge on the market channel and OU's closure passes (+0.022, +0.019 to +0.025); the same judge on OU's own fit alone fails (−0.010). R3 tried only networks on CRSP.*

* **Judge:** gradient boosting (scikit-learn `HistGradientBoostingRegressor`, 200 trees, learning rate 0.05, seed 0) on scalars at the last fit day, target $a$ clipped at the training windows' 1st and 99th percentiles.
* **Input sets:** *ou*: the 10 C scalars. *market*: the market channel's mean over the last 5, the last 20 and all fit days, and OU's closure (as on the control). *all*: market, A (6), B (11), the two B channels' means over the last 20 fit days, and C (10).
* **Data and folds:** R3's development windows, real and sign flip, R3's 5 stock folds (training and early stopping windows together form the training set).
* **Score:** rank correlation with $a$ on the held out fold; mean ± 2.1318 sd/√5.

**Rule:** the boosting judge counts on CRSP if (1) real minus null for *all* lies above 0 (90% interval), and (2) (real minus null, *all*) minus (real minus null, *ou*) lies above 0. *market* is reported. Test period: reported only, as robustness.

**Result (10:47): does not count** (`boost_crsp.json`). Real minus null: *all* −0.003 (−0.015 to +0.009); *all* minus *ou* −0.002 (−0.009 to +0.005); *market* +0.001 (−0.011 to +0.012); *ou* −0.001 (−0.012 to +0.010). Test period not run.

### Part 9: is there a regime to find on CRSP? (added 5 December 2026, 10:55, before computing it)

*Why: the judges find nothing on CRSP, and on the control they find the regime when it shows. This checks whether OU's skill on CRSP moves over time more than on the null at all.*

On R3's development windows, per month of the scored days: OU's skill, the rank correlation of its predicted closure $\hat c$ with the realised closure $y$, in each arm. Compared between real and null: the sd over months, the sd that sampling alone would give (from 200 draws of windows within each month), and the lag one and lag twelve autocorrelation of the monthly series. Also the rank correlation of real's monthly skill with the month's mean market channel. Only these summaries are saved (`regime_crsp.json`); the monthly series stays private.

Reading: a regime exists if the real series has more spread than sampling gives and than the null has, and if it persists (lag one autocorrelation above the null's).

**Result (10:55): almost no regime at the market level** (`regime_crsp.json`). Spread of OU's monthly skill beyond sampling: 0.024 on real, 0.020 on the null. Lag one autocorrelation 0.09 on real, 0.02 on the null. Rank correlation with the market channel −0.01 on real.

### Part 9b: does OU's skill differ between stocks in a lasting way? (added 5 December 2026, 10:55, before computing it)

Per stock with at least 20 development windows in even years and 20 in odd years (years of the scored days): OU's skill in each half. Reported per arm: the rank correlation over stocks between the two halves, with a 90% interval from 1,000 draws of stocks, and real minus null. Reading: a lasting stock level difference exists if real minus null lies above 0.

**Result (10:56): none found** (`regime_crsp_stocks.json`). 727 stocks. Persistence −0.028 on real, 0.000 on the null; real minus null −0.028 (−0.120 to +0.056). The spread of skill over stocks is the same in both arms (0.153 and 0.157), so it is mostly sampling noise; the check can only find large lasting differences.

### Part 9d: does the screen or the horizon hide a regime? (added 5 December 2026, 11:27, before computing it)

*Why: parts 5 to 9c used the A&L screened windows with a 10 day horizon.*

Part 9's month check on the development windows of the other window caches of the exploration (`narrative/cnn_crsp/EXPLORE.md`): 126 days with the hl10 and hl5 screens; horizons of 5 and 20 days; 60 day windows; and, built new with `explore_t2.build`, 126 days with no screen. Same reading as part 9. Summaries only (`regime_crsp_<cache>.json`).

**Result (11:30):** no screened setup shows a regime beyond the null (spread beyond sampling, real against null: hl10 0.039 and 0.033, hl5 0.055 and 0.135, 5 day horizon 0.033 and 0.024, 20 day horizon 0.004 and 0.011, 60 day windows 0.027 and 0.023). With no screen (about 150,000 development windows per arm) the spread is the same (0.018 and 0.017), but OU's monthly skill persists more on real (lag one autocorrelation 0.25 against 0.08).

### Part 10: the boosting judge on all windows, with no screen (added 5 December 2026, 11:31, after part 9d, before computing it)

*Why: with no screen OU's monthly skill persists more on real than on the null (part 9d). A judge on all windows could do the screen's job.*

* **Data:** the 126 day, 10 day horizon windows with no screen (`explore_t2.build`, about 150,000 development windows per arm), real and sign flip. Folds: `explore_t2.folds_of` on these windows (5 stock folds, seed 0).
* **Judge, target, score:** as in part 8 (boosting, $a$ clipped at the 1st and 99th percentiles, rank correlation with $a$ on the held out fold).
* **Input sets:** *ou*: $\phi$, log half life, hit rate, zero crossings, trend $|t|$, drift, gap, $\hat c$, log $\sigma_{pre}$. *market*: the market channel's mean over the last 5, the last 20 and all fit days, and $\hat c$. *all*: market, ou, and the three context scalars of the cache (turnover, size rank, dispersion).

**Rule:** as in part 8: (1) real minus null for *all* above 0 (90% interval), and (2) (real minus null, *all*) minus (real minus null, *ou*) above 0.

**Result (11:31): does not count** (`boost_crsp_unscreened.json`). Real minus null: *all* +0.002 (−0.001 to +0.005); *all* minus *ou* −0.001 (−0.006 to +0.004); *ou* +0.003 (−0.003 to +0.008); *market* +0.000 (−0.004 to +0.004).

**Part 10b (added 11:32, before computing it; robustness, the test period has been looked at before):** does part 9d's hint, more persistence of OU's monthly skill on real with no screen, hold in the test period (2019 on, test stocks)? Part 9's month check on those windows.
Result (11:32): the same direction, too few windows to tell. With no screen: 78 months, a median of 70 windows a month; lag one autocorrelation 0.13 on real and −0.07 on the null (each about ±0.11 from sampling alone). The A&L screened test windows leave only 13 months with 50 windows or more, too few to read.

### Order of the runs

1. all+D, CNN and TCN, real and null, 5 folds (20 trainings). Decides part 1.
2. $a_{\text{roll}}$: base and all, CNN and TCN, real and null, 5 folds (40 trainings). Decides part 2.
3. The test period: all+D, and $a_{\text{roll}}$ base and all (12 trainings). Robustness.
4. +D, both architectures (20 trainings). Reported only.
5. Part 3, any time.

Code: `build_more.py` (D, $a_{\text{roll}}$ and the part 3 measures, checked against the cached fit), `run.py more`, `report_more.py`. Results: `cv_<ARCH>_<SET>.json` for D, `cv_<ARCH>_<SET>_roll.json` for $a_{\text{roll}}$.

## Changes after this note

None to the design. How the runs were carried out (4 December, during training): Claude Code stopped the background run twice for low system memory, so `run.py` keeps one arm in memory at a time, saves after each arm and fold, checkpoints every epoch, and ran in foreground chunks of about 9 minutes. The settings above are unchanged.
