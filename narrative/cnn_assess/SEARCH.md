# The search for a judge that works on CRSP

*Started 5 December 2026, 12:20, after every pre-registered judge had failed. I widened the search to other networks, inputs, filters and ways of looking inside the networks. Each try is logged before it runs, and anything that passes must hold on data no try has seen. Written before any try of the search. Each try is logged below before it runs, with its result after.*

## Why a protocol

Every try is another chance to pass by luck. After 20 tries at a 5% chance each, one false pass is more likely than not. So the search runs on one set of data and anything that passes it must hold once on data that no try has seen.

## Data

* **Search set:** R3's development windows (train and validation stocks, last day by 2018), real and sign flip, R3's five stock folds (`run.folds`). Unless a try says otherwise: R3's windows, target $a$, training (Huber loss, early stopping on 10% of the training stocks) and score (rank correlation with the target on the held out fold).
* **Holdout:** the test stocks' windows that end by 2018. `cnn2lib.part_of` gives them no part and `explore_t2.build` drops them, so no run has built or scored them. Built with `holdout.py`, the same way as the search set.
* **Test period** (test stocks, 2019 on): robustness only, as before.

## Rules

* **Search pass:** the 90% interval of real minus null (mean ± 2.1318 sd/√5 over the folds) lies above 0.
* **Confirmation:** a try that passes is trained once on all search windows (early stopping on 10% of the stocks) and scored once on the holdout, real and null. It counts if real minus null lies above 0 with a 90% interval from 1,000 draws of holdout stocks. Each confirmation is logged; if a second try reaches the holdout, both are reported with the number of tries.
* **Sanity:** a new kind of model also has to pass the visible regime control (DESIGN.md, part 7), or we cannot tell a model that fails from a model that cannot learn.

## Tries

| # | Logged | What changes | Why | Search result | Holdout |
|---|---|---|---|---|---|
| 0 | 12:29 | look inside: the CNN (base and all) trained on fold 0, real and null; what its output and hidden features track | to see what it learns before changing it | OU's bet (closure, gap, φ) explains 80% of the CNN's output on real, 60 to 69% on the null; with the volatilities 84 to 91%. Output with closure 0.66 to 0.79, with recent volatility 0.50 to 0.65. Beyond the bet the output still ranks $a$ at 0.20 (base) on real and on the null alike: it learns the bet and the size of the coming moves, which the null has too | (diagnostic) |
| 1 | 12:34 | target $a$ minus what OU's bet (closure, gap, φ) predicts of it (boosting on the training rows); CNN, base | try 0: the bet is most of what it learns, and the null has it too | −0.006 (−0.023 to +0.012); real 0.129, null 0.134. Fails | |
| 2 | 12:34 | target $a$ over the mean size of the 10 coming moves; CNN, base | try 0: the size of the coming moves is the other shared part | −0.003 (−0.018 to +0.013); real 0.196, null 0.198. Fails | |
| 3 | 12:34 | target $a$ minus what the bet, the scale, the volatilities and the trend predict of it; CNN, base | both at once | +0.013 (−0.023 to +0.049); real 0.041, null 0.029. Fails; the folds vary a lot once the shared parts are out | |
| 4 | 13:10 | a GRU (2 layers, 64 units) in place of the CNN; base, target $a$. First on the visible regime control | another kind of network: it reads the days in order and keeps a memory | control passes: +0.021 (+0.018 to +0.024). CRSP: −0.007 (−0.018 to +0.004); real 0.287, null 0.294. Fails | |
| 5 | 13:10 | a transformer (2 layers, 4 heads, 64 wide) in place of the CNN; base, target $a$. First on the control | another kind of network: every day can look at every other day | control passes: +0.023 (+0.010 to +0.037). CRSP: +0.006 (−0.011 to +0.023); real 0.283, null 0.277. Fails | |
| 6 | 13:10 | only the windows where OU bets big (predicted closure at least the development median); CNN, base, target $a$ | leave out windows: where OU bets small its error is mostly noise | +0.010 (−0.007 to +0.026); real 0.240, null 0.231. Fails | |
| 7 | 13:10 | 5 seeds averaged; CNN, all inputs, target $a$ | R3's best row (+0.008) with less training noise | −0.001 (−0.012 to +0.010); real 0.306, null 0.307. Fails: R3's +0.008 for this row was training noise | |
| 8 | 13:42 | the 126 day windows with no screen (about 150,000 per arm; folds by `explore_t2.folds_of`); CNN, base, target $a$ | leave out no windows: the judge in place of the screen || +0.002 (−0.005 to +0.010); real 0.268, null 0.265. Fails | |
| 9 | 13:42 | a ranking loss (pairwise logistic on every pair in a batch) in place of the Huber loss; CNN, base, target $a$ | the score is a rank correlation; train for the order directly | −0.002 (−0.015 to +0.010); real 0.290, null 0.293. Fails | |
| 10 | 14:04 | the GRU with all inputs (5 channels, 27 numbers); target $a$ | test the new networks with the inputs too | −0.001 (−0.019 to +0.016); real 0.305, null 0.306. Fails | |
| 11 | 14:04 | the transformer with all inputs; target $a$ (counts only if its control passes) | the same | +0.004 (−0.010 to +0.019); real 0.307, null 0.302. **Fails.** (3 folds by 19:00, the other 7 from 23:49 to 00:17, rule unchanged) | |
| 12 | 14:11 | a paired measure: per fold, the real trained and the null trained CNN (base, target $a$) are both scored on the same real held out windows; $d$ = rank correlation of the real model minus that of the null model. Pass: 90% interval of $d$ over the folds above 0. Valid only if $d$ is about 0 on a synthetic market with no reversion (part 7's market with the OU share set to 0) and above 0 on part 7's control | the usual measure compares scores on different windows, which adds noise; scoring both models on the same windows removes it | no reversion: +0.001 (−0.010 to +0.013), about 0 as required. Control: +0.008 (+0.004 to +0.012), passes. CRSP: $d$ on real +0.008 (+0.001 to +0.015); on null −0.005 (−0.014 to +0.005). **Passes the search** (the first of 13 tries) | +0.006 (+0.003 to +0.010) on 19,320 windows of 192 unseen stocks; on the null windows +0.001 (−0.003 to +0.005). **Counts** (seed check below) |

*16:08: the background queues stopped because the laptop ran low on memory. Tries 9 to 12 did not start; they stay logged and can run later. They ran from 16:58 (try 12) and 18:07 (tries 9 to 11), one at a time in the foreground.*

## Confirmation of try 12 (rule written 17:27, before training the confirmation models)

* **Models:** the CNN with the base inputs and target $a$, seed 0, trained once on all search windows of the real arm and once on all search windows of the null arm; early stopping on the windows of 10% of each arm's search stocks (drawn with seed 99).
* **Holdout:** the test stocks' windows that end by 2018 (`win_holdout_<arm>.npz`; 19,320 real windows, 192 stocks), never scored before.
* **Statistic:** $d$ = rank correlation with $a$ of the real model minus that of the null model, both on the same holdout real windows. 90% interval from 1,000 draws of holdout stocks, the same draws for both models.
* **Rule:** try 12 counts if the interval lies above 0. Also reported: $d$ on the holdout null windows, and both models' rank correlations.
* With 13 tries in the search, a pass at this margin could be luck; this one look at the holdout decides.

**Result (17:31).** On the holdout real windows the real trained model ranks $a$ at 0.285, the null trained model at 0.279: $d$ = +0.006 (+0.003 to +0.010). On the holdout null windows both rank it at 0.286: $d$ = +0.001 (−0.003 to +0.005). Try 12 counts by the rule above.

**Seed check (rule written 17:32, before running).** The interval above covers only the draw of holdout stocks. Training noise is not in it, and try 7 showed training noise of about this size. So the confirmation is repeated with training seeds 1 to 4, everything else the same, and seed 0 once more to save its predictions. Reported: $d$ on real for each seed, and the mean over the five seeds with the interval mean ± 2.1318 sd/√5. If that interval does not lie above 0, the pass is reported as training noise. All predictions (training, early stopping and holdout windows, both models on both arms) are saved privately.

**Seed check result (17:46).** $d$ on real by seed: +0.007, +0.021, +0.002, +0.007, +0.002. Mean +0.008 (+0.00001 to +0.015). The interval lies above 0 by 0.00001, so the pass holds by a hair. Seed 1 drives the mean: its null model stopped after 4 epochs and is weaker on both arms (0.261 on real windows, 0.270 on null windows, against about 0.28 for the other seeds). Seed 0 run again gave +0.007 against +0.006 the first time: training is close to repeatable but not exactly.

Seen after the fact, so not a test: the real model's edge on real windows minus its edge on null windows, $[\rho(R, a^{real}) - \rho(N, a^{real})] - [\rho(R, a^{null}) - \rho(N, a^{null})]$, is +0.006, +0.008, +0.010, +0.003, +0.005 over the seeds. This second difference removes how well each model happened to train, which shows up on both arms. On the search set with single seeds it is +0.003 (−0.004 to +0.010).

## Confirmation 2 of try 12, on new data (rule written 17:48, before building the data)

A pass by 0.00001 needs a look at data nobody has seen.

* **Data:** the search stocks' windows (train and val stocks) scored from 2019 on. `explore_t2.build` drops them, so no run has built or scored them. Built with `holdout.py late`, like the holdout. They are out of time: 2019 to 2025, after every training window.
* **Models:** try 12's two models with seeds 0 to 4, trained as in the seed check (all search windows, early stopping on 10% of the stocks drawn with seed 99). Each arm's five predictions are averaged into one ensemble, which removes most of the training noise.
* **Statistics,** both on the new windows, with 90% intervals from 1,000 draws of stocks (the same draws for every statistic):
  1. $d$ on real: ensemble $R$ minus ensemble $N$, rank correlation with $a$ on the real windows (try 12's statistic).
  2. The second difference: (1) minus the same edge on the null windows.
* **Rule:** the CNN judge counts as finding something real about OU's error only if both intervals lie above 0. Also reported: each seed alone, and both ensembles' rank correlations.
* This is the last look at new data for try 12. Whatever comes out is reported.

**Result of confirmation 2 (18:03).** 61,440 real windows of 1,020 stocks (56,026 null windows), scored 2 January 2019 to 17 December 2025.

| | value | 90% interval |
|---|---|---|
| $d$ on real (ensembles) | +0.0045 | +0.0032 to +0.0058 |
| second difference (ensembles) | +0.0032 | +0.0012 to +0.0050 |

Both lie above 0: **the CNN judge counts.** The real ensemble ranks $a$ at 0.249 on the real windows, the null ensemble at 0.245; on the null windows they rank it at 0.264 and 0.262. By seed, $d$ on real is +0.007, +0.022, +0.005, +0.006, −0.000 and the second difference +0.004, +0.001, +0.003, +0.003, +0.004: positive for every seed. The effect is small, about 0.004 on a rank correlation of 0.25.

Not in the rule, to be read with it: the interval draws stocks, and windows of one period share the same market. A check with whole periods drawn is below.

**After confirmation 2, descriptive (`late_inside.py`, 18:06; written after seeing the result, so none of it is a test).**

* **Whole periods drawn** (moving blocks of 12 months of scoring dates, 84 months, 1,000 draws): $d$ on real +0.0025 to +0.0066, second difference +0.0011 to +0.0045. The result holds when whole periods are drawn.
* **What the real ensemble knows that the null ensemble does not.** The difference of their outputs moves with known quantities in the same way on the real and the null windows:

  | known quantity | real windows | null windows |
  |---|---|---|
  | closure | +0.169 | +0.162 |
  | φ | −0.222 | −0.231 |
  | trend | −0.283 | −0.287 |
  | drift | −0.321 | −0.326 |

  Ranks of all known quantities together explain 21% of it on both arms. The same holds for what the sign flip destroys: lag one autocorrelation of the moves −0.036 against −0.021, 5 day variance ratio +0.063 against +0.058, leverage +0.003 against +0.010. So the real specific part is not one of these simple quantities. It shows in every fifth of drift ($d$ on real +0.003 to +0.005).
* **Does it help OU pick windows?** OU's skill (rank correlation of predicted with realised closure) is 0.267 on all real windows. On the half each ensemble rates best it is 0.313 with the real ensemble and 0.311 with the null ensemble. On the null windows: 0.307 and 0.304. The real ensemble picks slightly better on both arms by the same margin, so for picking OU's windows it adds nothing yet beyond the null.

*19:00: runs stopped. No more CRSP runs today. Open: try 11 (7 folds left).*

*23:49: try 11 resumed for its 7 remaining folds (the laptop was free again). The rule is unchanged. The remaining folds also save their train, early stopping and held out predictions.*

*00:17: try 11 finished: +0.004 (−0.010 to +0.019), fails. Tries 1 to 11 all fail; try 12 (the paired test) is the only one that passed. Training rank correlation on the folds with saved predictions: real 0.321 and 0.322, null 0.304 to 0.324, so the transformer fits its training windows about as well as it scores held out ones.*

## Phase 3 preparation: 1985 to 1998, data no model has seen (6 December, 00:19)

The paired test held on the holdout and on 2019 to 2025. The years 1985 to 1998 are a third set no run has touched: no universe, no residuals, no windows were built for them. They allow one look.

* **Built now, without a look:** the universe and the PCA residuals for 1984 to 1998 (`early_data.py`; 1984 is window history only). Then the windows as for the late set. No model is trained or scored on them.
* **The look waits for my decision.** Which judge gets the one look (the base CNN of try 12, or a judge with more inputs such as the stock's factor loadings) is my call.
* **Proposed rule** (to agree before the look): as confirmation 2. Five seeds of the judge trained on the development data as in `confirm_late`, scored on the 1985 to 1998 windows; the paired difference $d$ on real windows (ensemble of z scored predictions) and the second difference must both have a 90% interval above 0 (1,000 draws of stocks), and $d$ must also hold with 12 month blocks drawn.

*00:23: the 1985 to 1998 data are built and no model has scored them. Residuals: 3,792 days, median 1,494 stocks a day (`early_data.py`). Windows (`early_windows.py`, base inputs, A&L screen): 124,782 real and 99,568 null windows of 2,505 stocks, scored 1986-06 to 1998-12; 898 of the stocks also have windows in the development data. The scoring code `confirm_early.py` is written and refuses to run until `early_go.txt` names the rule and the judge I chose.*

## Try 13: the paired test for the judges with more inputs (6 December, 00:42, before the run)

Decision: option 2b of 00:40 (pick the strongest judge on the development data before the one look at 1985 to 1998).

Try 12 used the base CNN only; the CNNs with more inputs only had the standard measure, which cannot see an effect of try 12's size. Try 13 runs try 12's paired test, unchanged, on R3's search set (development data, the same 5 folds of stocks, the same early stopping stocks, seed 0) for two input sets:

* **13a, all:** base plus outside the model (A), the residualization (B and its two channels) and OU's fit (C).
* **13b, allE:** all plus the stock's industry and market beta (part 4's E), the nearest input to the stock's place in the factor structure that R2 asks for.

Each arm's scalars and channels are standardized with that arm's training windows only; a model scores the other arm's windows with its own training statistics. Every prediction (training, early stopping, held out on both arms) is saved privately.

**Rule, as try 12:** a judge passes if the 90% interval over the folds of $d$ (real trained minus null trained, rank correlation with $a$ on the same real windows) lies above 0. Reported with $d$ on the null windows and against try 12's base: +0.008 (+0.001 to +0.015). Nothing here touches the holdout, 2019 to 2025 or 1985 to 1998. Which judge, if any, gets the one look at 1985 to 1998 stays my call; these results inform it.

**Result of try 13 (01:09).** Search set, 5 folds, seed 0; $d$ is the real trained minus the null trained CNN on the same real windows.

| Judge | $d$ on real windows (rule) | $d$ on null windows | second difference (reported) | real / null model on real windows |
|---|---|---|---|---|
| 12, base (for comparison) | +0.008 (+0.001 to +0.015) | −0.005 (−0.014 to +0.005) | +0.003 (−0.004 to +0.010) | 0.281 / 0.273 |
| **13a, all** | **+0.016 (+0.006 to +0.026), passes** | −0.010 (−0.019 to −0.001) | +0.006 (+0.003 to +0.008), positive in every fold | 0.300 / 0.284 |
| 13b, allE | +0.005 (−0.004 to +0.013), fails | +0.000 (−0.006 to +0.006) | +0.005 (+0.002 to +0.007), positive in every fold | 0.290 / 0.285 |

With all signals, the real trained CNN ranks OU's error better than the null trained one on the same windows by about twice try 12's margin. Part of it is a better trained model: the real CNN also does better on the null windows ($d$ on null below 0). The second difference removes that part and stays above 0 in every fold. Adding industry and beta does not help. Training rank correlations (saved predictions): 13a real 0.30 to 0.34, null 0.29 to 0.31; 13b real 0.30 to 0.31, null 0.29 to 0.31. Predictions: `outputs/narrative/cnn_assess/search/paired_<set>_cnn_fold<k>.npz` (private). The search set has now served 14 tries, so only an untouched set can confirm this.

*01:13: the 1985 to 1998 signals are built (`early_signals.py`; `win_early_all_<SAMPLE>.npz`, private), still without any score.* Every signal is present for every window except the bid ask spread (62%: CRSP has few quotes in these years) and turnover and illiquidity (99%). Compared with the development windows (real arm, mean shift in development sd):

* **OU's fit (C) is stable:** every shift under 0.3 sd, sd ratios 0.96 to 1.25.
* **Outside the model (A) and the residualization (B) are not:** the top 18 factors' share −2.7 sd, the bid ask spread +2.5 sd, illiquidity +2.1 sd, the first factor's share in each 50 day block −1.6 sd, turnover −1.5 sd, the stock's $R^2$ on the factors −1.3 sd, the residuals' correlation −0.7 sd with 1.7 times the spread.

So the all signals judge (13a) would meet inputs far from its training range in these years; a failure there could come from the shift rather than from the absence of the effect. The base judge's inputs (the spread's shape, its moves, the market volatility ratio) are scale free. Options for the one look: (1) the base judge; (2) the all judge as trained; (3) the all judge with A and B standardized within each period (fixed before the look, using no outcome). Not decided.

## Try 13a on 2019 to 2025, a robustness check (6 December, 01:14, before the run)

The 2019 to 2025 windows of the search stocks confirmed try 12 (confirmation 2). They have been looked at once, so a second judge on them is a robustness check, not a confirmation. It costs nothing of 1985 to 1998, and its inputs shift less there than in 1985 to 1998 (largest mean shift 1.1 sd, the residuals' correlation; the top 18 factors' share 0.9 sd).

Exactly confirmation 2's procedure with the input set "all": five seeds, each training the real and the null CNN on all development windows (early stopping on 10% of the stocks, rng 99), each arm standardized with its own training windows; both scored on the real and the null 2019 to 2025 windows; z scored ensemble over the seeds. **Reading, as confirmation 2:** $d$ on real windows and the second difference both have a 90% interval above 0 over 1,000 draws of stocks; reported also with 12 month blocks. Every prediction is saved privately.

**Result (01:37): try 13a does not hold on 2019 to 2025.** 61,440 real and 56,026 null windows, five seeds, z scored ensemble:

| | Try 13a, all | Try 12, base (confirmation 2) |
|---|---|---|
| $d$ on real windows | −0.000 (−0.002 to +0.002) | +0.004 (+0.003 to +0.006) |
| second difference | +0.001 (−0.001 to +0.004) | +0.003 (+0.001 to +0.005) |
| $d$, 12 month blocks | −0.000 (−0.002 to +0.003) | +0.002 to +0.007 |
| $d$ by seed | −0.013, +0.026, −0.004, −0.007, +0.011 | +0.007, +0.022, +0.005, +0.006, −0.000 |

The all signals judge's larger margin on the search set does not carry to new years, and it swings more from seed to seed (−0.013 to +0.026, against −0.000 to +0.022). The base judge stays the only one confirmed outside the search set. For the one look at 1985 to 1998 this points to the base judge, whose inputs also do not shift between periods. Predictions: `outputs/narrative/cnn_assess/search/late_preds_cnn_all_seed<k>.npz` (private); aggregates `results/narrative/cnn_assess/search/confirm_late_cnn_all.json`.

*01:43: `confirm_early.py` takes the judge as its first argument (base or all); `early_go.txt` must name it (`set=base` or `set=all`). Smoke test, no judge trained or scored: the early inputs have the development data's shapes and names (base 3 channels; all 5 channels and 27 scalars, all finite, 0.3% of scalars clipped at 5 sd), and the summary runs on random predictions written to a scratch folder (16 s for 50 draws, so about 5 minutes for 1,000). Nothing was written to `results/` or to the prediction folder.*

## Confirmation 3 of try 12: 1985 to 1998 (rule written 10:10, before the look)

I chose the judge on 6 December: the base CNN of try 12. It is the only judge confirmed twice (holdout and 2019 to 2025), and its inputs (the spread, its moves and the market volatility ratio) are relative, so the input shift of these years (up to 2.7 sd in the market and residualization signals) does not reach it.

* **Data:** the 1985 to 1998 windows (`early_windows.py`, base inputs, A&L screen), real and sign flip. No model has scored them.
* **Models:** try 12's two models with seeds 0 to 4, trained exactly as in confirmation 2 (all development windows, early stopping on 10% of the stocks drawn with seed 99). Each arm's five z scored predictions are averaged into one ensemble.
* **Statistics,** with 90% intervals from 1,000 draws of stocks (the same draws for both): (1) $d$ on real, ensemble $R$ minus ensemble $N$, rank correlation with $a$ on the real windows; (2) the second difference, (1) minus the same edge on the null windows.
* **Rule, as confirmation 2:** the judge counts on 1985 to 1998 only if both intervals lie above 0. The proposal of 00:19 also asked $d$ to hold with 12 month blocks drawn; that interval is reported with its own verdict and is not part of the rule. Also reported: each seed alone, and the stocks that never appear in the development data on their own.
* One look: whatever comes out is reported. If it fails, the result reads "holds after 2000, not before".
* Code: `python narrative/cnn_assess/confirm_early.py base seed 0 1 2 3 4`, then `base summary`; `early_go.txt` names `set=base`. Every prediction is saved privately; aggregates in `results/narrative/cnn_assess/search/confirm_early_cnn_base.json`.

**Result of confirmation 3 (10:25).** 124,782 real windows of 2,505 stocks (99,568 null windows), scored 1986-06 to 1998-12.

| | value | 90% interval (stocks) | 90% interval (12 month blocks) |
|---|---|---|---|
| $d$ on real (ensembles) | +0.0048 | +0.0037 to +0.0060 | +0.0030 to +0.0065 |
| second difference (ensembles) | +0.0054 | +0.0039 to +0.0071 | +0.0035 to +0.0067 |

Both stock intervals lie above 0: **the CNN judge counts on 1985 to 1998.** The 12 month block intervals lie above 0 as well. The real ensemble ranks $a$ at 0.246 on the real windows, the null ensemble at 0.241; on the null windows they rank it at 0.268 and 0.269. By seed, $d$ on real is +0.009, +0.015, +0.006, +0.004, +0.007 (positive for every seed) and the second difference +0.009, +0.002, +0.005, −0.001, +0.013 (positive for four of five). On the 1,607 stocks with no window in the development data (60,999 real windows), $d$ is +0.005 and the second difference +0.006. The size matches the 2019 to 2025 look ($d$ +0.0045): the small real signal of try 12 holds in three periods (to 2018, 1985 to 1998, 2019 to 2025). Predictions: `outputs/narrative/cnn_assess/search/early_preds_cnn_base_seed<k>.npz` (private); aggregates `results/narrative/cnn_assess/search/confirm_early_cnn_base.json`.
