# The CNN with target 2 (closure): search for a better setup

*Written by `explore_t2.py`, updated 01 December 2026 16:01 after each variant. Instructions: Thies, 1 December 2026. Development data only for the comparison: training and validation stocks, windows whose last day is on or before 2018-12-31; 5 fold cross validation grouped by stock (seed 0), training on 4 folds with early stopping on 10% of their stocks, evaluation on the held out fold; real and sign flip null with the same stocks and folds. Each variant changes one thing from the base. Numbers: mean over the 5 folds, 90% interval mean $\pm t_{0.95,4}\,s/\sqrt 5$ from the fold spread. Closure baseline: $\frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(1 - \tfrac{1}{H}\sum_{k=1}^{H}\hat\phi^{k}\right)$ for each variant's own window, $H$ and screen. Aggregates: `results/narrative/cnn_crsp/v2/explore/`.*

*Run history:* the first run (11:06) was stopped by Claude Code for low system memory after 4 variants. It was resumed with the memory stop disabled, 'screen: none' skipped, and a TCN added as a second architecture with the same training settings: 288,065 parameters against Phase3CNN's 290,337; dilations 1, 2, 4, 8, 16, kernel 3, two causal convolutions per residual block, receptive field 125 days. The TCN with $H = 5$ was dropped before running, for time (Thies: the CNN with $H = 5$ was the weakest row, so the TCN version was unlikely to change the pick).

## Summary

Rank correlation with the target. "Minus closure" is the model's rank correlation minus the closure baseline's on the same windows; "real minus null" is the model's.

| Variant | Windows (dev, real / null) | Closure real / null | CNN real / null | **CNN minus closure, real** | CNN minus closure, null | CNN real minus null | TCN real / null | **TCN minus closure, real** | TCN minus closure, null | TCN real minus null |
|---|---|---|---|---|---|---|---|---|---|---|
| Base (126 days, H 10, half life < 10, volatility aware) | 41,414 / 35,117 | +0.289 / +0.282 | +0.316 / +0.309 | **+0.027 (+0.025 to +0.029)** | +0.027 (+0.016 to +0.038) | +0.007 (-0.006 to +0.020) | +0.308 / +0.303 | **+0.019 (+0.017 to +0.022)** | +0.020 (+0.016 to +0.025) | +0.005 (-0.007 to +0.018) |
| Closure baseline, phi and gap as extra scalars | 41,414 / 35,117 | +0.289 / +0.282 | +0.316 / +0.317 | **+0.028 (+0.024 to +0.031)** | +0.035 (+0.033 to +0.037) | -0.001 (-0.018 to +0.016) | +0.310 / +0.306 | **+0.021 (+0.017 to +0.026)** | +0.024 (+0.015 to +0.032) | +0.004 (-0.010 to +0.018) |
| Window 60 days (fit 1 to 50), H 10 | 107,565 / 102,290 | +0.307 / +0.282 | +0.339 / +0.326 | **+0.032 (+0.030 to +0.034)** | +0.044 (+0.043 to +0.045) | +0.013 (+0.007 to +0.019) | +0.334 / +0.320 | **+0.027 (+0.023 to +0.031)** | +0.037 (+0.035 to +0.040) | +0.014 (+0.006 to +0.022) |
| H 5 | 38,518 / 32,529 | +0.247 / +0.239 | +0.263 / +0.259 | **+0.016 (+0.010 to +0.023)** | +0.020 (+0.013 to +0.026) | +0.004 (-0.011 to +0.020) | dropped before running, for time (Thies, 1 December 2026: the CNN with H 5 was the weakest row) |  |  |  |
| H 20 | 47,964 / 41,313 | +0.319 / +0.310 | +0.351 / +0.353 | **+0.033 (+0.029 to +0.036)** | +0.043 (+0.036 to +0.050) | -0.002 (-0.009 to +0.005) | +0.341 / +0.343 | **+0.022 (+0.015 to +0.028)** | +0.033 (+0.024 to +0.041) | -0.002 (-0.019 to +0.015) |
| Screen: none | skipped | | | | | | | | | |
| Screen: A&L, tau < 30 | 93,378 / 84,762 | +0.257 / +0.244 | +0.296 / +0.278 | **+0.038 (+0.036 to +0.040)** | +0.033 (+0.026 to +0.041) | +0.018 (+0.000 to +0.036) | +0.289 / +0.275 | **+0.032 (+0.030 to +0.034)** | +0.030 (+0.027 to +0.033) | +0.015 (-0.000 to +0.029) |
| Screen: half life < 5 | 8,332 / 6,253 | +0.299 / +0.299 | +0.200 / +0.171 | **-0.099 (-0.202 to +0.004)** | -0.128 (-0.200 to -0.057) | +0.029 (-0.119 to +0.177) | +0.272 / +0.277 | **-0.027 (-0.057 to +0.003)** | -0.022 (-0.048 to +0.005) | -0.006 (-0.044 to +0.033) |
| Input: shape only | 41,414 / 35,117 | +0.289 / +0.282 | +0.310 / +0.302 | **+0.022 (+0.018 to +0.025)** | +0.020 (+0.011 to +0.028) | +0.008 (+0.003 to +0.013) | +0.303 / +0.298 | **+0.014 (+0.010 to +0.018)** | +0.015 (+0.013 to +0.018) | +0.005 (-0.003 to +0.014) |
| Input: plus context (turnover, cap rank, dispersion) | 41,414 / 35,117 | +0.289 / +0.282 | +0.317 / +0.315 | **+0.028 (+0.024 to +0.033)** | +0.032 (+0.027 to +0.037) | +0.003 (-0.010 to +0.016) | +0.309 / +0.305 | **+0.020 (+0.015 to +0.025)** | +0.022 (+0.017 to +0.027) | +0.005 (-0.002 to +0.011) |

## Pattern

*Automatic summary after 17 rows (16:01).* The model beats the closure baseline on real data (interval above 0) in 15 of 17 rows; the largest gap is CNN `screen_al` (+0.038 (+0.036 to +0.040)). The gap over the closure baseline is larger on real data than on the null in: CNN `base`, CNN `screen_al`, TCN `screen_al`, CNN `screen_hl5`, CNN `shape`. Real minus null has an interval above 0 in: CNN `n60`, TCN `n60`, CNN `screen_al`, CNN `shape`. Rows meeting the pick rule so far: CNN `screen_al`, CNN `shape`. Across the 8 variants run with both models, the TCN's gap over the closure baseline on real data differs from the CNN's by +0.003 on average.

## The pick

**Picked on the development data, before the test run:** CNN, `screen_al` (Screen: A&L, tau < 30): minus closure +0.038 (+0.036 to +0.040) on real against +0.033 (+0.026 to +0.041) on the null, real minus null +0.018 (+0.000 to +0.036). Qualifying rows: CNN `screen_al`, CNN `shape`; the pick has the largest gap over the closure baseline on real data among them. Recorded at 15:51; the test run follows.

## Test period result of the pick

CNN, variant `screen_al`. Test stocks, windows from 2019; evaluation and decision rule of `DESIGN.md` (90% intervals from 2,000 bootstrap resamples of test months). Test windows: real 3,478 (110 stocks), null 3,297. Epochs: real 9 (best 6), null 6 (best 3).

| | Real | Null |
|---|---|---|
| CNN | +0.313 (+0.286 to +0.340) | +0.277 (+0.252 to +0.302) |
| closure baseline | +0.292 (+0.266 to +0.318) | +0.234 (+0.206 to +0.262) |
| four window features | +0.095 (+0.070 to +0.119) | +0.099 (+0.071 to +0.128) |
| CNN, given trend | +0.307 (+0.279 to +0.334) | +0.274 (+0.250 to +0.298) |

| Difference | Value |
|---|---|
| CNN real minus null | +0.036 (+0.000 to +0.071) |
| CNN real minus null, given trend | +0.033 (-0.004 to +0.069) |
| CNN minus closure, real | +0.021 (+0.003 to +0.038) |
| CNN minus closure, null | +0.044 (+0.020 to +0.066) |
| CNN minus four features, real | +0.218 (+0.190 to +0.247) |
| closure real minus null | +0.059 (+0.021 to +0.094) |

**Decision rule:** beats closure True, beats four features True, beats null True, given trend False: **does not count**.

## Details per row

* **CNN, Base (126 days, H 10, half life < 10, volatility aware)** (284 s): development windows real 167,253, after the jump filter 149,865, after the screen 41,414 (1,629 stocks); null after the screen 35,117. Epochs real [6, 8, 7, 11, 5], null [5, 13, 11, 8, 12]. Closure real minus null +0.006 (-0.008 to +0.021).
* **TCN, Base (126 days, H 10, half life < 10, volatility aware)** (1684 s): development windows real 167,253, after the jump filter 149,865, after the screen 41,414 (1,629 stocks); null after the screen 35,117. Epochs real [6, 8, 5, 6, 5], null [5, 6, 6, 5, 5]. Closure real minus null +0.006 (-0.008 to +0.021).
* **CNN, Closure baseline, phi and gap as extra scalars** (454 s): development windows real 167,253, after the jump filter 149,865, after the screen 41,414 (1,629 stocks); null after the screen 35,117. Epochs real [8, 7, 6, 7, 10], null [11, 13, 11, 9, 9]. Closure real minus null +0.006 (-0.008 to +0.021).
* **TCN, Closure baseline, phi and gap as extra scalars** (1593 s): development windows real 167,253, after the jump filter 149,865, after the screen 41,414 (1,629 stocks); null after the screen 35,117. Epochs real [7, 5, 8, 4, 6], null [6, 6, 7, 4, 6]. Closure real minus null +0.006 (-0.008 to +0.021).
* **CNN, Window 60 days (fit 1 to 50), H 10** (613 s): development windows real 174,607, after the jump filter 166,211, after the screen 107,565 (1,821 stocks); null after the screen 102,290. Epochs real [5, 5, 12, 9, 8], null [6, 9, 11, 9, 7]. Closure real minus null +0.025 (+0.017 to +0.032).
* **TCN, Window 60 days (fit 1 to 50), H 10** (2374 s): development windows real 174,607, after the jump filter 166,211, after the screen 107,565 (1,821 stocks); null after the screen 102,290. Epochs real [6, 6, 5, 7, 7], null [7, 7, 7, 7, 8]. Closure real minus null +0.025 (+0.017 to +0.032).
* **CNN, H 5** (456 s): development windows real 167,253, after the jump filter 149,126, after the screen 38,518 (1,612 stocks); null after the screen 32,529. Epochs real [8, 10, 11, 7, 7], null [9, 10, 7, 9, 12]. Closure real minus null +0.008 (-0.008 to +0.023).
* **CNN, H 20** (717 s): development windows real 167,253, after the jump filter 151,342, after the screen 47,964 (1,655 stocks); null after the screen 41,313. Epochs real [11, 10, 8, 6, 14], null [8, 8, 6, 7, 7]. Closure real minus null +0.009 (-0.001 to +0.018).
* **TCN, H 20** (911 s): development windows real 167,253, after the jump filter 151,342, after the screen 47,964 (1,655 stocks); null after the screen 41,313. Epochs real [5, 6, 7, 8, 6], null [7, 6, 5, 7, 6]. Closure real minus null +0.009 (-0.001 to +0.018).
* **CNN, Screen: A&L, tau < 30** (915 s): development windows real 167,253, after the jump filter 149,865, after the screen 93,378 (1,712 stocks); null after the screen 84,762. Epochs real [11, 13, 8, 8, 7], null [6, 5, 9, 11, 7]. Closure real minus null +0.013 (+0.000 to +0.026).
* **TCN, Screen: A&L, tau < 30** (1773 s): development windows real 167,253, after the jump filter 149,865, after the screen 93,378 (1,712 stocks); null after the screen 84,762. Epochs real [5, 6, 8, 7, 7], null [7, 4, 7, 8, 6]. Closure real minus null +0.013 (+0.000 to +0.026).
* **CNN, Screen: half life < 5** (107 s): development windows real 167,253, after the jump filter 149,865, after the screen 8,332 (1,308 stocks); null after the screen 6,253. Epochs real [6, 20, 16, 6, 6], null [9, 6, 6, 11, 9]. Closure real minus null -0.000 (-0.029 to +0.029).
* **TCN, Screen: half life < 5** (137 s): development windows real 167,253, after the jump filter 149,865, after the screen 8,332 (1,308 stocks); null after the screen 6,253. Epochs real [6, 9, 6, 7, 6], null [6, 6, 6, 6, 7]. Closure real minus null -0.000 (-0.029 to +0.029).
* **CNN, Input: shape only** (446 s): development windows real 167,253, after the jump filter 149,865, after the screen 41,414 (1,629 stocks); null after the screen 35,117. Epochs real [10, 8, 8, 13, 12], null [8, 7, 6, 7, 9]. Closure real minus null +0.006 (-0.008 to +0.021).
* **TCN, Input: shape only** (980 s): development windows real 167,253, after the jump filter 149,865, after the screen 41,414 (1,629 stocks); null after the screen 35,117. Epochs real [5, 5, 5, 4, 5], null [5, 6, 7, 5, 4]. Closure real minus null +0.006 (-0.008 to +0.021).
* **CNN, Input: plus context (turnover, cap rank, dispersion)** (682 s): development windows real 167,253, after the jump filter 149,865, after the screen 41,414 (1,629 stocks); null after the screen 35,117. Epochs real [7, 6, 8, 8, 5], null [7, 11, 7, 7, 11]. Closure real minus null +0.006 (-0.008 to +0.021).
* **TCN, Input: plus context (turnover, cap rank, dispersion)** (1482 s): development windows real 167,253, after the jump filter 149,865, after the screen 41,414 (1,629 stocks); null after the screen 35,117. Epochs real [5, 5, 6, 7, 5], null [6, 6, 6, 5, 6]. Closure real minus null +0.006 (-0.008 to +0.021).
