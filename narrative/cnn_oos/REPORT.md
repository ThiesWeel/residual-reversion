# The CNN on an out-of-sample target: report

*Written by Claude, 30 November 2026, to the design in `DESIGN.md` (written before any run). Aggregates: `results/narrative/cnn_oos/metrics.csv`, `differences.csv`, `verdict.csv`, `filter.csv`, `train_*.json`. Run log: `narrative/RUNS.md`.*

## The question

Can a CNN predict, from the first 106 days of a 126 day window, whether a one step OU forecast beats the random walk over the 20 days after them (days 107 to 126)? This closes a gap in E1: until now, "out of sample failed" rested only on a correlation between the in-window score and the gain after the window. Here the CNN is trained on the out-of-sample target itself.

## What was run

* **Data:** your 381 Fama-French portfolios and 116 FF5 residual stock series, rebuilt with your functions: 772,085 windows, exactly the number of your stored windows (685,610 + 86,475). The sign flip null: every series flipped (`flipped`, seed per series), the windows rebuilt, everything repeated.
* **Split:** your ticker split (seed 42, 80/10/10). Train and validation windows end before 2020; test windows start their target on or after 1 January 2020. V1: 506,613 training, 60,499 validation, 14,508 test windows (the same counts on the null).
* **CNN:** your `Phase3CNN` unchanged, your training settings; early stopping on the validation tickers (V1 stopped after 14 epochs on real data, 12 on the null). One adaptation: the target clipped to its training 1st and 99th percentiles (V1 real: −1.09 to 0.11), because the out-of-sample target has a different range from your in-window label.
* **Baselines:** (1) the in-window gain of the same AR(1) fit on days 1 to 106; (2) your four features with a linear regression (rank, $R^2$) and your balanced logistic regression (AUC).
* **Intervals:** 90%, 2,000 bootstrap draws of the 75 calendar months of the test windows' first target day; real and null drawn with the same months.

## Results on the test set (primary target: relative MAE gain over days 107 to 126)

Share of test windows where OU beat the random walk after the window: 36% real, 34% null.

| Variant | Sample | CNN rank corr. | CNN AUC | Baseline 1 rank corr. | Baseline 2 rank corr. |
|---|---|---|---|---|---|
| V1 (main, 14,508 windows) | real | 0.216 (0.167 to 0.264) | 0.577 | −0.107 | 0.177 |
| V1 | sign flip | 0.363 (0.341 to 0.385) | 0.644 | −0.102 | 0.258 |
| V2 (filter, 748 / 347 windows) | real | 0.130 (0.030 to 0.224) | 0.552 | −0.110 | 0.160 |
| V2 | sign flip | 0.227 (0.108 to 0.352) | 0.596 | −0.183 | 0.280 |
| V3 (pre-window drift, 14,016) | real | 0.047 (0.014 to 0.082) | 0.525 | −0.078 | 0.123 |
| V3 | sign flip | 0.184 (0.159 to 0.208) | 0.571 | −0.056 | 0.152 |

$R^2$ of the CNN: 0.070 (V1 real), 0.143 (V1 null); Baseline 1's $R^2$ is strongly negative everywhere (it is not a calibrated forecast of the target, only a ranking).

**The decision rule** (rank correlation, 90% intervals of the differences):

| Variant | CNN minus Baseline 1 | CNN minus Baseline 2 | CNN real minus null | CNN counts |
|---|---|---|---|---|
| V1 | +0.323 (0.243 to 0.398) | +0.039 (0.000 to 0.079) | **−0.146 (−0.195 to −0.100)** | **no** |
| V2 | +0.240 (0.100 to 0.372) | −0.029 (−0.124 to 0.058) | −0.097 (−0.267 to 0.072) | no |
| V3 | +0.125 (0.067 to 0.185) | −0.076 (−0.123 to −0.032) | −0.136 (−0.177 to −0.097) | no |

**The V2 filter** passes 6.1% of real portfolio windows and 7.1% of random walks matched to them in length, volatility and prior drift; 3.9% of real stock windows against 3.7% of matched random walks; on the null 3.5% and 4.5%. It does not separate realistic trends from random walk drift, and its real and null test sets differ in size (748 against 347), so V2 is thin and its real against null comparison uses different windows.

## Verdict

**Under the decision rule, the CNN does not count in any variant.** In V1, the main variant, it beats both baselines on real data, but the same pipeline does better on spreads whose reversion was removed: the real rank correlation is 0.15 lower than the null's, with an interval below zero. The other models show the same pattern (Baseline 2 is also lower on real data than on the null). So the part of the target that a model can predict from the window is there without any reversion: it is a property of how the target is built from noise, not a sign of OU behaviour. Baseline 1 is negative on real data and on the null alike: a better in-window fit goes with a worse OU forecast afterwards, as E1 found with the deciles.

**What this rules out, and what it leaves open.**
* *Less likely:* that your CNN failed out of sample only because it was trained on the in-window label. Trained on the out-of-sample target itself, it learns something, but nothing beyond what it learns on spreads without reversion. Also less likely: that a simple trend filter (V2) or a pre-window drift (V3) changes this.
* *Cannot distinguish:* why real windows are less predictable than null windows. Most probable explanation (a hypothesis, see below): the sign flip keeps every move's size and timing, so volatility clustering and fat tails are identical in real and null windows; what it removes is the slow drift (the equity premium in the excess-return portfolios, residual drift in the stocks) and the short-lag autocorrelation of daily moves. On the null, the 20 days after the window are independent, sign-symmetric noise around the window's end, so the target is a cleaner function of the window's geometry (where the window ends relative to its fitted line, the fitted $\phi$ and $\sigma$), which the CNN can learn; on real data, drift and autocorrelation add a part of the target that the window's shape does not determine. Not tested; the test would be to rerun on the drift preserving null and on a block sign flip (which keeps short-lag dependence): if the gap to real data closes there, this is the explanation.
* *Untested:* other targets (a likelihood, longer horizons), other architectures, CRSP residual windows.
* *Scope:* daily Fama-French portfolios and FF5 residual stocks, 126 day windows, 20 day target, test years 2020 to 2026.

## What this means for E1 and the narrative

E1 can now say: *trained on the right target too, the CNN found nothing beyond the null* (within this setup). It is not stated more strongly: the CNN does learn a predictable component of the target; that component is equally present, in fact larger, when there is no reversion.

## Deeper analysis: how much is trend strength?

*Added 30 November 2026, from the stored predictions and windows only (`narrative/cnn_oos/analysis.py`; `results/narrative/cnn_oos/trend_deciles.csv`, `trend_partial.csv`, `trend_breakdown.csv`; figure `results/narrative/evidence/E1_oos_trend.png`).*

**What was measured.** Per test window, trend strength on days 1 to 106: the absolute t-statistic of the in-window slope, $|t|$, and the drift in daily sd units, $|b| \cdot 106 / \sigma$ ($\sigma$ the sd of the daily changes on those days). Per decile of $|t|$: the mean target, the CNN's mean prediction, the CNN's rank correlation within the decile and the share of windows where OU wins. Then the partial rank correlation of the CNN with the target, removing both trend measures (ranks regressed out linearly), and the same for Baseline 2 refitted without its trend feature; 90% intervals from 2,000 month bootstrap draws, real and null drawn together.

**Per decile (V1).** The gain after the window falls with trend strength: from −0.063 in the weakest decile to −0.276 in the strongest on real data, from −0.103 to −0.360 on the null; OU wins in 42% of the weakest and 27% of the strongest real windows. With the line extended over the target days, a strong in-window trend makes OU lean on an extrapolated line, so this part of the target is mechanical. Trend strength alone ranks the target equally on real data and the null (0.168, 0.120 to 0.213; and 0.167). In V3 (no in-window line) the target does not fall with trend strength (−0.058 to −0.023 real).

**Partial rank correlations, controlling for trend strength:**

| | Real | Sign flip null | Real minus null |
|---|---|---|---|
| V1 CNN, raw | 0.216 | 0.363 | −0.146 (−0.195 to −0.100) |
| V1 CNN, given trend | 0.136 (0.094 to 0.180) | 0.293 | −0.157 (−0.202 to −0.110) |
| V1 Baseline 2 without trend, given trend | 0.004 (−0.035 to 0.043) | 0.105 | −0.101 (−0.141 to −0.060) |
| V3 CNN, raw | 0.047 | 0.184 | −0.136 (−0.177 to −0.097) |
| V3 CNN, given trend | 0.017 (−0.019 to 0.053) | 0.127 | −0.110 (−0.155 to −0.064) |
| V3 Baseline 2 without trend, given trend | 0.046 (0.014 to 0.078) | 0.073 | −0.027 (−0.065 to 0.011) |

**Breakdown.** Portfolios and stocks agree (V1 CNN: 0.223 and 0.197 real, 0.372 and 0.338 null). By test year (V1) the real rank correlation ranges from 0.154 to 0.284 and the null's from 0.244 to 0.391; real is below null in every year, closest in 2023 (0.284 against 0.317). 2026 has only 272 test windows.

**The answer.**
* **How much of the CNN's predictability is trend strength:** about a third in V1 (0.216 falls to 0.136 once trend strength is removed), and nearly all of it in V3 (0.047 to 0.017, an interval that includes zero). Your four features without the trend one predict nothing on real data once trend is removed (0.004).
* **How much of the null's advantage is trend strength:** none. Trend strength predicts the target equally on real data and the null, and after removing it the null still leads by 0.157 (V1) and 0.110 (V3). Within each trend decile the CNN ranks null windows better than real ones (V1: 0.22 to 0.49 against 0.03 to 0.35).
* **Is anything left once trend is controlled for:** on real data, a rank correlation of 0.136 in V1 and about zero in V3; in both, less than on spreads without reversion. Nothing beyond the null remains.
* *Not examined:* what makes null windows more predictable than real ones. Most probable explanation, a hypothesis (corrected 30 November: an earlier version blamed volatility clustering, which the sign flip keeps): the sign flip keeps every move's size and timing, so volatility clustering and fat tails are identical in real and null windows; what it removes is the slow drift (the equity premium in the excess-return portfolios, residual drift in the stocks) and the short-lag autocorrelation of daily moves. On the null, the 20 days after the window are independent, sign-symmetric noise around the window's end, so the target is a cleaner function of the window's geometry (where the window ends relative to its fitted line, the fitted $\phi$ and $\sigma$), which the CNN can learn; on real data, drift and autocorrelation add a part of the target that the window's shape does not determine. Not tested; the test would be to rerun on the drift preserving null and on a block sign flip (which keeps short-lag dependence): if the gap to real data closes there, this is the explanation.

## Reproducibility (config driven rerun, 30 November 2026)

Every setting now lives in `narrative/cnn_oos/cnn_config.yaml` (frozen as `cnn_config_run1.yaml`, read only), and `build.py`, `train.py`, `report.py` and `analysis.py` read it. With the run 1 config:
* the windows rebuild **identically** (all 22 arrays, real and null);
* the report recomputes run 1's metrics, differences and verdict from the stored predictions (largest difference $1.1 \cdot 10^{-16}$, summation order);
* a retrain of V1 real reproduces the split, the targets and both baselines exactly, but **not the CNN**: the same config and seed gave a rank correlation of 0.239 against 0.216, and the two networks' predictions correlate 0.80, because the GPU kernels are not deterministic (`deterministic: false`, as in run 1). That training variation (about 0.02) is small next to the real minus null gap (−0.146), but the decision rule's intervals do not include it.
