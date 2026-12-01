# CNN on CRSP, second design: prechecks

*Written by `prechecks2.py write` (Claude), 01 December 2026 01:24, before any full CNN training. Criteria fixed in `DESIGN.md` (Prechecks). Results: `results/narrative/cnn_crsp/v2/prechecks/*.json`.*

**Overall: NOT all prechecks pass; the CNN run is skipped.**

| Precheck | Result | Passes |
|---|---|---|
| 1, 2. Leakage, target and null tests (`test_cnn2.py`) | 10 passed in 7.30s | True |
| 3. Shuffled labels (20% of training stocks, 5 epochs) | validation rank correlation -0.013, bound $\pm$0.076 (1,546 windows) | True |
| 4a. Positive control, OU with per window strength | test rank correlation real +0.031 (-0.008, +0.074); sign flip +0.122 (+0.073, +0.176); real minus null -0.090 (-0.163, -0.024) | False |
| 4b. Positive control, reversion only in high market volatility | volatility aware +0.107 (+0.050, +0.167); shape only +0.100 (+0.038, +0.161); difference +0.007 (-0.015, +0.029) | False |
| 5. Smoke run (5% of training stocks, 3 epochs) | real: 18 s, peak 1.49 GB, 2.77 GB free at the end; null: 1 s, peak 1.49 GB; one batch overfit: loss 0.00236 to 0.000171 (7.3%) | True |

## The CNN's power check (positive controls, synthetic)

* **(a) OU with per window strength** (400 synthetic stocks on CRSP's 6,791 trading days, 252 day segments with OU share $\pi \sim U(0, 0.8)$ and $b \sim U(0.80, 0.97)$; windows {'train': 41405, 'val': 1434, 'test': 2597}): the CNN reaches a test rank correlation of 0.031 on real and 0.122 on the sign flip; real minus null -0.090 (-0.163 to -0.024). The null alone is clearly positive, as `DESIGN.md` expects: under a random walk the demeaned OU forecast predictably loses when the last fit day is far from the window mean, so the measure of reversion is real minus null.
* **(b) Reversion only when market volatility is high** (`simulate_market_regime`, 300 stocks, OU share 0.8 on stress days in every stock; windows {'train': 26588, 'val': 931, 'test': 1421}): volatility aware 0.107, shape only 0.100, difference 0.007 (-0.015 to 0.029).

Intervals: 90%, bootstrap over test stocks (1,000 draws); synthetic splits use the CRSP rules (stocks 80/10/10 with seed 42, training to 2014, validation 2015 to 2018, test from 2019) on CRSP's trading day calendar.

## Why the CNN run is skipped (written by Claude, 1 December 2026, after the prechecks)

Prechecks 4a and 4b fail; by the rule given before the run ("if any fails, skip the CNN run, write down why"), no full CNN training on CRSP was run, and `REPORT.md` and the narrative's CNN sentences are not written.

* **4a fails for lack of a learnable target, not for a code fault.** A diagnostic on the same synthetic windows, with no training (`narrative/RUNS.md`, 1 December), finds that the planted reversion is visible on average: the share of windows with a positive target is 0.562 on the planted series against 0.525 on its sign flip. But hardly anything ranks the target within the screened windows: the Spearman correlation with the target is 0.016 for Baseline 1 (the in-window CRPS skill), 0.013 for $-\hat\phi$ and 0.021 for the distance of the last fit day from the window mean. On the null, that distance reaches 0.077, which is the predictable loss of a demeaned OU forecast under a random walk (`DESIGN.md`). So with 5 scored days, among windows that already pass the half life screen, the CRPS skill is almost pure noise even when the series truly reverts with known, varying strength. The CNN's 0.031 on the planted series is in line with that; its 0.122 on the null is the distance effect.
* **4b:** both inputs reach about 0.10, the volatility aware one only 0.007 more (−0.015 to 0.029). The market volatility channel gives the CNN nothing beyond what the shape of the window already carries in this setup.
* **What it means for the CRSP question:** with this target and screen, a CNN that found nothing on CRSP would not have been evidence of no structure, because it finds next to nothing where structure was planted. The checks that passed (leakage, target, shuffled labels, smoke run, one batch overfit) show that the pipeline itself works.
* **What could give the CNN power** (not run; for Thies to decide):
  * a longer scored horizon or a target that averages over more days;
  * a target defined on reversion over the window (for example the realized drift toward the mean) instead of a 5 day CRPS ratio;
  * a positive control with stronger, more persistent per window reversion, to find the size the pipeline can detect.

## Target 2

*Written by `prechecks_t2.py write` (Claude), 01 December 2026 10:37. Design: `DESIGN.md`, "Target 2" (closure over 10 days in $\sigma_{\text{pre}}$ units, windows every 20 days, half life under 10 days, Huber on the target scaled by its training sd, patience 3). Same synthetic setups and pass criteria as 4a and 4b above. Results: `results/narrative/cnn_crsp/v2/prechecks/t2_*.json`.*

**Overall: NOT both pass; no CRSP training.**

| Precheck | Result | Passes |
|---|---|---|
| 4a. OU with per window strength (volatility aware) | real +0.455 (+0.413 to +0.494); sign flip +0.358 (+0.305 to +0.407); real minus null +0.097 (+0.029 to +0.168) | True |
| 4b. Reversion only in high market volatility | volatility aware +0.318 (+0.264 to +0.376); shape only +0.324 (+0.270 to +0.377); difference -0.005 (-0.031 to +0.024) | False |

* **4a counts (real):** 128,400 windows, 128,400 pass the jump filter, 48,167 also the screen; train 21,839, validation 768, test 1,372. Sign flip: 28,972 after filter and screen, test 810.
* **4a epochs:** real stopped after 8 (best 5); sign flip after 8 (best 5).
* **4a target on the test windows:** mean -0.461 real, -0.680 sign flip; share positive 0.357 and 0.316.
* **4a, the closure baseline** (no training; reported, not a criterion): rank correlation 0.453 real, 0.376 sign flip; real minus null +0.076 (+0.006 to +0.148).
* **4b counts:** 30,039 windows after filter and screen; train 14,125, validation 488, test 763. Epochs: volatility aware 7 (best 4), shape only 8 (best 5). Closure baseline: 0.313.

Intervals: 90%, bootstrap over test stocks (1,000 draws).

### Why step 2 is not run (written by Claude, 1 December 2026, after both checks)

4b fails, so by the rule given with the redesign ("if either fails, stop and report; no CRSP training") the CNN was not trained on CRSP and `REPORT.md` is not written.

* **4a now passes clearly.** The new target is learnable where reversion is planted: rank correlation 0.455 against 0.031 with the CRPS target, and real beats the null. The CNN does about as well as the closure baseline with no training (0.453 real, real minus null +0.076): on this control it learns roughly what the in-window $\hat\phi$ and the gap already say.
* **4b fails because the market volatility channel adds nothing**, not because nothing is learned: both inputs reach about 0.32. A plausible reason, not checked: in `simulate_market_regime` each stock's own idiosyncratic variance doubles in stress, so the window's own moves (in the shape only input, through $\Delta z^2$) already show when stress is on, and the market wide channel carries no extra information. If so, 4b as built cannot show the value of the market channel, and the failure says little about the CNN's power on CRSP. That is a question for Thies: keep 4b as the gate, or change the control (for example stress without the variance increase) before deciding on step 2.

### Override (Thies's decision, 1 December 2026, recorded before the CRSP training)

Step 2 runs despite 4b. Reason: 4a, the power check, passes (real 0.455, real minus null +0.097, from +0.029 to +0.168). 4b cannot separate the market channel from the stock's own volatility, because `simulate_market_regime` doubles idiosyncratic variance in stress, so the shape only input already sees the stress; its failure is uninformative about the CNN. Recorded in `DESIGN.md` ("Target 2"). Results: `REPORT.md`.
