# Heterogeneity or no signal: report

*Written by Claude, 2026-11-29, on the design approved the same day (`DESIGN.md`, with its "Changes after approval" log). Results files in `results/narrative/heterogeneity/`. The figures are in `notebooks/evidence/E6_heterogeneity.ipynb`.*

## Scope

* **CRSP:**
  * the point in time top 25% of US common stocks, daily, 1999 to 2018 (the test period from 2019 stays closed);
  * PCA $k = 18$ residuals, the e8 subsample of 1,600 stocks;
  * windows ending at month ends, $W = 60$;
  * the outcome $y$ is the forward OU skill over the 21 forecast origins after the window ($H = 5$), with the detrended fit (D1 (c), D2 (a)) as the main version and no detrending as a second version;
  * 38 features (the operating conditions of `environment/` as levels and z scores, and six window shape features);
  * train to 2014, validation 2015 to 2018;
  * 19 sign flip draws, Holm over 9 primary endpoints.
* **Pairs:** your GMM snapshot features (13), 2007 to 2018, the outcome on the tradable hedged return.
* **H6:** synthetic markets (10 years, 200 stocks), a planted relation of opposite sign in half the industries.

## Per test

### H1. Clusters

* **Run:**
  * your Bayesian GMM, fitted on each half of the training period and on the whole;
  * k-means with $k$ from 2 to 10;
  * HDBSCAN;
  * 10 bootstrap fits of the GMM.
* **Key numbers:**
  * GMM time-split ARI 0.24 (null 0.30, $p$ 0.80);
  * usefulness against random groups of the same sizes: $p$ 0.13 (Holm 0.67);
  * bootstrap ARI 0.55 (minimum 0.37);
  * k-means best $k = 2$, silhouette 0.19;
  * HDBSCAN found no clusters (all windows noise).
* **Verdict:** favours no signal.
* **Rules out, leaves open:**
  * Makes usable, stable clusters of windows unlikely with these features.
  * Leaves open clusters on other features, or with a target-aware method.

### H2. Local fits

* **Run:** per stock, sector, year and GMM cluster, the slope of $y$ on each feature; BH at $q = 0.10$.
* **Key numbers:** 672 discoveries against a null of 597 (sd 44), $p$ 0.058 (Holm 0.47). Without detrending: 624 against 609.
* **Verdict:** favours no signal.
* **Rules out, leaves open:**
  * Most local "discoveries" are what the null also produces.
  * Low power: H6 shows this test rarely detects a planted effect.

### H3. Spread of effects

* **Run:** DerSimonian Laird $I^2$ per feature, across stocks and across years.
* **Key numbers:**
  * Across stocks: median $I^2$ 0.24 against 0.20, $p$ 0.048, Holm 0.44.
  * Across years: 0.61 against 0.50, $p$ 0.11.
  * Without detrending, across years: 0.55 against 0.36, $p$ 0.024, Holm 0.22.
* **Verdict:** inconclusive. The direction hints at variation over time, but it is not significant after correction.
* **Rules out, leaves open:**
  * Cannot separate weak time variation from noise.
  * H6 gives this test about 60% power at the planted sizes.

### H4. Local against global prediction

* **Run:** walk-forward by year 2005 to 2018, ridge against $k$ nearest neighbours.
* **Key numbers:**
  * kNN (200) minus ridge: $-0.017$ real, $-0.020$ null; $z$ 1.07, $p$ 0.15.
  * Ridge $R^2$ 0.056 real against 0.052 null ($p$ 0.08).
* **Verdict:** favours no signal. The global "signal" is mechanical: the null has it too.
* **Rules out, leaves open:** This is the test with the most power in H6. It bounds a cancelling group effect (H6).

### H5. Transfer

* **Run:** ridge per sector and per cluster; evaluated on the three most similar groups against random groups.
* **Key numbers:** sectors 0.003 (null 0.002, $p$ 0.34); clusters $-0.022$ (null 0.002).
* **Verdict:** favours no signal.
* **Rules out, leaves open:** Low power in H6.

### H6. Positive control

* **Run:** 70 synthetic markets: 20 without a planted effect (the null reference) and 10 at each of 5 strengths.
* **Key numbers:**
  * The planted per group $R^2$ reaches at most about 0.024. That is the ceiling of the mechanism (pure OU against a random walk).
  * P6 detects it 40% (at $R^2$ 0.014), 50%, 80% (0.024), 100% and 90%.
  * P4 detects 40% to 70%.
  * The pooled ridge (P7) never detects it.
  * P3, P8 and P9 reach at most 30%.
* **Verdict:** the design can see a cancelling group effect of a per group $R^2$ of about 0.02 or more through P6, with probability about 0.8.
* **Rules out, leaves open:** It cannot speak to effects much below that, and it was run at a smaller size than CRSP.

### Secondary: your pairs

* **Run:** the same tests (P1, P2, P3, P4, P6, P7) on your GMM features.
* **Key numbers:**
  * Positive after Holm: P3 (18 discoveries against 1.5) and P7 (ridge $R^2$ 0.0056 against 0.0004).
  * Not positive: P1, P2, P4, P6.
  * The discoveries are in the reversion strength features: the ADF p-value, $\phi$, the half life.
* **Verdict:** evidence for a weak global relation, not for heterogeneity.
* **Rules out, leaves open:**
  * In this null the features stay fixed (the snapshots cannot be recomputed). It controls the outcome but not how the features were built, and the normalization of the snapshot features cannot be checked for look-ahead.
  * The size is half a percent of variance.

## What did not work as planned

* The first pairs run failed: too few training windows for $k = 1{,}000$ in the early years. Fixed by skipping such years, logged before any pairs result.
* H6's planted effect was too weak at first. The contrast was raised to the strongest the mechanism allows, still half the intended 0.05.
* HDBSCAN found no structure at all.

## Combined

The results favour **no signal in any group on CRSP**, bounded by the positive control:
* no endpoint is positive after correction, in either fit;
* the global "signal" appears equally on the null;
* the one test with power against a cancelling group effect (P6) detects a per group $R^2$ of about 0.02 with probability about 0.8, and does not fire on CRSP.

The strength is moderate. Smaller group effects are not excluded, the control ran on a smaller market, and the hint of time variation (H3 across years) stays inconclusive.

The single additional test that would change this most is **H6 at CRSP size, with the planted effect on the real features' scale**, which gives a size bound for the actual sample. After that, a test of the time variation hint on the closed test period, run once.

Your pairs are the exception: a weak global relation to in-window reversion strength. That points to a different explanation than heterogeneity, worth a check with recomputed features.
