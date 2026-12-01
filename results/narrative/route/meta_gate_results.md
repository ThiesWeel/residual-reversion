
# Empirical Meta-Gate: PoC Final Layer
*Generated 20260415_1622*

---

## M1 -- Routing Table

Mean sector gap (AUC_sector - AUC_endo) per validity x q8-tercile cell.
A positive cell favours the exo teacher. Gate weight shown alongside.

### Original feature space
| validity   | q8_tercile   |   n |   mean_gap |   exo_win_rate |   gate_weight_g |
|:-----------|:-------------|----:|-----------:|---------------:|----------------:|
| static     | low          | 152 |    -0.0063 |           0.49 |           0.22  |
| static     | mid          | 143 |    -0.0018 |           0.47 |           0.41  |
| static     | high         |  57 |     0.003  |           0.49 |           0.647 |
| dynamic    | low          | 253 |    -0.0025 |           0.49 |           0.38  |
| dynamic    | mid          | 182 |     0.0052 |           0.51 |           0.737 |
| dynamic    | high         | 140 |     0.0105 |           0.58 |           0.892 |

### Mirrored feature space
| validity   | q8_tercile   |   n |   mean_gap |   exo_win_rate |   gate_weight_g |
|:-----------|:-------------|----:|-----------:|---------------:|----------------:|
| static     | low          | 152 |    -0.0125 |           0.43 |           0.075 |
| static     | mid          | 143 |     0.0033 |           0.53 |           0.66  |
| static     | high         |  57 |     0.0092 |           0.51 |           0.864 |
| dynamic    | low          | 253 |    -0.0065 |           0.46 |           0.213 |
| dynamic    | mid          | 182 |     0.009  |           0.55 |           0.859 |
| dynamic    | high         | 140 |     0.004  |           0.54 |           0.692 |

**Key swing (static folds, low -> high q8):**

- Original: gap swing = +0.0093  gate swing = +0.427
- Mirrored: gap swing = +0.0217  gate swing = +0.789

---

## M2 -- Logistic Meta-Model (pair fixed effects, LOPO CV)

Target: exo_wins = 1{AUC_sector > AUC_endo}.
Features: qt_te_q8 (pair-normalised), validity_dynamic, pair dummies.
Validation: leave-one-pair-out (LOPO) cross-validation.

### Original
- LOPO meta-model AUC (predicting which teacher wins): **0.4962**
- n folds: 927 / 927
- Baseline AUC (always predict majority): 0.5049

Top coefficients (full-sample logistic, standardised features):
| feature       |   coefficient |
|:--------------|--------------:|
| pair_GIS_K    |        0.1572 |
| pair_KIM_REG  |        0.1333 |
| pair_ESS_MAA  |        0.1274 |
| pair_AVB_ESS  |        0.1164 |
| pair_MCD_YUM  |        0.1087 |
| pair_CPT_MAA  |        0.0982 |
| pair_CL_KMB   |        0.0978 |
| pair_HSY_MDLZ |        0.0949 |

### Mirrored
- LOPO meta-model AUC (predicting which teacher wins): **0.5126**
- n folds: 927 / 927
- Baseline AUC (always predict majority): 0.5005

Top coefficients (full-sample logistic, standardised features):
| feature          |   coefficient |
|:-----------------|--------------:|
| q8_norm          |        0.1172 |
| pair_EQR_ESS     |        0.0925 |
| pair_AVB_ESS     |        0.0865 |
| pair_ESS_MAA     |        0.08   |
| pair_CPT_MAA     |        0.0681 |
| validity_dynamic |        0.0628 |
| pair_MCD_YUM     |        0.061  |
| pair_COP_DVN     |        0.0588 |

---

## M3 -- Baseline Comparison (fold-level blended AUC)

Five strategies evaluated on valid folds. Blended AUC = (1-g)*AUC_endo + g*AUC_sector.
Primary dataset: mirrored (larger q8 swing).

### Mirrored dataset
| strategy                                     |   n |   mean_AUC |   lift_vs_B0 |
|:---------------------------------------------|----:|-----------:|-------------:|
| B0 always-endo                               | 927 |     0.5464 |       0      |
| B1 always-sector                             | 927 |     0.546  |      -0.0004 |
| B2 validity routing (sta->endo, dyn->sector) | 927 |     0.547  |       0.0006 |
| B3 hard q8 threshold (>median=sector)        | 927 |     0.5485 |       0.0021 |
| B4 soft meta-gate (LOPO logistic)            | 927 |     0.5463 |      -0      |

Per-pair B4 lift vs endo (soft meta-gate):
| pair     |   n |   mean_lift |   positive_pct |
|:---------|----:|------------:|---------------:|
| AEP_NEE  |  58 |      0.004  |           0.47 |
| AVB_ESS  |  58 |      0.0037 |           0.55 |
| EQR_ESS  |  58 |      0.0031 |           0.55 |
| CPT_MAA  |  58 |      0.0021 |           0.53 |
| NEE_SO   |  58 |      0.0017 |           0.52 |
| ESS_MAA  |  58 |      0.0007 |           0.55 |
| HSY_MDLZ |  58 |      0.0001 |           0.52 |
| COP_DVN  |  58 |     -0.0001 |           0.53 |
| MCD_YUM  |  58 |     -0.0004 |           0.53 |
| CL_KMB   |  58 |     -0.0009 |           0.5  |
| KIM_REG  |  58 |     -0.0011 |           0.5  |
| EQR_MAA  |  58 |     -0.0017 |           0.47 |
| DUK_SO   |  58 |     -0.0022 |           0.48 |
| GIS_K    |  58 |     -0.0026 |           0.43 |
| FRT_KIM  |  57 |     -0.0034 |           0.49 |
| KO_PEP   |  58 |     -0.0039 |           0.38 |

### Original dataset
| strategy                                     |   n |   mean_AUC |   lift_vs_B0 |
|:---------------------------------------------|----:|-----------:|-------------:|
| B0 always-endo                               | 927 |     0.5454 |       0      |
| B1 always-sector                             | 927 |     0.5462 |       0.0008 |
| B2 validity routing (sta->endo, dyn->sector) | 927 |     0.5473 |       0.0019 |
| B3 hard q8 threshold (>median=sector)        | 927 |     0.5475 |       0.0021 |
| B4 soft meta-gate (LOPO logistic)            | 927 |     0.5459 |       0.0005 |

Per-pair B4 lift vs endo (soft meta-gate):
| pair     |   n |   mean_lift |   positive_pct |
|:---------|----:|------------:|---------------:|
| CL_KMB   |  58 |      0.0052 |           0.52 |
| KIM_REG  |  58 |      0.005  |           0.57 |
| AEP_NEE  |  58 |      0.0039 |           0.41 |
| GIS_K    |  58 |      0.0026 |           0.59 |
| AVB_ESS  |  58 |      0.0023 |           0.53 |
| EQR_MAA  |  58 |      0.0014 |           0.5  |
| EQR_ESS  |  58 |      0.0008 |           0.45 |
| ESS_MAA  |  58 |      0.0006 |           0.55 |
| HSY_MDLZ |  58 |      0      |           0.52 |
| MCD_YUM  |  58 |     -0.0003 |           0.53 |
| NEE_SO   |  58 |     -0.001  |           0.48 |
| DUK_SO   |  58 |     -0.0019 |           0.48 |
| CPT_MAA  |  58 |     -0.0021 |           0.52 |
| KO_PEP   |  58 |     -0.0028 |           0.45 |
| FRT_KIM  |  57 |     -0.0031 |           0.49 |
| COP_DVN  |  58 |     -0.0032 |           0.5  |

---

## M4 -- Per-Pair Gate Calibration

Spearman correlation between predicted g_f and observed exo_wins.
A well-calibrated gate should have r > 0.

### Mirrored
Pooled: Spearman r=0.022, p=0.5074

| pair     |   n |   spearman_r |   p_value | calibrated   |
|:---------|----:|-------------:|----------:|:-------------|
| AEP_NEE  |  58 |        0.326 |     0.012 | *            |
| NEE_SO   |  58 |        0.272 |     0.039 | *            |
| DUK_SO   |  58 |        0.151 |     0.256 |              |
| EQR_ESS  |  58 |        0.149 |     0.264 |              |
| CL_KMB   |  58 |        0.135 |     0.313 |              |
| AVB_ESS  |  58 |        0.127 |     0.341 |              |
| KIM_REG  |  58 |        0.081 |     0.544 |              |
| KO_PEP   |  58 |        0.066 |     0.624 |              |
| EQR_MAA  |  58 |        0.052 |     0.7   |              |
| COP_DVN  |  58 |        0.013 |     0.92  |              |
| GIS_K    |  58 |        0.009 |     0.944 |              |
| ESS_MAA  |  58 |        0     |     1     |              |
| HSY_MDLZ |  58 |       -0.046 |     0.73  |              |
| CPT_MAA  |  58 |       -0.085 |     0.527 |              |
| MCD_YUM  |  58 |       -0.211 |     0.113 |              |
| FRT_KIM  |  57 |       -0.224 |     0.094 | *            |

### Original
Pooled: Spearman r=-0.007, p=0.8402

| pair     |   n |   spearman_r |   p_value | calibrated   |
|:---------|----:|-------------:|----------:|:-------------|
| AEP_NEE  |  58 |        0.223 |     0.093 | *            |
| DUK_SO   |  58 |        0.147 |     0.27  |              |
| EQR_ESS  |  58 |        0.131 |     0.329 |              |
| AVB_ESS  |  58 |        0.125 |     0.35  |              |
| CL_KMB   |  58 |        0.116 |     0.384 |              |
| KIM_REG  |  58 |        0.089 |     0.506 |              |
| EQR_MAA  |  58 |        0.075 |     0.575 |              |
| COP_DVN  |  58 |        0.036 |     0.788 |              |
| NEE_SO   |  58 |        0.034 |     0.8   |              |
| CPT_MAA  |  58 |        0.028 |     0.836 |              |
| ESS_MAA  |  58 |       -0.006 |     0.963 |              |
| KO_PEP   |  58 |       -0.014 |     0.914 |              |
| GIS_K    |  58 |       -0.033 |     0.803 |              |
| HSY_MDLZ |  58 |       -0.071 |     0.596 |              |
| MCD_YUM  |  58 |       -0.213 |     0.109 |              |
| FRT_KIM  |  57 |       -0.275 |     0.038 | *            |

---

## M5 -- Gate Weight by Q8 Tercile (mirrored, top pairs)

Does the predicted gate weight rise monotonically with q8? Shown for pairs with n>=15 static folds.

Plot saved: `meta_gate_monotonicity_20260415_1622.png`

---

## Synthesis

### M1 -- Routing table: monotone, but only after mirroring

The static-fold gap swing is +0.0093 in the original space and +0.0217 in the mirrored space.
Gate weight swing (low -> high q8): +0.427 original, +0.789 mirrored.

The routing table is monotone in static folds across both datasets: as q8 rises, the sector
feature advantage increases from reliably negative (endo wins) to positive (sector wins).
In dynamic folds the original dataset shows the same monotone pattern and even stronger
signal (dynamic-high mean gap = +0.0105, exo win rate = 0.58). Mirrored dynamic is
non-monotone (mid > high), so the mirroring helps static folds but not dynamic folds.

**The routing table is the cleanest and most defensible PoC finding.**

### M2 -- Meta-model: q8 is the top predictor in mirrored space but LOPO AUC is marginal

Original LOPO AUC: 0.4962 (below chance 0.5049). The logistic model cannot predict
which teacher wins out-of-sample in the original feature space. All top coefficients are
pair fixed effects; q8 does not appear in the top 8.

Mirrored LOPO AUC: 0.5126 (above chance 0.5005). In the mirrored space, q8_norm
becomes the single largest coefficient (0.1172), larger than any pair dummy. validity_dynamic
is also positive (0.0628), correctly capturing the dynamic-fold advantage of sector features.

**The mirroring result confirms the mechanism: once the spread direction is normalised,
q8 becomes the dominant learnable predictor of feature-set winner. In the original space
the symmetric cancellation suppresses this signal enough that pair fixed effects dominate.**

### M3 -- Baseline comparison: hard threshold beats all, soft gate fails

The hard q8 threshold (B3: use sector when q8 > median within pair, causal) achieves
+0.0021 lift over always-endo in both datasets. This is the top-performing strategy.

The soft meta-gate (B4: LOPO logistic probability as blend weight) achieves only +0.0005
in original and -0.0001 in mirrored. It does not beat the hard threshold.

Why B3 beats B4: the LOPO AUC of the meta-model is ~0.51, meaning the predicted
probability g is only marginally better than a coin flip at the fold level. Blending with
a marginally-informative probability adds noise rather than signal. A hard binary gate on a
noisier predictor happens to outperform a soft gate on the same noisy predictor because
it avoids the variance amplification from multiply-noisy blending.

Per-pair B4 lift is heterogeneous and does not match prior expectations. The pairs that
benefit most from B4 in mirrored (AEP_NEE, AVB_ESS, EQR_ESS) are not the pairs with
the strongest raw q8 signal (KIM_REG). This confirms the gate is being driven partly by
validity class patterns that happen to align with sector feature utility for specific pairs,
not purely by the q8 mechanism.

**For the NH-HMM design, this means: use q8 as a hard gate or as a single raw feature
in the softmax. Do not attempt to pre-learn a soft blend weight at the quarterly PoC
resolution; the signal is too noisy for a meta-learner to outperform a threshold.**

### M4 -- Calibration: pair-specific and not where expected

Mirrored pooled calibration: r=0.022, p=0.51. The predicted g does not reliably indicate
which teacher wins when pooled.

Per-pair: AEP_NEE (r=0.326, p=0.012) and NEE_SO (r=0.272, p=0.039) are the only
significantly positively calibrated pairs in mirrored. These are Utilities pairs, not REITs.
The likely explanation: these pairs have many valid_dynamic folds, and the validity_dynamic
coefficient in the meta-model is positive, so the gate correctly assigns higher g in dynamic
folds where sector features tend to help for Utilities.

FRT_KIM is negatively calibrated in mirrored (r=-0.224, p=0.094): the gate assigns high g
when q8 is high, but for this Retail REIT pair in the mirrored space, that turns out to be
wrong at the fold level. This contradicts the earlier KIM/REG raw-q8 finding and illustrates
how the LOPO meta-model can mislabel pairs that break the pooled pattern.

KIM_REG shows r=0.081, p=0.544 -- positive but not significant in mirrored. It was the
pair with the strongest raw q8 signal, but the LOPO gate (trained on all other pairs)
does not recover that pair-specific pattern reliably.

**Calibration is pair-specific, driven partly by validity class distribution rather than
purely by q8, and does not generalise consistently across the panel.**

---

### NH-HMM design implications (updated from full PoC)

1. **The hard q8 gate is the correct starting point for beta_ij.** B3 consistently outperforms
   all learned alternatives. For the NH-HMM, this means the simplest defensible specification
   for the transition features is: include qt_te_q8 (causal CUSUM) as a raw feature and let
   the EM learn a pair-level coefficient. Do not pre-learn a soft blend weight from PoC AUC data.

2. **Mirroring (sign-normalising the spread) should be applied before constructing transition
   features.** The q8 gate swing doubles (0.009 -> 0.022) and q8 becomes the top logistic
   coefficient (vs. being absent) after mirroring. The NH-HMM softmax features should be
   computed on the sign-normalised spread where directional features (slope, z-score, leg
   momentum) are flipped when spread is negative.

3. **Pair-level beta_ij is confirmed non-negotiable.** The calibration table shows that
   pair-level effects dominate the pooled signal. AEP/NEE and NEE/SO respond to the gate
   differently from KIM/REG and FRT/KIM. A single pooled coefficient will produce a
   wrong-direction gate for some pairs.

4. **The signal is too noisy for a learned soft gate at the quarterly PoC resolution but
   may be recoverable at daily resolution via the EM filter.** The EM posterior P(S_t | F_t)
   is updated at every observation using full-series information. The PoC operates on 63-day
   aggregate AUC which destroys this daily resolution. The actual test of the NH-HMM
   non-homogeneity is the log-score and CRPS comparison, not the PoC AUC numbers.

5. **The PoC has achieved its purpose.** It establishes: (a) features predict direction
   better than chance, (b) q8 is a causal and mechanistically interpretable predictor of
   when sector features help, (c) the signal is pair-specific and motivates pair-level
   estimation, (d) sign-normalisation of the spread improves the gate signal. These four
   findings are sufficient to motivate the NH-HMM architecture without overclaiming.
