# Log: environment change as a warning for OU failure

All on train and validation (to 2018) unless a row says otherwise, except the skill diagnostics, which describe all periods. The test split was not used for any model. Per stock files: `outputs/crsp/environment/`.

## 2026-11-26

**E1 features.** Coverage of eligible stock days is above 99% for every group A feature from 2002 on (`coverage.csv`); VIX starts in 2004. Nothing dropped.

**E2 to E6, the design as defined (PCA k = 18, W = 60, H = 5).**

| | real | sign flip null |
|---|---|---|
| median $S_{126}$, eligible train days | $-0.130$ | $-0.125$ |
| threshold $\theta$ (90th percentile) | 0.027 | 0.024 |
| episodes, share failing, median length | 16,228, 96.9%, 32 days | 16,613, 96.9%, 32 days |
| validation AUC (b) OU internal | 0.706 | 0.700 |
| log loss gain of (c) environment over (b) | 1.2% (0.7 to 1.7) | 0.7% (0.1 to 1.2) |
| same with boosting | 2.4% (1.7 to 3.1) | 2.7% (2.2 to 3.2) |

No single $|z|$ has a univariate AUC away from 0.5 (all 0.48 to 0.52, real and null alike). The real data is indistinguishable from the null: the episodes are luck, and the small gain of the environment is mechanical.

**E8 skill diagnostics** (`e8_skill_diagnostics.py`, 1,600 random stocks). For fit windows 30 to 252 days and horizons 5 to 21 days, pooled OU skill is $-0.07$ to $-0.17$ in every period, equal to the null, and the persistence of a stock's skill into the next period is about 0 or negative, equal to the null. Beating the random walk on squared error is not a real, persistent state of a stock.

**E8b direction** (`e8b_direction_and_regimes.py`, all stocks). The squared error optimal scaling of the OU forecast, $\lambda^* = \sum \text{move} \cdot \text{pred} / \sum \text{pred}^2$, is 0.02 to 0.06 in the real data in every period and setting, and about 0 in the null. The OU direction carries real information, but the fitted model predicts 20 to 50 times too much reversion; even optimally scaled it explains only 0.01% to 0.05% of the variance of the move. With $H = 21$, $\lambda^*$ rises over time (0.032 in 1999 to 2006, 0.058 in 2019 to 2025). Monthly pooled skill real minus null: mean about 0, autocorrelation 0.03 to 0.31.

**E8c direction per stock** (`e8c_direction_persistence.py`). The uncentered correlation $\rho$ of forecast and move over 126 or 252 forecasts: mean 0.005 to 0.023 real, about 0 null; persistence 0.01 to 0.025 real against $-0.004$ to 0.02 null. The directional information is a small effect shared by all stocks, not stock specific phases.

**Conclusion of this round.** Per stock, there is no state "OU is working" that can be told apart from luck, under either definition of performance. A per stock environment warning has nothing to protect. The design was not changed after seeing results; the variants above are diagnostics of why it fails. Not done: the invariance runs (E7), which only make sense once there is an effect to compare.
