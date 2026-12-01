# Rerun CRSP: the HMM on CRSP residual spreads, results

*Written by Claude on 1 December 2026, after the run. Design and decision rule: `HMM_DESIGN.md`, section "Rerun CRSP" (RC-1 to RC-10), recorded before any model was fitted. Code: `narrative/route/hmm_crsp.py`. Aggregates: `results/narrative/route/hmm_crsp_summary.csv`, `_rule.csv`, `_choice.csv`, `_states.csv`, `_quality.csv`, `_meta.json`. Per stock scores, fits and tests stay private in `outputs/narrative/hmm_crsp/` (WRDS rule). Runs: `narrative/RUNS.md`, 1 December 2026 (stopped once by Claude Code for low memory at 19 of 30 stocks and resumed).*

## What was run

* **Data:** 30 of the CNN's test stocks, cumulated CRSP residuals ($k = 18$ PCA), longest stretch from 2015; 806 folds (504 training days, 63 test days), 50,298 test days, test period from 2017. No fold failed.
* **Candidates per fold:** (A) AR(1)+GARCH; (B) 2 states, state specific $\phi$, one tied GARCH; (C) 2 OU states plus a random walk state, GARCH per state. All zero intercept, Gaussian errors, EM with 5 restarts, chosen by BIC.
* **Baselines:** Gaussian AR(1)+GARCH, Student t AR(1)+GARCH, random walk + GARCH, AR(1)+GARCH around a 63 day local mean.
* **Tests:** Diebold Mariano per stock, Benjamini Hochberg at 10% across stocks. Intervals: Wilson 90%.

## The decision rule

A stock counts if the selected model beats **both** the Gaussian and the Student t AR(1)+GARCH in log score after BH. The claim survives if at least half of the stocks count.

| | Stocks |
|---|---|
| beat the Gaussian AR(1)+GARCH | 20 of 30 |
| beat the Student t AR(1)+GARCH | 0 of 30 |
| **count (beat both)** | **0 of 30 = 0% (0% to 8%)** |

**The claim does not survive.** Regimes do not add predictive value on CRSP residual spreads beyond a single regime model with Student t errors. This is the result of the Yahoo pairs (Rerun 3) again, on the construction the rest of the project uses: the HMM beats a Gaussian single regime model because it mixes variances, which a Student t does as well or better.

## Scores against each baseline

Stocks where the selected model is significantly better (or worse) after BH, out of 30 (28 for the folds with $K \ge 2$: two stocks never chose B or C). The median mean difference is per day, positive when the selected model is better.

| Metric | Baseline | Folds | Better | Share (90%) | Worse | Median difference |
|---|---|---|---|---|---|---|
| log score | Gaussian AR(1)+GARCH | all | 20 | 67% (52% to 79%) | 0 | 0.117 |
| log score | Gaussian AR(1)+GARCH | $K \ge 2$ | 22 of 28 | 79% (64% to 88%) | 0 | 0.138 |
| log score | Student t AR(1)+GARCH | all | 0 | 0% (0% to 8%) | **8** | $-0.033$ |
| log score | Student t AR(1)+GARCH | $K \ge 2$ | 0 of 28 | 0% (0% to 9%) | 0 | $-0.020$ |
| log score | random walk + GARCH | all | 19 | 63% (48% to 76%) | 0 | 0.110 |
| log score | local mean AR(1)+GARCH | all | 21 | 70% (55% to 82%) | 0 | 0.118 |
| CRPS | Gaussian AR(1)+GARCH | all | 17 | 57% (42% to 70%) | 0 | 0.0001 |
| CRPS | Student t AR(1)+GARCH | all | 0 | 0% (0% to 8%) | 0 | 0.0000 |
| CRPS | random walk + GARCH | all | 10 | 33% (21% to 48%) | 2 | 0.0000 |
| CRPS | local mean AR(1)+GARCH | all | 14 | 47% (33% to 61%) | 1 | 0.0001 |

* **On the folds with $K \ge 2$** (where B or C was chosen), the picture is the same: more wins against the Gaussian model, none against the Student t.
* **CRPS against the random walk:** the selected model is better in 10 of 30 stocks and worse in 2, with a median difference of about zero. The point forecast gains nothing material over a random walk; the log score gains against Gaussian baselines come from the shape of the predictive density (tails), not its centre.

## Model choice and states

| Model | Chosen in folds | Share |
|---|---|---|
| A ($K = 1$) | 205 | 25% |
| B ($K = 2$, tied GARCH) | 155 | 19% |
| C ($K = 3$, with random walk state) | 446 | 55% |

BIC picks a regime model in three quarters of the folds, yet the chosen model never beats the Student t baseline out of sample. In sample fit and forecast value part ways here.

**The high variance state** (largest probability weighted mean GARCH variance over the training days):
* **B:** it is the lower $\phi$ state in 100% of the 155 folds. With one tied GARCH this is close to mechanical: the state with the lower $\phi$ leaves larger residuals when the spread is away from zero, so its GARCH variance is larger. It is not evidence of faster reversion in stress.
* **C:** it is the lower $\phi$ OU state in 61% of the 446 folds, the random walk state in 16%, and the higher $\phi$ OU state in the remaining 23%.

## Fit quality

| Model | Best restart converged | Not converged | Restarts converged (of 5) | At a bound | Unused state (below 2%) | Median iterations |
|---|---|---|---|---|---|---|
| A | 100% | 0% | 5.0 | 4% | | 4 |
| B | 83% | 17% | 4.3 | 30% | 16% | 39 |
| C | 64% | **37%** | 2.9 | 46% | 15% | 82 |

**More than 20% of folds fail to converge for model C:** its best restart did not converge within 100 EM iterations in 37% of the 806 folds, and C is the model chosen most often. Nearly half of C's fits have a parameter at a bound, and 15% leave one state almost unused. B is borderline (17% not converged). The rule's outcome does not hinge on this: a better converged C would have a higher training likelihood, but the gap to the Student t baseline is one of error shape (8 stocks significantly worse, none better), which more EM iterations on Gaussian states are unlikely to close. That is a judgement, not tested.

## Limits

* 30 stocks, one draw; the 0 of 30 has the interval 0% to 8%.
* Gaussian states only; a Student t HMM was not run (the design fixed Gaussian states, as Rerun 3).
* Model C's convergence (above).
* No power check: a null result here does not bound how much regime structure could exist.
