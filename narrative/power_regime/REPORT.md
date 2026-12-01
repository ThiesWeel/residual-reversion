# Power against reversion that switches on in stress: report

*Written by Claude on 1 December 2026, after both arms ran (design: `DESIGN.md`, written before any run; the decision rule applied is the one recorded there under "Changes after this note", fixed before any result was looked at). Synthetic data only, no CRSP. Per simulation rows: `results/narrative/power_regime/sims.csv`; summary: `results/narrative/power_regime/summary.csv`; figure: `results/narrative/evidence/E0_power_regime.png`. Runs: `narrative/RUNS.md` (30 November and 1 December 2026; the PCA arm was stopped once by Claude Code for low memory and resumed, skipping the 48 saved simulations).*

## What was run

* **Alternative:** `simulate_market_regime`: a market wide two state regime (stress on 15% of days, mean spell 60 days), GARCH(1,1) idiosyncratic variance ($\alpha = 0.06$, $\beta = 0.91$), variance doubled in stress, and in 20% of stocks an OU share $\pi_{\text{stress}}$ of the daily variance on stress days only ($b = 0.9$), 0 on calm days.
* **Comparison:** the existing constant share simulator at the same time average share $\bar\pi = 0.15\,\pi_{\text{stress}}$.
* **Levels:** $\pi_{\text{stress}} \in \{0, 0.2, 0.4, 0.6, 0.8\}$; 12 simulations per level and kind, 30 at $\pi_{\text{stress}} = 0$; seeds shared across levels.
* **Arms:** the true residual at CRSP size (6,791 days, 370 stocks); through the PCA pipeline (2,520 days, 300 stocks, 13 true factors, `two_stage_residuals` with $k = 14$).
* **Statistics:** `power_check.py`'s pooled skill and persistence ($W = 60$, $H = 5$, $L = 126$, local detrending), and the conditional pooled skill on the forecast days in the top 15% of market wide residual volatility (trailing 20 days). Each tested with the sign flip randomization test (19 flips, detected if $p \le 0.05$). Wilson 90% intervals.

## False positives (no OU, GARCH variance and the stress multiplier only)

| Arm | Pooled | Conditional | Persistence |
|---|---|---|---|
| true residual (30 sims) | 4/30 = 13% (6% to 27%), mean $p$ 0.50 | 2/30 = 7% (2% to 18%), mean $p$ 0.56 | 1/30 = 3% (1% to 14%), mean $p$ 0.51 |
| through PCA (30 sims) | 0/30 = 0% (0% to 8%), mean $p$ 0.80 | 0/30 = 0% (0% to 8%), mean $p$ 0.51 | 3/30 = 10% (4% to 23%), mean $p$ 0.49 |

On the true residual the test is exact by construction (symmetric shocks); 4 of 30 has a binomial probability of about 0.06 at a true rate of 5%, so it is borderline but not evidence of a fault, and the mean $p$ of 0.50 is what an exact test gives. Through PCA the pooled statistic is **conservative**: its mean $p$ under no OU is 0.80, so the real estimated residual's pooled skill tends to fall below its sign flips. Why is not checked here; it lowers the PCA arm's power for this statistic.

## Detection rates

Share of simulations detected, with 90% intervals. $\bar\pi$ is the time average share; the constant case is at that $\bar\pi$.

**True residual, CRSP size**

| $\pi_{\text{stress}}$ ($\bar\pi$) | Switching, pooled | Switching, conditional | Switching, persistence | Constant, pooled | Constant, conditional |
|---|---|---|---|---|---|
| 0.2 (0.03) | 17% (6% to 40%) | 25% (11% to 49%) | 17% | 8% | 0% |
| 0.4 (0.06) | 33% (16% to 57%) | 58% (36% to 78%) | 17% | 25% | 0% |
| 0.6 (0.09) | 58% (36% to 78%) | 75% (51% to 90%) | 17% | 25% | 17% |
| 0.8 (0.12) | **100% (82% to 100%)** | **92% (70% to 98%)** | 17% | 33% (16% to 57%) | 17% |

**Through the PCA pipeline**

| $\pi_{\text{stress}}$ ($\bar\pi$) | Switching, pooled | Switching, conditional | Switching, persistence | Constant, pooled | Constant, conditional |
|---|---|---|---|---|---|
| 0.2 (0.03) | 0% (0% to 18%) | 8% (2% to 30%) | 17% | 8% | 0% |
| 0.4 (0.06) | 0% | 8% | 25% (11% to 49%) | 8% | 0% |
| 0.6 (0.09) | 0% | 17% (6% to 40%) | 17% | 8% | 0% |
| 0.8 (0.12) | 0% (0% to 18%) | 25% (11% to 49%) | 17% | 8% | 0% |

The conditional mask (top 15% of trailing residual volatility) falls on true stress days 82% of the time on the true residual and 68% through PCA (mean over the switching simulations).

## Answers

1. **At equal time average share, switching reversion is easier to detect than constant reversion** on the true residual: at $\bar\pi = 0.12$, 100% against 33% (pooled). The reason is plausibly that in stress the OU share is large (0.8) and the variance doubled, so the OU part concentrates where the test has the most signal; the variance weighted share is 0.21 against 0.12 (`DESIGN.md`).
2. **How strong the stress reversion must be for the unconditional test:** on the true residual, detection passes 50% between $\pi_{\text{stress}} = 0.4$ and 0.6 and reaches 100% at 0.8. Through PCA the unconditional pooled test detects nothing at any level run.
3. **The conditional statistic** helps at moderate strength on the true residual (58% against 33% at 0.4; 75% against 58% at 0.6) and is the only statistic with any power through PCA (25% at 0.8). Persistence has no power against this alternative in either arm (at most 25%, flat in $\pi_{\text{stress}}$).
4. **False positives:** see above; no statistic is anti conservative beyond sampling noise; the pooled statistic through PCA is conservative.

## The verdict under the accepted rule

The rule (fixed on 30 November 2026 before any result was looked at): the narrative may say the test has power against switching reversion with $\pi_{\text{stress}} \ge x$, where $x$ is the smallest level run with detection of at least 80%, per statistic and arm; otherwise it says switching reversion up to $\pi_{\text{stress}} = 0.8$ would likely have been missed by it.

| Statistic | True residual | Through PCA |
|---|---|---|
| pooled | $x = 0.8$ (100%) | none: likely missed up to 0.8 |
| conditional pooled | $x = 0.8$ (92%) | none: likely missed up to 0.8 (25% at 0.8) |
| persistence | none: likely missed up to 0.8 | none: likely missed up to 0.8 |

**The original rule** (detection at the constant case's 80% point, $\bar\pi^* \approx 0.3$ true and $\approx 0.5$ through PCA, at least 50%): its condition cannot be met in this design, because with stress on 15% of days the time average share is at most 0.15 (stated in `DESIGN.md` before any run). It therefore gives its second branch.

**For the narrative:** on the true residual at CRSP size, the per stock OU test detects reversion that is on only in stressed periods (15% of days) when it is strong there ($\pi_{\text{stress}} \ge 0.8$), with the pooled and the conditional statistic. Through the PCA pipeline, which is what the CRSP results use, no statistic reaches 80% up to $\pi_{\text{stress}} = 0.8$: switching reversion of that size would likely have been missed.

## Limits

* 12 simulations per level: intervals are wide (a 58% rate has the interval 36% to 78%).
* The PCA arm is smaller than CRSP (2,520 days, 300 stocks, as E0's), so its power is lower than a CRSP size PCA arm would have; the true residual arm is the upper bound.
* Real stress is not a two state chain; factors are not stressed here; the conditional threshold uses the full sample quantile (see `DESIGN.md`, "What this cannot tell").
