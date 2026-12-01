# Power against reversion that switches on in stress: design

*Written by Claude on 30 November 2026, before any power run. Synthetic data only; no CRSP. Code: `residual_reversion/synthetic.py` (`simulate_market_regime`, new, next to `simulate_market`, which is unchanged), `narrative/power_regime/run_power_regime.py`, tests in `test_power_regime.py`. Before this note only the unit tests and a smoke test of the simulator ran (one small market: stress share, spell length, variance ratio; no test statistic computed).*

## The question

E0 says the per stock OU test detects a **constant** OU share of about 0.3 in a fifth of stocks 80% of the time on the true residual at CRSP size, and about 0.5 through the PCA pipeline. Nagel (2012) points to a different alternative: reversion as pay for liquidity provision, strongly time varying, high in turmoil. Does the same test have power against reversion that is on only in stressed periods?

## The alternative: `simulate_market_regime`

Factors and loadings are those of `simulate_market(ou_share = 0)` with the same seed; only the idiosyncratic return $u$ is replaced.

| Setting | Value | Why |
|---|---|---|
| Regime | market wide two state Markov chain, calm and stress, one path for all stocks | Nagel's mechanism is market wide: when liquidity evaporates it does so everywhere |
| Stress share | 0.15 of days (stationary), start drawn from it | as specified; roughly the share of days with a VIX above about 30 in 1990 to 2025 <!-- check: an outside rough figure, not computed here --> |
| Mean stress spell | 60 trading days, so $P(\text{stress} \to \text{calm}) = 1/60$ and $P(\text{calm} \to \text{stress}) = (0.15/0.85)/60 \approx 0.0029$ (mean calm spell 340 days) | as specified; about a quarter, the length of a crisis episode such as autumn 2008 |
| Idiosyncratic variance | GARCH(1,1) per stock on its own unit variance shocks: $h_t = \omega + \alpha z_{t-1}^2 h_{t-1} + \beta h_{t-1}$, $\alpha = 0.06$, $\beta = 0.91$, $\omega = 1 - \alpha - \beta$ | persistence $\alpha + \beta = 0.97$ as specified; $\alpha$ in the usual range of daily stock GARCH estimates (0.05 to 0.10) |
| Stress multiplier | variance times 2 on stress days | as specified |
| Scale | daily sd $s_{i,t} = \sigma_i \sqrt{h_{i,t}\, m_t / \bar m}$, $m_t \in \{1, 2\}$, $\bar m = 0.85 + 0.15 \cdot 2 = 1.15$, $\sigma_i = 0.015 \cdot U(0.6, 1.4)$ | the time average variance equals `simulate_market`'s, so both simulators are on one scale |
| OU part | $u_t = \sqrt{1 - \pi_t}\, s_t z_t + o_t - o_{t-1}$, $o_t = b\, o_{t-1} + \sqrt{\pi_t (1 + b)/2}\; s_t \eta_t$ | within a stretch of constant $s_t$ a share $\pi_t$ of the daily variance is OU, `simulate_market`'s definition; OU shocks scale with current volatility (a liquidity shock is as large as the market's moves) |
| Switching | $\pi_t = \pi_{\text{stress}}$ on stress days, 0 on calm days, in the first 20% of stocks | the OU level left at the end of a stress spell decays in calm, as a price pressure would |
| $b$ | 0.9 (half life about 6.6 days) | power_check.py's main setting |
| Planted stocks | 20% | power_check.py's main setting, so the bound being tested is E0's ("in a fifth of stocks") |
| Common draws | every random draw is independent of $\pi_{\text{stress}}$ | levels differ only by the OU part, which sharpens comparisons across levels |

## The comparison with the constant case

For each level, the existing constant share simulator (`simulate_market`, as in `power_check.planted_market` and `power_pca`'s constant kind) at the same **time average** share, $\bar\pi = 0.15\, \pi_{\text{stress}}$:

| $\pi_{\text{stress}}$ | 0 | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---|---|---|---|---|
| $\bar\pi$ (time average) | 0 | 0.03 | 0.06 | 0.09 | 0.12 |
| variance weighted share, $0.15 \cdot 2\, \pi_{\text{stress}} / 1.15$ (reported, not used by the rule) | 0 | 0.05 | 0.10 | 0.16 | 0.21 |

The constant case at $\bar\pi = 0$ is E0's no skill case and is not rerun.

## Arms, sizes, statistics, tests

* **True residual** at CRSP size: 6,791 days, 370 stocks, as `power_check.py` (one market factor; only the residual is tested).
* **Through the PCA pipeline**: 2,520 days, 300 stocks, 13 true factors, `two_stage_residuals` with $k = 14$, as `power_pca.py`. The smaller size is E0's for this arm (run time).
* **Fit:** $W = 60$, $H = 5$, $L = 126$, local detrending (D1 c, D2 a): power_check.py's main setting.
* **Statistics:** power_check.py's pooled skill $1 - \sum e_{OU} / \sum e_{RW}$ and persistence, computed exactly as there (tested equal); plus the **conditional pooled skill**: the same ratio over the forecast days whose market wide residual volatility (root mean square of all residual returns over the trailing 20 days, known on the forecast day) is in the top 15% of the sample. It uses no regime label. It depends only on $|dY|$, so every sign flip has the same days (tested), and the test stays exact.
* **Test:** power_check.py's sign flip randomization test, 19 flips, detected if $p = (1 + \#\{\text{flip} \geq \text{real}\})/20 \leq 0.05$, one sided.
* **Intervals:** Wilson 90% intervals for detection rates.

## Simulations

At least 10 per level and arm; 20 at $\pi_{\text{stress}} = 0$ (the validity check) in both arms. A timing trial (one switching and one constant simulation per arm, written to `trial.csv`, not used) fixes whether more fit in about 2 hours of the whole run. At most 2 workers, nothing else heavy at the same time. Seeds 50000 + s, shared across levels.

## Validity check

At $\pi_{\text{stress}} = 0$ (GARCH variance and the stress multiplier, no OU), the share of simulations detected by each statistic, with its interval, should be near 5%. By construction it is exact for symmetric shocks; the check guards against implementation errors. With 20 simulations the interval is wide (0 of 20 gives up to about 13%); also reported: the mean $p$ (0.525 expected).

## The decision rule for the wording (as given, fixed now)

* If detection at the average share that matches the constant case's 80% point is at least 50%, the narrative may say the test also has power against time varying reversion of that size.
* Otherwise it says plainly that switching reversion of that size would likely have been missed.
* Either way, report the conditional statistic's power.

**How it is applied.** The constant case's 80% point is E0's: $\bar\pi^* \approx 0.3$ on the true residual (`power_curve.csv`: 60% at 0.2, 100% at 0.4) and $\approx 0.5$ through the pipeline (`power_pca.csv`: 40% at 0.4, 100% at 0.6). The switching level with that time average share would need $\pi_{\text{stress}} = \bar\pi^*/0.15 = 2$ (true) or about 3.3 (PCA), but a share cannot exceed 1: with stress on 15% of days, the time average share is at most 0.15.

**So, stated before any run:** within this design the rule's condition cannot be met, and the wording will be its second branch ("switching reversion of that size would likely have been missed") whatever the runs show. I keep the rule as written and say so here, so this is not read as a result. The runs still answer what the rule does not:

1. at equal time average share, whether switching reversion is easier or harder to detect than constant reversion;
2. how strong the reversion in stress must be for the unconditional test to see it;
3. the conditional statistic's power (required either way);
4. the false positive rate under GARCH variance.

A rule the runs could decide (not applied; for Thies to choose in chat): "the narrative may say the test has power against switching reversion with $\pi_{\text{stress}} \geq x$ if detection there is at least 80%", reported for each statistic.

## What this cannot tell

* Real stress is not a two state chain, and real liquidity reversion need not scale with volatility as assumed here.
* Factors are not stressed (their variance is unchanged), so the residual is the only place stress shows; on CRSP factor volatility rises too.
* The conditional statistic's threshold uses the full sample's quantile (descriptive on synthetic data; a version for CRSP would use an expanding quantile).
* Not run on CRSP (as instructed); the conditional test on CRSP is a proposal for the report.

## Changes after this note

* **30 November 2026, during the runs, before any result was looked at** (no summary computed, `sims.csv` not read): on Thies's instruction the rule the runs can decide becomes the rule applied. **The narrative may say the test has power against switching reversion with $\pi_{\text{stress}} \geq x$, where $x$ is the smallest level run at which detection is at least 80%; reported per statistic (pooled, conditional pooled, persistence) and per arm (true residual, through PCA).** If no level reaches 80% for a statistic and arm, the narrative says switching reversion up to $\pi_{\text{stress}} = 0.8$ would likely have been missed by it. The original rule (matching the constant case's 80% point) is still reported, with the note above that its condition cannot be met in this design.
