# Label definitions (fixed 2026-11-03, before any predictor was looked at)

These labels are what later models try to predict. They are written down before any predictor is computed, so they cannot be tuned to make a model look good. A change after this date must be recorded below with its reason.

## Common ingredients

* Residuals $r_{i,s}$: the daily two stage PCA log residuals of `factor_residuals.py`, with the $k$ chosen by out of sample decorrelation (step 3). Only eligible stock days count.
* Lookback $h = 5$ days, the horizon of Cartea, Cucuringu and Jin (2023).
* Label horizon: the next calendar month, $H$ = 19 to 23 trading days. Labels are formed at month ends $t$ and cover the trading days of the following month, so consecutive labels do not overlap and each month matches one set of monthly clusters.
* Reversal signal of stock $i$ in group $A$ on day $s$: the past $h$ day residual move relative to its group,
$$D_{i,s-1} = \sum_{u=s-h}^{s-1} r_{i,u} - \frac{1}{|A|} \sum_{j \in A} \sum_{u=s-h}^{s-1} r_{j,u}.$$
* $z_A(\cdot)$ standardizes across the members of $A$ on that day (subtract the mean, divide by the standard deviation).

## Primary label: future reversal strength

For a group $A$ (the whole universe, or one cluster) the daily reversal score is the cross sectional product of the standardized signal and the next day's standardized residual,
$$\rho_{A,s} = -\frac{1}{|A|} \sum_{i \in A} z_A(D_{i,s-1})\, z_A(r_{i,s}),$$
which is minus the cross sectional correlation between past move and next day residual. It is positive when stocks that ran ahead of their group fall back. The label is its mean over the next month,
$$L_{A,t} = \frac{1}{H} \sum_{s=t+1}^{t+H} \rho_{A,s}.$$

It uses no fitted model: no OU fit, no half life, no threshold. Three levels:

| Level | Group $A$ | One label per |
|---|---|---|
| market | all eligible stocks | month |
| cluster | one RMT correlation cluster (monthly, `clusters.py`) | cluster and month |
| stock | the whole universe, keeping only stock $i$'s term $-z(D_{i,s-1})\,z(r_{i,s})$ | stock and month |

The market label is the average of the stock labels, so the levels nest.

## Secondary label: cluster cohesion loss

For a cluster $A$ formed at month end $t$, with $\bar C$ the mean pairwise correlation of the members' market residuals,
$$\Delta C_{A,t} = \bar C_A(t+1, \dots, t+63) - \bar C_A(t-251, \dots, t).$$
Negative values mean the cluster held together less well than when it was formed. Clusters are selected for high in window cohesion, so $\Delta C$ is negative even when nothing changes. Only the part beyond its value under a fixed structure null (dates shuffled over the whole sample, where nothing can change) counts.

## Predictability ceiling (step 7)

A model can explain at most the share of label variance that is not sampling noise:
$$R^2_{\max} = \frac{\operatorname{Var}(L) - \overline{\sigma^2_{\text{noise}}}}{\operatorname{Var}(L)},$$
with the noise variance of each label estimated two ways: from the spread of its own daily scores ($\operatorname{Var}(\rho_{A,s}) / H$), and from the same label computed on data with dates shuffled within each year. A level goes on to modelling only if the bootstrap interval of $R^2_{\max}$ excludes zero.

## Changes

* 2026-11-03, before any label or reversion result on the daily universe: the planned rule for $k$ (one standard error from the best out of sample decorrelation) found no turning point, since decorrelation keeps improving up to $k = 200$. $k$ is fixed at 18, the median Marchenko-Pastur count (16 to 20 over 2000 to 2025). $k = 6$ and $k = 50$ are reported as sensitivity checks. Details in `outputs/crsp/k_choice.csv`.
* 2026-11-03, same time: the label horizon is the next calendar month instead of exactly 21 days, so that each label matches one set of monthly clusters.
