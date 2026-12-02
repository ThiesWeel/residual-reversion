# Where the project stands

*Status as of 2026-11-23, the snapshot the README summarizes. The project stopped here; see "Why it stops" below. Code in `residual_reversion/`, aggregate results in `results/`, method notebooks in `notebooks/methods/`.*

## Question

When can we expect mean reversion in US equity residuals, and can that timing be predicted well enough to trade on?

## Short answer

Reversion in large cap PCA residuals is real but short (it stops building after 5 to 20 days) and small (about 3% of residual variance). How strong it will be next month is partly predictable at market level, mainly from residual dispersion and volatility, and not predictable for individual stocks. Its strength has declined since the early 2000s. After transaction costs a reversal strategy earns nothing from 2015 onward, and the predictable part of its strength is too small to fix that.

## Pipeline

| Step | What it does | Code | Notebook |
|---|---|---|---|
| Data | Full CRSP daily data (CIZ tables, 1925 to 2025), 110M rows, verified against WRDS | `scripts/wrds_download.py`, `residual_reversion/data.py` | |
| Universe | Each day, the top 25% of common stocks by market cap at the previous close, delisted stocks included (about 1,000 a day) | `residual_reversion/universe.py` | `01_universe` |
| Residuals | Two stage rolling PCA on 252 days: core stocks with full windows give the factors, other stocks with at least 126 days are regressed on them; exact log residuals | `residual_reversion/factor_residuals.py` | `02_residualization` |
| Number of factors | Out of sample decorrelation, Marchenko Pastur count, eigengaps | `residual_reversion/decorrelation.py`, `scripts/run_choose_residualization.py` | `02_residualization` |
| Reversion test | Variance ratios with gaps against a within year date shuffle null | `residual_reversion/reversion.py`, `scripts/run_reversion_replication.py` | `03_reversion_and_null` |
| Trading test | Cartea, Cucuringu and Jin style reversal portfolio with turnover costs | `residual_reversion/reversal.py`, `scripts/run_reversal_test.py` | `04_reversal_portfolio` |
| Labels and ceiling | Fit free monthly reversal strength, fixed in advance in `docs/label_definitions.md`; maximum achievable $R^2$ | `residual_reversion/labels.py`, `scripts/run_ceiling.py` | `05_labels_and_ceiling` |
| Prediction | Ridge, LightGBM, TCN; out of sample $R^2$ with 12 month block bootstrap intervals | `scripts/run_baselines.py`, `scripts/run_tcn.py` | `06_prediction` |
| Reliability | Kalman latent state for reversal strength; smoothed state as a training target; lower turnover variants and a cost gate | `residual_reversion/reliability.py`, `scripts/run_reliability.py` | `07_reliability` |

Splits: training up to 2014, validation 2015 to 2018, test 2019 to 2025. All model parameters are fitted on training data only.

## Key definitions

Residual log return, given the fitted simple return $\hat r_{i,t}$ from the factor model:

$$\Delta Y_{i,t} = \log(1 + r_{i,t}) - \log(1 + \hat r_{i,t})$$

Daily reversal score for a group $A$, from the standardized deviation $z(D)$ at the close and the standardized next day residual return $z(r)$:

$$\rho_s = -\frac{1}{|A|} \sum_{i \in A} z(D_{i,s}) \, z(r_{i,s+1})$$

The monthly label $L$ is the average of $\rho_s$ over the month. The predictability ceiling compares the label's variance with its sampling noise:

$$R^2_{\max} = 1 - \frac{\overline{\operatorname{Var}(\text{noise})}}{\operatorname{Var}(L)}$$

Reliability model, with the noise variance $r_m$ known each month:

$$L_m = \mu_m + \varepsilon_m, \quad \varepsilon_m \sim N(0, r_m), \qquad \mu_m - c = \phi(\mu_{m-1} - c) + \eta_m, \quad \eta_m \sim N(0, q)$$

## Results

### Residualization
* The decorrelation criterion keeps improving up to $k = 200$, so it cannot choose $k$.
* The largest eigengaps are at $k = 2$ to $4$; the Marchenko Pastur count has median 18 (range 16 to 20).
* **Decision:** $k = 18$, with sensitivity runs at $k = 6$ and $k = 50$ (documented in `docs/label_definitions.md`).
* Industry (FF12) grouping removes about as much correlation as 2 to 3 PCA factors, random matrix clusters about as much as 5.

### Reversion exists, but is short
Variance ratio excess over each panel's own shuffle null:

| Panel | $q = 5$ | $q = 20$ | $q = 60$ |
|---|---|---|---|
| Daily point in time universe | 0.027 | 0.033 | 0.034 |
| Balanced 659 survivors | 0.020 | 0.043 | 0.066 |

* In the honest universe reversion stops building after 5 to 20 days.
* The slow reversion in the survivor panel is mostly survivorship and composition.
* The null itself is far below 1 (VR(60) about 0.89) because many series are short, so a variance ratio without a null overstates reversion.
* With $k = 50$ about a quarter less reversion remains beyond 10 days.

### Reversal portfolio
* Gross Sharpe 2000 to 2022: 0.94 on FF12 groups of raw returns (paper: 1.08), 1.71 for one group on PCA residuals. Clusters add nothing.
* Turnover is about 137 times capital a year, so at 5 bp per trade the net result is about zero.
* Gross Sharpe falls from 2.65 (2000 to 2007) to 0.65 (2020 to 2025).

### Ceiling
| Level | $R^2_{\max}$ | 95% interval |
|---|---|---|
| Market | 0.25 | 0.05 to 0.35 |
| Cluster | 0.06 | 0.01 to 0.10 |
| Stock | 0.19 | $-0.08$ to 0.32, not distinguishable from 0 |

### Prediction (test 2019 to 2025)
* Market ridge: $R^2 = 0.054$ [0.006, 0.128]; persistence 0.
* LightGBM 0.039 in the baseline run and 0.072 in the reliability run (step 7), on the same 84 test months. The gap is itself a sign of how little signal there is to fit.
* Cluster LightGBM: 0.015.
* The only stable drivers are residual dispersion and residual volatility.
* TCN over ridge: $-0.7$ points [$-13$, $+16$].
* Placebo (2026-11-23): refitting on month-shuffled labels gives a mean test $R^2$ of $-0.007$ (ridge, 200 runs) and $-0.012$ (LightGBM); 0.5% of ridge runs reach 0.054. At cluster level none of 40 runs reaches the real value.

### Ceiling estimator (2026-11-23)
* The main noise estimate is the within-month variance of the daily score over the number of days. On simulated labels with a known signal share it recovers the share within 0.01 (`tests/test_ceiling.py`).
* `R2_max_shuffle` (0.67 at market level) takes the noise from date-shuffled labels. Shuffling also removes real day-to-day variation in reversal, so it counts that variation as predictable. The simulation reproduces the gap (true 0.14, main estimate 0.14, shuffle estimate 0.50). The main estimate is the one to use.

### Break-even cost (2026-11-23)
* Gross annual return over annual turnover for the residual reversal book: 8.5 bp per trade in 2000 to 2007, 5.8 bp in 2008 to 2012, 2.9 bp in 2013 to 2019, 2.7 bp in 2020 to 2025.

### Reliability state
* Signal share 0.22, $\phi = 0.79$, half life about 2.9 months.
* Reliability (state over its standard deviation) fell from about 3 (2000 to 2006) to about 1 to 1.5 after 2010.
* Credibly positive in 40% of months, never credibly negative.
* Correlation with residual dispersion: 0.58.
* Training on the smoothed state is worse on the realized label than training on the label itself (ridge 0.037 vs 0.053, LightGBM 0.023 vs 0.072).
* Every lower turnover variant (hold 3 to 21 days, entry thresholds) is net positive 2000 to 2014 and net zero or negative from 2015; the variant chosen on training loses about 1.4% a year net after 2015.
* A cost gate that switches the strategy off in weak months is on in 99 to 100% of months, so it changes nothing.

## Insights

1. Large cap residual reversion is a days to weeks effect, not a months effect.
2. Survivor panels and short series both create fake reversion; a point in time universe and a pipeline null are necessary.
3. The useful timing question is market wide ("is this a good month for reversion?"), not stock selection.
4. Reversion is strongest when residual dispersion and volatility are high (early 2000s, crises). This echoes Nagel (2012), who links reversal returns to VIX.
5. Once enough factors are removed, industry and cluster grouping adds nothing.
6. With a signal this small, simple linear models capture all of it; deep models and denoised targets do not help.
7. Since 2015 the gross edge is smaller than the cost of capturing it in a large cap universe.

## What the contribution is

The economic findings (decline of reversal profits, link to volatility) are known. The contribution is the setup:

* a point in time universe instead of survivors;
* a shuffle null for variance ratios;
* labels fixed before seeing results;
* the ceiling measured before any ML, which rules out stock level timing;
* an explicit check that costs absorb whatever timing ability exists.

## Why it stops

Three checks, each needed before the next was worth doing. Reversion beyond the null exists but is small. Its strength is predictable only at market level, with a ceiling of 0.25 of which models reach 0.05. The predictable part does not survive costs: the break-even cost fell below 3 bp per trade after 2013. More model capacity cannot change that, so the project stopped. The thesis route had already closed for administrative reasons, and I chose an industry internship over continuing.

## Open items

* Other PCA layers not yet tested: EWMA, RMT cleaned, Average Oracle, fast/slow.
* Smaller or less liquid stocks, where reversal is classically stronger but costs are higher.
* CRSP history back to 1926 for more independent months (data is already downloaded).

## Practical notes

* Tests: `tests/`, 45 passing, including the ceiling simulation and the README number checks (the 20 tests of the archived v0 code moved to `archive/v0/tests/`).
* Notebooks are generated by `scripts/make_method_notebooks.py` and executed through the nbconvert Python API.
* CRSP data must not be published; the license forbids redistribution.
