# Residual reversion

**When can we expect mean reversion in US equity residuals, and can its timing be predicted well enough to trade on?**

A study on full CRSP daily data (1999 to 2025): a point-in-time large cap universe, a rolling PCA factor model that handles stocks entering and leaving, a date-shuffle null for every reversion statistic, labels fixed before seeing results, and the predictability ceiling measured before any machine learning.

## Short answer

Reversion in large cap PCA residuals is real but short and small. It stops building after 5 to 20 days and accounts for about 3% of residual variance. How strong it will be next month is partly predictable at market level, mainly from residual dispersion and volatility, and not predictable for individual stocks. Its strength has declined since the early 2000s. After transaction costs a reversal strategy earns nothing from 2015 onward, and the predictable part of its strength is too small to fix that.

![Variance ratio excess over the shuffle null, by horizon](results/vr_excess.png)

*Variance ratio of the shuffle null minus that of the real residuals: above zero means reversion. In the honest point-in-time universe (blue) reversion stops building after about 10 days. The balanced panel of survivors (orange) seems to keep reverting for months, and that is mostly survivorship. Source: `results/reversion_replication.csv`, from `scripts/run_reversion_replication.py`.*

## Why the project stops here

This started as my planned graduation project: use interpretable machine learning to decide when a simple mean-reversion model is reliable enough to trade on. The thesis route closed for administrative reasons, I continued it independently, and then stopped once the answer was clear. I chose an industry internship instead. Each step had to pass before the next was worth doing:

1. **Is there reversion beyond the null?** Yes, but it is short (5 to 20 days) and small (about 3% of residual variance).
2. **Is its strength predictable enough for machine learning to matter?** Only at market level. The ceiling is $R^2_{\max} = 0.25$, the best model reaches 0.054, and a TCN adds nothing over ridge. At stock level the ceiling cannot be told apart from zero.
3. **Does the predictable part survive costs?** No. The cost per trade at which the residual reversal book breaks even fell from 8.5 bp (2000 to 2007) to 2.7 bp (2020 to 2025), every lower turnover variant is net zero or negative from 2015, and a cost gate is on in 99 to 100% of months.

With steps 2 and 3 failed, more model capacity cannot help, so I stopped rather than tune. [`notebooks/00_project_overview.ipynb`](notebooks/00_project_overview.ipynb) tells the whole path, including the two earlier versions of the question.

## What is different from the usual setup

The economic findings (reversal profits that decline over time and are linked to volatility, as in Nagel 2012) are known. The contribution is the setup that keeps them honest:

* **A point-in-time universe** instead of survivors. Each day it holds the top 25% of common stocks by market cap at the previous close, delisted stocks included (about 1,000 a day).
* **A shuffle null for variance ratios.** Dates are permuted within each year and the whole pipeline is rerun. The null sits far below 1 (VR(60) is about 0.89) because many series are short, so a variance ratio read without a null overstates reversion.
* **Labels fixed in advance** in [`docs/label_definitions.md`](docs/label_definitions.md), dated before any predictor was computed.
* **The ceiling before the model.** The maximum achievable $R^2$ is measured from the labels' own sampling noise, before any model is fitted. At stock level it cannot be told apart from zero, so no stock level model was built.
* **A placebo for the models.** Refitting them on month-shuffled labels gives a test $R^2$ at or below zero, so the small real $R^2$ is not leakage.
* **An explicit check that costs absorb** whatever timing ability exists.

## Results

All numbers come from the files in `results/`, which `scripts/make_results.py` copies from the run outputs. Settings: $k = 18$ PCA factors, a 252 day estimation window, training up to 2014, validation 2015 to 2018, test 2019 to 2025. All model parameters are fitted on training data only.

**Residualization** (`k_choice.csv`, `scripts/run_choose_residualization.py`). Out-of-sample decorrelation keeps improving up to $k = 200$, so it cannot choose $k$. The Marchenko-Pastur noise edge gives a median of 18 signal directions (range 16 to 20, stable over time). $k = 18$ was fixed before any reversion result, with $k = 6$ and $k = 50$ as sensitivity runs.

**Reversion exists, but is short** (`reversion_replication.csv`). Variance ratio excess over each panel's own shuffle null, on volatility-standardized residuals:

| Panel | $q = 5$ | $q = 20$ | $q = 60$ |
|---|---|---|---|
| Point-in-time top 25% | 0.027 | 0.033 | 0.034 |
| Balanced 659 survivors | 0.020 | 0.043 | 0.066 |

**Reversal portfolio** (`reversal_summary.csv`, `scripts/run_reversal_test.py`). This is a within-group 5 day reversal in the style of Cartea, Cucuringu and Jin (2023). On FF12 industry groups of raw returns, the gross Sharpe ratio over 2000 to 2022 is 0.94 (the paper reports 1.08). With a single group on PCA residuals it is 1.71. Turnover is about 130 to 140 times capital a year, so at 5 bp per trade the net result is about zero. Gross Sharpe falls from 2.65 (2000 to 2007) to 0.65 (2020 to 2025).

The cost per trade at which the residual book breaks even (`breakeven.csv`) is gross annual return divided by annual turnover. It falls from 8.5 bp (2000 to 2007) to 2.9 bp (2013 to 2019) and 2.7 bp (2020 to 2025). This does not depend on the 5 bp assumption.

![Cumulative return of the residual reversal book before and after costs](results/reversal_cumulative.png)

**Predictability ceiling** (`ceiling.csv`, `scripts/run_ceiling.py`). The monthly label is the average daily reversal score:

$$\rho_s = -\frac{1}{|A|} \sum_{i \in A} z(D_{i,s}) \, z(r_{i,s+1}), \qquad R^2_{\max} = 1 - \frac{\overline{\operatorname{Var}(\text{noise})}}{\operatorname{Var}(L)}$$

| Level | $R^2_{\max}$ | 95% interval |
|---|---|---|
| Market | 0.25 | 0.05 to 0.35 |
| Cluster | 0.06 | 0.01 to 0.10 |
| Stock | 0.19 | $-0.08$ to 0.32, so not above zero |

The noise variance is the within-month variance of the daily score divided by the number of days. `tests/test_ceiling.py` checks on simulated labels that this recovers a known signal share. `ceiling.csv` also has `R2_max_shuffle`, which takes the noise from labels on date-shuffled residuals instead. Shuffling removes real day-to-day variation in reversal as well as the signal, so that version counts the variation as predictable and overstates the ceiling (0.67 at market level). The simulation reproduces this, so 0.25 is the number to use.

**Prediction, test 2019 to 2025** (`baselines.csv`, `tcn.csv`). Market level ridge regression reaches $R^2 = 0.054$ [0.006, 0.128] and LightGBM 0.039. Persistence of last month's label gives 0. At cluster level LightGBM reaches 0.015. The only stable drivers are residual dispersion and residual volatility. A temporal convolutional network adds $-0.7$ points over ridge [$-13$, $+16$]: with a signal this small, a linear model captures all of it.

**Placebo** (`placebo.csv`, `scripts/run_placebo.py`). The same models refitted on labels with the months shuffled reach a mean test $R^2$ of $-0.007$ (ridge) and $-0.012$ (LightGBM) over 200 runs; 0.5% of ridge runs reach the real 0.054. At cluster level none of 40 runs reaches the real value. The signal is small but real.

![Predictability ceiling and achieved test R squared by level](results/ceiling_vs_achieved.png)

**Reliability as a latent state** (`reliability_*.csv`, `scripts/run_reliability.py`). This is a Kalman model for the monthly label, with the label's noise variance $r_m$ known each month:

$$L_m = \mu_m + \varepsilon_m, \quad \varepsilon_m \sim N(0, r_m), \qquad \mu_m - c = \phi(\mu_{m-1} - c) + \eta_m$$

The signal share is 0.22, with $\phi = 0.79$ and a half life of about 2.9 months. Training on the smoothed state is worse than training on the raw label (ridge 0.037 vs 0.053). Every lower turnover variant is net positive 2000 to 2014 and net zero or negative afterwards. A cost gate that switches trading off in weak months is on in 99 to 100% of months, so it changes nothing.

![Monthly market reversal strength and its filtered state](results/reliability_state.png)

## Pipeline

| Step | Code | Notebook |
|---|---|---|
| CRSP download (CIZ tables, 1925 to 2025, verified against WRDS) | `scripts/wrds_download.py`, `residual_reversion/data.py` | |
| Point-in-time universe | `residual_reversion/universe.py` | `01_universe` |
| Two stage rolling PCA: core stocks with full windows give the factors, other stocks with at least 126 days are regressed on them; exact log residuals | `residual_reversion/factor_residuals.py` | `02_residualization` |
| Number of factors | `residual_reversion/decorrelation.py`, `scripts/run_choose_residualization.py` | `02_residualization` |
| Variance ratios against the shuffle null | `residual_reversion/reversion.py`, `scripts/run_reversion_replication.py` | `03_reversion_and_null` |
| Reversal portfolio with costs | `residual_reversion/reversal.py`, `scripts/run_reversal_test.py` | `04_reversal_portfolio` |
| Labels and ceiling | `residual_reversion/labels.py`, `scripts/run_ceiling.py` | `05_labels_and_ceiling` |
| Prediction (ridge, LightGBM, TCN) | `scripts/run_baselines.py`, `scripts/run_tcn.py` | `06_prediction` |
| Reliability state and cost gate | `residual_reversion/reliability.py`, `scripts/run_reliability.py` | `07_reliability` |

The residual log return, given the fitted simple return $\hat r_{i,t}$ from the factor model, is

$$\Delta Y_{i,t} = \log(1 + r_{i,t}) - \log(1 + \hat r_{i,t}).$$

## How to run

```bash
pip install -e ".[dev,tcn,notebooks]"
pytest                                   # 45 tests on synthetic data and results/, no CRSP needed
python scripts/reproduce.py              # main results, a few hours; --all adds TCN and reliability
python scripts/make_results.py           # rebuild results/ from existing outputs only
```

**Data.** CRSP is licensed through WRDS and cannot be redistributed, so it is not in this repository. With a WRDS account, run `scripts/wrds_download.py` (see its header) and set `RR_CRSP_DB` to the resulting DuckDB file. Two public series ship in `data/public/`: the daily risk-free rate (the RF column of Ken French's factor file; no Fama-French factors are used) and the daily VIX close. Intermediate files go to `outputs/crsp/` (or `RR_OUT_DIR`) and are not versioned.

## Layout

```
residual_reversion/   the package: universe, residuals, reversion, reversal, labels, reliability
scripts/              one script per step, plus reproduce.py and make_results.py
tests/                checks on synthetic data for every claim the pipeline relies on
notebooks/            00_project_overview.ipynb (the whole path, from results/ only); story/ tells the
                      argument on synthetic data and results/ (scripts/make_story_notebooks.py);
                      methods/ has one notebook per step (scripts/make_method_notebooks.py)
results/              aggregate tables and figures quoted above (tests/test_readme_numbers.py checks the quotes)
docs/                 codebase.md (what every module, script and test does), label definitions
                      fixed in advance, and the dated research log
archive/              superseded v0 experiment, see archive/README.md
```

## Limitations and what would reopen it

* **Only one residualization layer is tested.** Rolling PCA works. EWMA, RMT-cleaned, Average-Oracle and fast/slow PCA are not yet tested.
* **Large caps only.** Smaller and less liquid stocks, where reversal is classically stronger but costs are higher, are not covered.
* **Unused history.** CRSP goes back to 1926 and is already downloaded, but the study starts in 1999. Earlier data would give more independent months.
* **No proper choice of k.** $k$ is fixed from the noise edge, not chosen by a criterion. No criterion found a turning point.
* **Costs are a flat 5 bp per trade,** with no market impact model.
* **The VIX series ends on 2025-10-09.** Later months are forward filled.
* **What would reopen it:** smaller caps, where reversal is stronger, with a realistic cost model; a residualization layer that gives a clearly higher ceiling; or the pre-1999 history, which would tighten the intervals.
* **v0 is archived.** An earlier experiment on 95 stocks ("can a model judge when an OU fit beats a random walk") is in `archive/`. It is not part of this pipeline.

## References

See [`docs/references.md`](docs/references.md).
