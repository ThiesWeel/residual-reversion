# Codebase reference

What every part of the repository does, how the parts connect, and what the tests check. The README covers the research question and results; this file covers the code.

## Contents

1. [How the pieces fit](#how-the-pieces-fit)
2. [Package `residual_reversion/`](#package-residual_reversion)
3. [Scripts `scripts/`](#scripts-scripts)
4. [Tests `tests/`](#tests-tests)
5. [Data, outputs and results](#data-outputs-and-results)
6. [Notebooks](#notebooks)
7. [Configuration](#configuration)
8. [Known gaps](#known-gaps)

## How the pieces fit

```
CRSP via WRDS ──> scripts/wrds_download.py ──> crsp.duckdb  (private, RR_CRSP_DB)
                                                   │
             residual_reversion/universe.py  <─────┘   point-in-time Panel, cached in outputs/crsp/
                                │
             residual_reversion/factor_residuals.py     two-stage rolling PCA residuals dY
                                │
   ┌──────────────┬─────────────┼──────────────┬────────────────┬───────────────┐
 decorrelation  reversion     reversal       labels          reliability     clusters
 (choose k)     (VR + null)   (backtest)     (ceiling)       (Kalman)        (RMT groups)
   │              │             │              │                │
 run_choose_   run_reversion_ r un_reversal_  run_ceiling     run_reliability
 residualization replication  test           run_baselines   run_tcn, run_placebo
                                │
                  outputs/crsp/*.csv, *.parquet  (private, may hold per-stock rows)
                                │
              residual_reversion/report.py  (scripts/make_results.py)
                                │
                  results/  aggregate tables and figures, public, quoted by the README
```

`scripts/reproduce.py` runs the scripts in this order. Every script reads only what earlier steps wrote, so a single step can be rerun on its own.

## Package `residual_reversion/`

Fourteen modules, about 1,100 lines. Arrays are dates by stocks (rows are trading days, columns are CRSP permnos) unless stated otherwise.

### `config.py`: paths and settings

| Name | What it is |
|---|---|
| `ROOT`, `RESULTS_DIR` | Repository root and `results/` |
| `CRSP_DB_PATH` | CRSP DuckDB file, from `RR_CRSP_DB` (default `../wrds_database/crsp.duckdb`) |
| `OUT_DIR` | Intermediate outputs, from `RR_OUT_DIR` (default `outputs/crsp/`); created on import |
| `RF_PATH`, `VIX_PATH` | The two public series in `data/public/` |
| `Config`, `CFG` | Balanced comparison panel (2006 to 2024, at least \$1 bn on day one) and the time split: `train_end = 2014-12-31`, `val_end = 2018-12-31` |
| `PanelConfig` | Point-in-time universe: 1999-01-04 to 2025-12-31, top 25% by market cap, 252 day window, 126 day minimum history |

### `data.py`: loading

| Function | What it does |
|---|---|
| `load_prices(cfg, db_path)` | Total return index for the balanced panel: common stocks with a return on every day and at least `cfg.min_cap_start` on the first day. Survivorship biased by construction; used only for comparison |
| `simple_returns(prices)` | Daily simple returns from a price index |
| `load_rf(index, path)` | Daily risk-free rate from `data/public/rf_daily.csv`, forward filled onto `index` |
| `load_vix(index, path)` | Daily VIX close, forward filled onto `index` |
| `COMMON_STOCK` | SQL filter for CRSP CIZ common stocks (the CIZ equivalent of legacy `shrcd in (10, 11)`) |

### `universe.py`: the point-in-time universe

| Name | What it does |
|---|---|
| `Panel` | Dataclass: `ret` (simple returns, NaN when not listed), `eligible` (bool, decided from day $t-1$), `industry` (FF12 code per day and stock), `rf`, `market` (CRSP value-weighted return) |
| `build_panel(pc, db_path)` | Queries CRSP: each day, common stocks above the $1 - \text{top}$ quantile of market cap. Eligibility on day $t$ comes from the close of $t-1$, so day $t$'s return is earned after the decision. Delisted stocks stay in, with the delisting return on their last row |
| `load_panel(pc, cache)` | `build_panel` with a pickle cache in `OUT_DIR`. The cache stores plain fields, so it survives module renames |
| `balanced_panel(ret, rf, market)` | Wraps a complete return matrix as a `Panel` where every stock is always eligible, so the same code runs on the balanced panel and on synthetic data |
| `ff12_from_sic(sic)`, `FF12`, `FF12_NAMES` | Fama-French 12 industry from SIC codes; unlisted codes are Other |

### `factor_residuals.py`: two-stage rolling PCA (the main residualization)

For each day $t$:

1. **Factors.** The *core* is the eligible stocks with a complete window $t-L \dots t-1$. PCA of their correlation matrix gives eigenvectors $V_k$ and factor returns $F = Z V_k$. Because $T \ll N$, the eigenvectors come from the $T \times T$ matrix $Z Z^\top / T$.
2. **Loadings.** Core stocks use the closed form of `residuals.py`. Other eligible stocks with at least `min_obs` returns in the window get their own OLS on $F$ over the days they have.

Both give the fitted return $\hat r = r_f + \alpha + \beta F_t$ and the exact log residual

$$\Delta Y_{i,t} = \log(1 + r_{i,t}) - \log(1 + \hat r_{i,t}).$$

| Function | What it does |
|---|---|
| `fit_window(x_window, core, k_max)` | PCA of one window; returns a `WindowFit` (core index, means, std devs, eigenvalues, eigenvectors, standardized window) |
| `regress_on_factors(x, F, ok)` | OLS of each column on $[1, F]$ using only the days marked `ok` |
| `two_stage_residuals(panel, k, window, min_obs)` | Residuals for the whole panel, plus a daily spectrum table: the leading eigenvalues `lam1, lam2, ...`, `k_rmt` (eigenvalues above the Laloux-corrected Marchenko-Pastur edge), `n_core` and `n_other` |

### `residuals.py`: closed-form rolling PCA on a complete panel

| Name | What it does |
|---|---|
| `mp_edge(n, t)` | Upper Marchenko-Pastur edge $(1 + \sqrt{n/t})^2$ for a noise correlation matrix. Shared by `factor_residuals`, `decorrelation` and `clusters` |
| `rolling_pca_residuals(returns, rf, window, k)` | The single-stage version for a balanced panel, using $\beta_{ik} = s_i V_{ik}$, $\alpha_i = m_i$. Returns a `ResidualResult`. The pipeline no longer calls it; the tests use it as the reference that `two_stage_residuals` must reproduce |

### `decorrelation.py`: choosing the residualization

Scores candidate residualizations out of sample (fitted on $t-L \dots t-1$, applied to $t$): raw, market, market plus FF12 demeaning, market plus RMT cluster demeaning, and PCA with each $k$.

| Function | What it does |
|---|---|
| `excess_corr2(R)` | Mean squared off-diagonal correlation minus its pure-noise value $1/(n-1)$ |
| `loo_group_demean(e, groups)` | Subtracts the leave-one-out group mean |
| `score_residualizations(panel, ks, window, block)` | Scores every candidate on 63 day blocks (daily) and yearly blocks (5 day sums): `excess_corr2` and residual variance share |
| `one_se_choice(scores, ks, metric)` | Smallest $k$ within one block-bootstrap standard error of the best |
| `chosen_k()` | Reads the fixed $k$ (18) from `OUT_DIR/k_choice.csv`. Every later script gets $k$ from here |

### `clusters.py`: correlation clusters against the noise edge

| Function | What it does |
|---|---|
| `n_group_modes(fit, window)` | Number of eigenvalues above the Laloux-corrected Marchenko-Pastur edge, minus the market mode |
| `cluster_window(fit, window, seed)` | k-means on the normalized rows of eigenvectors $2 \dots k_{\text{rmt}}$, one cluster per group mode |
| `monthly_clusters(panel, window, seed)` | Labels refitted on the first trading day of each month and kept for the month; $-1$ outside the core |

### `reversion.py`: how strong is reversion

The variance ratio is

$$VR(q) = \frac{\operatorname{Var}(r_t + \dots + r_{t+q-1})}{q \operatorname{Var}(r_t)},$$

equal to 1 for a random walk and below 1 under reversion. A random walk plus an OU component with share $\pi$ and AR coefficient $b$ gives $VR(q) = (1-\pi) + \pi \frac{1 - b^q}{q(1-b)}$.

| Function | What it does |
|---|---|
| `vol_standardize(R, window)` | Divides by the trailing (strictly past) standard deviation |
| `variance_ratios(R, qs)` | Pooled VR on a complete panel |
| `variance_ratios_gaps(R, qs, min_days)` | Pooled VR on a panel with gaps; only uses $q$ day sums with every day present, so a gap is never bridged |
| `two_component_vr(qs, pi, b)`, `fit_two_component(qs, vr)` | The random walk plus OU curve and its least-squares fit |
| `block_bootstrap`, `permutation_null`, `ou_window_vr` | Generic helpers; not used by the current pipeline (see [Known gaps](#known-gaps)) |

The shuffle null itself (dates permuted within each year, whole pipeline rerun) is in `scripts/run_reversion_replication.py`.

### `reversal.py`: reversal portfolio with costs

The within-group reversal of Cartea, Cucuringu and Jin (2023). At rebalance day $t$, the deviation of stock $i$ in group $g$ is $D_i = \sum_{s=t-w+1}^{t} (R_{i,s} - \bar R_{g,s})$; previous winners are shorted and losers bought, 1 dollar per side.

| Function | What it does |
|---|---|
| `group_deviation(S, groups, members)` | $S_i$ minus its group mean |
| `target_weights(D, groups, p)` | Equal weights per side and group, groups averaged so the book is 1 dollar long and 1 dollar short |
| `backtest(R_signal, R_trade, eligible, groups, dates, w, hold, p, stop_win, cost_bp, start, end)` | Daily gross and net returns, turnover and position count. The signal and traded returns can differ (for example a residual signal with raw traded returns). Positions are held `hold` days or until the stop-win is hit |
| `summarize(daily)` | Annualized return, Sharpe and Sortino ratio of a daily return series (turnover is added by the scripts) |

### `labels.py`: fit-free labels (defined in `docs/label_definitions.md`)

| Function | What it does |
|---|---|
| `stock_reversal_terms(dY, eligible, groups, h)` | Per stock and day: $-z(D_{i,s-1})\,z(r_{i,s})$, standardized within the group that day; groups smaller than `MIN_GROUP = 10` are skipped |
| `monthly_group_labels(terms, groups, dates)` | Per month and group: the label $L$ (mean daily score) and its noise variance $\operatorname{Var}(\rho)/n_{\text{days}}$ |
| `monthly_stock_labels(terms, dates, columns)` | The same per stock |
| `r2_max(label, noise_var)` | Predictability ceiling $R^2_{\max} = 1 - \overline{\text{noise var}} / \operatorname{Var}(L)$ |
| `mean_pairwise_corr(R)`, `cohesion_loss(...)` | Secondary label: how much a cluster's internal correlation drops after formation |
| `month_ids(dates)` | Integer month id, $12 \cdot \text{year} + \text{month}$ |

### `reliability.py`: reversal strength as a latent state

$$y_s = \mu_s + \varepsilon_s,\ \varepsilon_s \sim N(0, r_s), \qquad \mu_s - m = \phi(\mu_{s-1} - m) + \eta_s,\ \eta_s \sim N(0, q)$$

| Function | What it does |
|---|---|
| `kalman(y, m, phi, q, r)` | Filtered (causal) and Rauch-Tung-Striebel smoothed means and variances, and the log likelihood. `r` may be a scalar or known per period; NaN periods are skipped |
| `fit(y, r_known)` | Maximum likelihood for $m, \phi, q$ (and $r$ unless known), with $\phi \in (0, 1)$; also returns the signal share |

### `report.py`: building `results/`

| Function | What it does |
|---|---|
| `build_results()` | Copies the tables listed in `TABLES` from `OUT_DIR` to `results/`, writes `manifest.csv` (which script wrote each file, and whether it was present), `breakeven.csv` and the four figures. Returns the list of missing files |
| `vr_excess(rep)` | Shuffle-null VR minus real VR, by panel and horizon |
| `breakeven_costs(summary)` | Cost per trade at which the net return is zero: gross annual return / annual turnover |
| `fig_vr_excess`, `fig_reversal`, `fig_reliability`, `fig_ceiling_vs_achieved` | The README figures |

Only aggregate statistics leave `OUT_DIR` through this module, which is what keeps `results/` publishable.

### `residualizers.py`: sixteen residualizations in one causal pass

`METHODS` lists them: raw; market (CAPM); market+FF12; the Avellaneda-Lee sector arm (`sector_beta`: 60 day regression on a leave-one-out cap-weighted FF12 index); PCA with $k = 1, 2, 6, 18, 50$; PCA with $k$ re-counted daily above the noise edge; PCA with Onatski's median count; the Avellaneda-Lee PCA spec (`pca15_al`: 15 eigenportfolios from 252 days, betas from 60 days); and PCA $k = 18$ on 63, 126 and 504 day windows and on an exponentially weighted window. Every method keeps one definition of "common" over an OU window; rules whose definition switches inside a window are left out on purpose (see notebook 1b, part D).

| Function | What it does |
|---|---|
| `residual_stream(panel, window, ks, k_fast, fast_window, ewma_half_life, start)` | Generator over days: the core stocks (complete 252 day window and a return today) and, per method, their exact log residual. Holds one day at a time, so it runs on the full CRSP panel |
| `collect_residuals(panel, **kw)` | The same stream as full arrays per method; for synthetic panels in tests and notebooks |
| `ewma_fit(x_window, half_life, k)` | Weighted means, sds and top $k$ eigenvectors of the weighted correlation matrix |

### `factor_count.py`: rules for the number of factors

From one window's eigenvalues: `mp_laloux` (Marchenko-Pastur edge with the Laloux correction), `largest_gap`, `ahn_horenstein` (eigenvalue ratio), `bai_ng` ($IC_{p2}$), `onatski` and `onatski_detail` (Onatski 2010 edge distribution estimator, returning the count and its threshold $\delta$, with tuning `c`, `n_pts`, `r_max`), and `all_counts`.

### `dependence.py`: the chain after residualization, per window

| Function | What it does |
|---|---|
| `window_ou(dY, ahead)` | For each stock in a window of residuals: AR(1) slope $b$ of the cumulative spread, half life, admissibility (Avellaneda and Lee rule), s-score and signal; with `ahead`, the OU and random walk forecast errors and the signal's outcome |
| `agreement(a, b)` | Two methods on the same stocks: rank correlation of $b$, overlap of admissible sets, share of signals that agree or are opposite |

### `synthetic.py`: a market with a known answer

`simulate_market(T, N, n_industries, n_style, ou_share, b, idio_vol, loading_drift, seed)` returns a `SyntheticMarket`: a `Panel` built from a market factor, industry and style factors (loadings may drift) plus an idiosyncratic part that is a random walk plus a planted OU component of known share $\pi$ and speed $b$. It also returns the true idiosyncratic returns, factors and loadings, so any residualization can be scored against the truth.

### `plotting.py`

`use_style()`, `label_end()`, `zero_line()` and the colour constants (`SERIES`, `INK2`, `MUTED`, `AXIS`) shared by the figures and notebooks.

## Scripts `scripts/`

| Script | Step | Reads | Writes to `OUT_DIR` | Runtime |
|---|---|---|---|---|
| `wrds_download.py` | 1. Download CRSP (CIZ tables) | WRDS (needs an account) | `crsp.duckdb` | hours, once |
| `run_residualization_dependence.py` | 3b. Pass 1: daily eigenvalues and five factor counts. Pass 2: sixteen residualizations on the same stocks: OU fit, signals and outcomes per method and their agreement, at every month end 2000 to 2025 | panel | `dependence_methods.csv`, `dependence_pairs.csv`, `dependence_vr.csv`, `dependence_spectrum.csv` (aggregates only) | about 25 minutes |
| `run_onatski_dynamic.py` | 3c. Diagnostic: PCA with Onatski's daily count against fixed $k = 2$ and $k = 18$; how often $k$ switches inside an OU window and what that does to agreement | panel | `onatski_dynamic.csv`, `onatski_dynamic_methods.csv` | about 3 minutes |
| `run_choose_residualization.py` | 3. Score residualizations, choose $k$ | panel | `residualization_scores.csv`, `decorrelation_choice.csv`; `k_choice.csv` was written by hand from these | long |
| `run_reversion_replication.py` | 4. VR on daily, balanced and survivor panels against the within-year shuffle null; $k = 6, 18, 50$ | panel, CRSP | `reversion_replication.csv`, `residuals_daily_k{k}.pkl` | longest (8 null reps) |
| `run_reversal_test.py` | 5. Reversal portfolio: one group, FF12, RMT clusters; raw and residual signals; 0 and 5 bp | panel, residuals | `reversal_summary.csv`, `reversal_daily.parquet` | medium |
| `run_ceiling.py` | 7. Labels at market, cluster and stock level; ceiling with block bootstrap; persistence; cohesion loss | panel, residuals | `labels_*.parquet`, `ceiling.csv` | medium |
| `run_baselines.py` | 8. Training mean, persistence, ridge, LightGBM; only for levels whose ceiling interval is above zero | labels, panel, VIX | `baselines.csv`, `baseline_preds.parquet` | short |
| `run_placebo.py` | 8b. The same models on month-shuffled labels | `baseline_preds.parquet` | `placebo.csv` | short, no CRSP |
| `run_tcn.py` | 8c. Temporal convolutional network on 126 days of daily market channels, 5 seed ensemble, paired difference to ridge | panel, residuals, VIX | `tcn.csv`, `tcn_preds.parquet` | medium, needs `torch` |
| `run_reliability.py` | 9. Kalman state per series, models trained on raw vs smoothed labels, turnover variants and a cost gate | panel, residuals, VIX | `reliability_*` | medium |
| `make_results.py` | Build `results/` via `report.build_results()` | `OUT_DIR` | `results/` | seconds, no CRSP |
| `make_method_notebooks.py` | Generate `notebooks/methods/01..07` | `OUT_DIR` | notebooks | seconds |
| `make_story_notebooks.py` | Generate `notebooks/story/00, 01, 01b, 02` | `results/` and synthetic data | notebooks | about 1 minute, no CRSP |
| `make_overview_notebook.py` | Generate `notebooks/00_project_overview.ipynb` | `results/` only | notebook | seconds, no CRSP |
| `reproduce.py` | Run the main steps in order, then `make_results` | | | a few hours |

`reproduce.py` runs `run_choose_residualization`, `run_residualization_dependence`, `run_reversion_replication`, `run_reversal_test`, `run_ceiling`, `run_baselines` and `run_placebo`. With `--all` it also runs `run_tcn` and `run_reliability`, and `--notebooks` regenerates the method notebooks. Each step is a subprocess, and a failure stops the run.

All model fitting respects the time split from `config.py`: parameters are fitted on months up to 2014, early stopping and variant choice use 2015 to 2018, and the reported numbers are on 2019 onward. Intervals are 12 month block bootstraps.

## Tests `tests/`

Run with `pytest` from the repository root: **54 tests, all passing, about 35 seconds, no CRSP needed.** They use synthetic data with known answers, except `test_readme_numbers.py`, which reads `results/`.

### `test_residualizers.py`: the synthetic market, the residualization family and the factor counts (9 tests)

| Test | What it checks |
|---|---|
| `test_synthetic_market_plants_the_stated_reversion` | The generator plants the stated OU share and speed (recovered by the two-component fit), and returns are exactly factors plus idiosyncratic part |
| `test_pca_methods_equal_two_stage_residuals_on_core_stocks` | The pca methods equal `two_stage_residuals`, and raw equals the excess log return |
| `test_all_methods_are_causal` | Changing returns after day 200 leaves every method's residuals before it unchanged |
| `test_the_right_residualization_recovers_the_true_idiosyncratic_return` | With a long window and many stocks, the true factor count is closest to the truth; too few or too many factors are worse |
| `test_window_ou_matches_ols_and_its_formulas` | The AR(1) slope equals OLS, half life and OU forecast follow their formulas, a far stretched reverting spread gives a sell signal |
| `test_agreement_of_identical_and_of_opposite_signals` | Identical methods agree fully; flipped signals count as opposite |
| `test_avellaneda_lee_pca_and_long_window_by_hand` | `pca3_al` equals a hand-made 40 day regression on eigenportfolios; a 150 day window starts only once 150 days exist and matches a hand-made fit |
| `test_sector_regression_uses_a_leave_one_out_cap_weighted_index` | `sector_beta` matches a hand-made regression on the leave-one-out index with lagged cap weights, and a stock's own return never enters its own index |
| `test_factor_count_rules_on_clean_and_on_fat_tailed_noise` | Every rule finds clean factors; with fat tails and volatility clustering Marchenko-Pastur overcounts while Onatski finds the true 5 |

### `test_residualization.py`: the residuals are right and causal (5 tests)

| Test | What it checks |
|---|---|
| `test_closed_form_equals_regression_on_pc_scores` | The closed form $\beta = s V$, $\alpha = m$ in `rolling_pca_residuals` equals an explicit OLS of each stock on the PC scores, to machine precision, including the exact log residual |
| `test_residuals_are_causal` | Residuals up to day 300 are identical whether or not later data exist |
| `test_two_stage_matches_rolling_pca_on_a_complete_panel` | On a balanced panel, `two_stage_residuals` reproduces the closed-form reference |
| `test_two_stage_gives_a_new_stock_a_regression_on_the_factors` | A stock listed on day 200 has no residual until it has `min_obs` days, is then handled by its own OLS on the core factors (checked by hand on day 260), and joins the core once its window is complete |
| `test_two_stage_is_causal_and_keeps_delisting_return` | A $-90\%$ delisting return shows up as a large negative residual and the stock disappears afterwards; changing one stock's returns after day 300 leaves every residual before it unchanged |

### `test_reversion.py`: variance ratios (3 tests)

| Test | What it checks |
|---|---|
| `test_vr_is_one_for_iid` | $VR(q) \approx 1$ for i.i.d. returns |
| `test_two_component_fit_recovers_parameters` | On a simulated random walk plus OU with $\pi = 0.3$, $b = 0.7$, the fit recovers both |
| `test_vr_with_gaps_matches_complete_and_does_not_bridge_gaps` | `variance_ratios_gaps` equals `variance_ratios` on complete data, and a gap followed by a move that would look like reversion if bridged does not change the result |

### `test_reversal_and_labels.py`: portfolio and labels (2 tests)

| Test | What it checks |
|---|---|
| `test_reversal_weights_costs_and_holding` | Group deviations and weights by hand (1 dollar long, 1 short); on a two-stock example: turnover 2.0 at entry, the gross return, net = gross minus turnover times 10 bp, and no trading during the 3 day hold |
| `test_reversal_label_sign_and_nesting` | Simulated reversal gives a clearly positive label, a random walk a label near zero, and the market label equals the average stock label |

### `test_ceiling.py`: the predictability ceiling (3 tests)

Simulates 312 months of 21 daily scores, $\rho_{m,d} = \mu_m + u_{m,d} + e_{m,d}$, where $\mu_m$ is the predictable monthly strength, $u$ real within-month variation and $e$ sampling noise with changing volatility. The true ceiling is $\operatorname{Var}(\mu)/\operatorname{Var}(L)$.

| Test | What it checks |
|---|---|
| `test_ceiling_is_zero_without_signal` | With no signal, `r2_max` is within 0.03 of zero |
| `test_ceiling_recovers_a_known_signal_share` | True shares of about 0.1, 0.2 and 0.5 are recovered within 0.03 |
| `test_shuffle_ceiling_overstates_when_reversal_varies_within_the_month` | The main estimate stays right, while the shuffle-based alternative overstates by more than 0.2. This is why the README uses 0.25, not the 0.67 in `R2_max_shuffle` |

### `test_reliability.py`: the Kalman model (2 tests)

| Test | What it checks |
|---|---|
| `test_kalman_recovers_a_latent_ar1_and_smoother_beats_filter` | On a simulated latent AR(1) with missing periods: the optimizer reaches the true likelihood, recovers $m$, $\phi$ and $r$; error ordering smoother < filter < raw observation; the filter is causal |
| `test_kalman_with_known_noise_variance` | With noise variance known and different every period, $\phi$ and the signal share are recovered and the same error ordering holds |

### `test_data.py`: loading CRSP (2 tests)

| Test | What it checks |
|---|---|
| `test_load_prices_selects_universe_and_compounds_returns` | On a tiny synthetic CRSP DuckDB file with 5 stocks: an ETF, a stock with a missing return and one below the size floor are excluded; a 2-for-1 split does not create a fake return; returns compound correctly |
| `test_ff12_mapping` | SIC codes map to the right FF12 industries, unknown codes to Other |

### `test_readme_numbers.py`: the README matches the results (28 tests)

27 parametrized checks plus one placebo check. Each recomputes a number from `results/*.csv` (VR excess, ceilings and intervals, ridge, LightGBM and TCN $R^2$, signal share, $\phi$, Sharpe ratios by period, break-even costs, placebo means and share), rounds it as the README prints it, and asserts that exact text is in `README.md`. A rerun that changes a result fails here until the README is updated.

### What the tests do not cover

- `universe.build_panel` (needs CRSP; `test_data.py` covers the loading logic of the balanced panel only)
- `decorrelation`, `clusters` and `labels.cohesion_loss`
- The scripts themselves, including the shuffle null in `run_reversion_replication.py` and the model fitting in `run_baselines.py` and `run_tcn.py`. Their correctness rests on the tested building blocks and on the placebo result
- The figures in `report.py`

## Data, outputs and results

| Location | Contents | Versioned |
|---|---|---|
| `data/public/rf_daily.csv` | Daily one-month T-bill rate (decimal), the RF column of Ken French's daily factor file, 1963 to 2026-03 | yes |
| `data/public/vix_daily.csv` | Daily VIX close, 2005-01-03 to 2025-10-09 | yes |
| CRSP DuckDB (`RR_CRSP_DB`) | Licensed CRSP data | no, never |
| `outputs/crsp/` (`RR_OUT_DIR`) | Panel cache, residuals, labels, predictions, daily backtests; may hold per-stock rows | no (`.gitignore`) |
| `results/` | Aggregate tables, `manifest.csv`, `breakeven.csv` and four PNGs; `results/history/` holds aggregate v0 tables for the overview notebook | yes |

`.gitignore` also excludes `*.duckdb`, `*.ddb`, `*.pkl`, `*.parquet`, `.pgpass`, `.venv*/` and `notebooks/private/`.

## Notebooks

| Notebook | What it shows | Needs |
|---|---|---|
| `story/00_the_original_idea` | The chain residualize, OU fit, signals, ML, statement, walked through on one synthetic stock; what a judge would face even with a perfect residualization | synthetic only |
| `story/01_no_ground_truth` | The residualization has no ground truth: synthetic recovery by sample size, Marchenko-Pastur, real rules for $k$ that disagree (2, 18, 200) | `results/` |
| `story/01b_counting_factors` | Marchenko-Pastur against Onatski: when each rule is right (synthetic grid), Onatski's tuning, both over time, what a daily switching $k$ does, and the asymmetric cost of a wrong $k$ | `results/` and synthetic |
| `story/02_everything_downstream_moves` | Eleven residualizations: per stock the OU fits and signals disagree; in aggregate they agree and look like a random walk; window choices change even the aggregate | `results/` |
| `notebooks/00_project_overview.ipynb` | The whole research path, including the earlier versions of the question | `results/` only |
| `methods/01_universe` | Who is in the sample each day, who leaves and how, and how much survivorship matters for reversion | `OUT_DIR` |
| `02_residualization` | The candidates, random matrix theory, the real spectrum, choosing $k$ out of sample | `OUT_DIR` |
| `03_reversion_and_null` | The variance ratio, the two-component model, the shuffle null, and why a 5 day portfolio can still earn | `OUT_DIR` |
| `04_reversal_portfolio` | Reproduction of Cartea, Cucuringu and Jin, costs, decline over time | `OUT_DIR` |
| `05_labels_and_ceiling` | The fit-free label, the ceiling by level, and the secondary cohesion label | `OUT_DIR` |
| `06_prediction` | Baselines first, then the TCN | `OUT_DIR` |
| `07_reliability` | Kalman state, whether the smoothed target helps, and whether reliability makes the strategy pay | `OUT_DIR` |

The notebooks are generated by `scripts/make_story_notebooks.py`, `scripts/make_method_notebooks.py` and `scripts/make_overview_notebook.py`; edit those scripts, not the notebooks.

## Configuration

| Variable | Default | Used by |
|---|---|---|
| `RR_CRSP_DB` | `../wrds_database/crsp.duckdb` | `config.py`, `wrds_download.py` |
| `RR_OUT_DIR` | `outputs/crsp/` | `config.py` |
| `WRDS_USERNAME` | none (the `wrds` package asks, or uses `~/.pgpass`) | `wrds_download.py` |

Install with `pip install -e ".[dev,tcn,notebooks]"`. The extras are `tcn` (torch), `notebooks` (nbconvert, nbformat, ipykernel) and `dev` (pytest). Python 3.11 or later. Run `wrds_download.py` in its own Python 3.11 environment (see its header).

## Known gaps

- `reversion.block_bootstrap`, `reversion.permutation_null` and `reversion.ou_window_vr` are not called by any script or notebook. They are kept as generic tools; the pipeline uses its own shuffle null and bootstraps.
- `k_choice.csv` is written by hand, because no automatic rule found a turning point (see `scripts/run_choose_residualization.py`).
- The full `reproduce.py --all` run has not been repeated end to end since the package rename; the first step was verified byte-identical.
- Archived v0 code (`archive/v0/`) imports the old package name `ou_judge` and does not run against this package. `archive/README.md` describes it.
