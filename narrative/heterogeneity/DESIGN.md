# Heterogeneity or no signal: pre-registered design

*Written by Claude on 2026-11-29, on your idea, before any of these tests was run. Nothing in this folder has been run yet. Once you approve this file, it is frozen: any later change gets a dated entry under "Changes after approval" with its reason, and the report lists every deviation.*

## 1. The question and the four explanations

Earlier results (e2, e6, e8 and the power check, all on CRSP residual windows) found no per stock OU skill that stands out from the sign flip null, and no operating conditions model that does. The question here is which explanation fits that best:

1. **No signal.** No feature carries information about future OU skill in any group.
2. **Heterogeneity.** Features carry information, but the relation differs by group (stock, sector, year, cluster), possibly with opposite signs that cancel when pooled.
3. **Mismeasurement.** Features have no stable meaning (residualization, detrending), so relations that exist in one period or one definition do not carry over.
4. **Weak tools.** The models or the sample are too small to see an effect of realistic size.

Each test below states which of these it helps separate. No test can establish any of them; the report uses "evidence for", "no evidence of an effect larger than X" and "inconclusive".

## 2. Data, split and scope

* **Main data: CRSP residual windows.**
  * The repo's chosen residualization (two stage rolling PCA, $k = 18$, `outputs/crsp/residuals_daily_k18.pkl`).
  * The point in time top 25% universe, daily, 1999 to 2025.
  * Windows end on each month end. Stocks are eligible if they have a complete 60 day window and a complete outcome period.
  * To bound the run time, the e8 subsample of 1,600 random stocks (`numpy.random.default_rng(1)`) is used, about 450 eligible stocks per date.
* **Split.** As fixed in CLAUDE.md: train up to 2014, validation 2015 to 2018. **The test period (2019 onward) stays closed**, as in the environment study. Walk-forward evaluation (H4) runs inside 1999 to 2018 only.
* **Secondary data: your pair spreads (Cointegration-Algorithm).**
  * Your original GMM inputs, `snapshots/feature_snapshots.parquet`, as they are: 13 normalized features per pair and date, including `adf_p_ewma` and `kpss_p_ewma`.
  * Joined on pair and date to the outcome below, computed from the pair's log prices (`data/parquets/pairs/*.parquet`).
  * The spread for the outcome uses a causal 252 day rolling OLS hedge ratio. The stored `spread` column uses a full sample hedge ratio, which looks ahead.
  * Caveat: how the `_norm` features were normalized, and whether that used later data, cannot be checked from the files. Results on this data are secondary for that reason.
  * Yahoo prices, hand-picked tickers (survivorship). Aggregates only in the outputs.
* **Scope of every result:** these universes, these features, this outcome, $W = 60$, $H = 5$, daily data. Nothing is claimed beyond it.

## 3. Outcome and features

**Outcome $y$.** The OU skill against the random walk *after* the window, with the detrended fit (D1 (c), D2 (a), `narrative/detrend.py`) and the horizon of the main skill diagnostics, $H = 5$:

$$y_{i,\tau} = 1 - \frac{\sum_{d=\tau+1}^{\tau+21} e^{OU}_{i,d}}{\sum_{d=\tau+1}^{\tau+21} e^{RW}_{i,d}},$$

the forward skill over the 21 forecast origins after the window end $\tau$. Each origin uses its own trailing 60 day fit, so $y$ is resolved at $\tau + 26$. The windows are a month apart, so the outcome periods do not overlap. A binary version, $y > 0$, is used only where stated.

**Feature sets.**
* **(a) Operating conditions,** from `environment/` (the e1 features, raw CRSP):
  * stock: `rv5`, `rv21`, `range5`, `dvol5`, `turn5`, `spread5`, `amihud21`, `overnight21`, `jump21`, `corr21`;
  * market: `mkt_rv21`, `vix`, `disp21`, `lam1`;
  * residual: `resvol21`, `idio21`.

  As levels at $\tau$, and as z scores against the stock's own previous 126 days (the e2 definition), so 32 columns.
* **(b) Window shape,** on the 60 day window:
  * $\hat\phi$ (D1 (c));
  * the half life;
  * the trend slope in residual sd units ($z_\gamma$);
  * the residual volatility;
  * the ADF p-value (constant, no lagged differences, MacKinnon p-values);
  * the KPSS p-value (level stationarity, statsmodels' bandwidth rule, p-values interpolated from its table and clipped to [0.01, 0.10]).

  ADF and KPSS are computed on the cumulated residual of the window. The ADF statistic is computed in closed form for all windows at once. It is checked against `statsmodels.adfuller(maxlag=0, autolag=None)` on a sample in the tests, since 20 null draws of hundreds of thousands of windows rule out calling statsmodels per window.

All features are standardized with means and sds from the train period only.

## 4. The null and the corrections

* **Null.** Each residual gets an independent random sign: the sign flip null of the earlier work. Size and timing stay, reversion goes. Everything that depends on the residual is recomputed: $y$, the window shape features, `resvol21`, `idio21`. Raw stock and market features stay as they are, so their relation to $y$ is broken.
* **Null draws.** $B = 19$. A primary statistic is compared with its null draws as $z = (\text{real} - \bar{\text{null}}) / (s_{\text{null}} \sqrt{1 + 1/B})$. Its p-value comes from a t distribution with $B - 1 = 18$ degrees of freedom, one sided in the direction stated per test. The rank p-value is also reported; its smallest possible value is 0.05.
* **Multiple testing.**
  * The primary endpoints (marked P below) form one family per data set: 12 on CRSP, 6 on the pairs. They are corrected with Holm at $\alpha = 0.05$.
  * Inside H2, the per group tests use Benjamini Hochberg at $q = 0.10$.
  * Everything not marked P is descriptive.

## 5. The tests

Each test has one or two primary statistics (P) and a rule for "positive".

### H1. Clusters: stable, separated, useful?

* **Methods.**
  * Your `BayesianGMMRegimeDetector` (`models/break_detection.py`, Dirichlet process prior, up to 8 components, full covariance), called through its class without changes.
  * k-means, with $k$ from 2 to 10 chosen by silhouette on train.
  * HDBSCAN (scikit-learn), `min_cluster_size` = 1% of the sample; noise points form their own group.
* **Features:** set (a) and set (b) separately, and both together.
* **Stability.**
  * Fit on 1999 to 2006 and on 2007 to 2014, then label all train windows with both fits: the adjusted Rand index (ARI) between the two labelings.
  * Also the ARI between fits on 20 bootstrap samples of dates.
* **Separation:** the silhouette on a fixed subsample of 20,000 windows.
* **Usefulness.**
  * Cluster means of $y$ on train, applied to validation. Statistic: $R^2_{oos} = 1 - \text{MSE} / \text{MSE}(\text{train mean})$.
  * Compared with 200 random groupings of the same sizes.
* **P1 (stability):** the time split ARI of the GMM on set (a) plus (b), real against null (one sided, greater).
* **P2 (usefulness):** the GMM's $R^2_{oos}$ minus the 95th percentile of the random groupings, real against null (one sided, greater).
* **Positive:** P2 significant after Holm. Stability alone (P1) is not usefulness; a stable clustering of volatility levels is expected under the null as well, which is why the comparison is with the null.
* **Separates:** (2) heterogeneity (useful clusters) from (1) no signal. Stable but useless clusters point to structure in the features without a link to $y$. Unstable clusters with in-period usefulness point to (3).

### H2. Local fits

* **Groups:** stock (at least 60 train windows), sector (FF12), calendar year, and the GMM clusters of H1.
* **Per group and feature:** the OLS slope of $y$ on the standardized feature, with an HC1 standard error, on train.
* **Statistics:**
  * the number of BH discoveries at $q = 0.10$;
  * the dispersion of slopes (sd across groups minus the mean sampling sd);
  * the share of groups whose slope has the opposite sign to the pooled slope.
* **P3:** the number of BH discoveries over all groups and features, real against null (greater).
* **Positive:** P3 significant after Holm.
* **Separates:** (2) from (1). If the discoveries sit in year groups but not in stock or sector groups, that points to time variation, consistent with (3).

### H3. Spread of effects (random effects)

* **Method:** per feature and group type, a DerSimonian Laird random effects meta analysis of the H2 slopes. It gives $\tau^2$, the variance of the true effect across groups, and $I^2$.
* **P4:** the median $I^2$ over features for stock groups, real against null (greater).
* **P5:** the same for year groups.
* **Positive:** P4 or P5 significant after Holm.
* **Separates:** (2) heterogeneity across stocks (P4) from variation over time (P5, which points to (3)), and both from (1).

### H4. Local against global prediction

* **Method:** walk-forward by year inside 1999 to 2018. For each year $t$ from 2005 to 2018, train on all windows ending before $t$, minus a 26 day gap so that no outcome overlaps, and predict the windows of year $t$.
* **Models:**
  * global: ridge regression on the features, penalty chosen once on 1999 to 2004;
  * local: $k$ nearest neighbours in standardized feature space, $k \in \{50, 200, 1000\}$ fixed in advance, mean $y$ of the neighbours.
* **Statistic:** $R^2_{oos}$ of each model against the training mean, pooled over years. 90% interval from a bootstrap over months.
* **P6:** $R^2_{oos}(\text{kNN}, k = 200) - R^2_{oos}(\text{ridge})$, real against null (greater).
* **P7:** $R^2_{oos}(\text{ridge})$, real against null (greater): is there any global signal at all.
* **Positive:** P6 significant means local beats global beyond the null. P7 significant means there is a global signal.
* **Separates:** (1) from (2) and (4). With P7 not significant and P6 significant, the relation is local and cancels globally. With both not significant and good power in H6, (1) is favoured. With both not significant and poor power in H6, the result is inconclusive under (4).

### H5. Does similarity transfer?

* **Groups:** FF12 sectors, and the H1 GMM clusters.
* **Method:** for each group $g$, fit the ridge model on train data of $g$ only. Evaluate it on validation data of:
  * (a) the three groups whose feature means (train) are nearest to $g$;
  * (b) three random other groups (100 draws).
* **Statistic:** the mean $R^2_{oos}$ of (a) minus the mean of (b).
* **P8:** that difference for sectors; **P9:** for clusters; both real against null (greater).
* **Positive:** P8 or P9 significant after Holm.
* **Separates:** (2), where nearby groups share a relation, from (1). If the within-group fit holds in validation but transfer does not, that points to (3).

### H6. Positive control (synthetic)

* **Data:** `synthetic.simulate_market` with 10 industries, residualized by the pipeline (`two_stage_residuals`, $k$ = the true number of factors), with the same windows, $y$ and features.
* **Planted relation:** each stock's OU strength over time follows an observable condition $c_{i,t}$ (a slowly moving, recorded synthetic feature): the OU share is $\pi_{i,t} = \pi_0 (1 + s_g\, \delta\, c_{i,t})$ for industry $g$. Half the industries have $s_g = +1$ and half $s_g = -1$, so the pooled relation is about zero.

  `simulate_market` has one OU share for all stocks and days. The time-varying, group-dependent share is built in `narrative/heterogeneity/` by mixing two `simulate_market` draws with the same seed (as in the power check), without changing the package.
* **Grid:** $\delta$ in 6 steps from 0 to a value where the per group $R^2$ of $y$ on $c$ is about 0.05; 20 simulations per step at a reduced size; the full size only for the step nearest the detection threshold.
* **Reported:**
  * the detection rate of P2, P3, P4, P6 and P8 per $\delta$, and that P7 (pooled ridge) stays near its false positive rate;
  * the size bound: "a per group $R^2$ of X or more is detected with probability 0.8".
* **Separates:** (4) from the rest. It is the size bound every negative result above is stated against.

### Secondary data (pairs)

* **What runs:** H1 (P1, P2), H2 (P3, groups = pair, sector, year, cluster), H3 (P4) and H4 (P6, P7). They use your 13 GMM features, the same outcome, the same split years, and the same null. The null flips the spread increments and recomputes $y$; the features cannot be recomputed from the stored snapshots, so they stay fixed.
* **Holm family:** these 6 endpoints.
* **Caveats:** at most 294 pairs; the feature normalization cannot be checked; prices are from Yahoo.

## 6. Reading the results together

| Pattern | Favours |
|---|---|
| P7 positive | a global signal exists (against (1)) |
| P7 negative, P6 or P3 or P4 positive | (2) heterogeneity |
| Only P5 or year groups positive, or H5 within-group fit holds but transfer fails | (3) mismeasurement or time variation |
| All negative, and H6 detects realistic sizes | (1) no signal, bounded by the H6 size |
| All negative, and H6 detects only large sizes | inconclusive, (4) weak tools |

## 7. Output

* `results/narrative/heterogeneity/*.csv`: aggregates only, no per stock or per pair rows.
* `narrative/heterogeneity/REPORT.md`. Per test:
  * what was run;
  * the key number with its interval;
  * the verdict (favours heterogeneity, favours no signal, inconclusive);
  * the section "What this rules out, and what it leaves open".

  It includes everything that was run, also what did not work, and ends with one paragraph on which explanation the results favour, how strongly, and which single extra test would change that most.
* Code in `narrative/heterogeneity/`, with tests. Long runs are logged in `narrative/RUNS.md`.

## 8. Run time

About one CRSP pass for $y$ and the features, plus 19 null passes, plus the models. Estimated at 3 to 5 hours unattended, dominated by the null passes of H4 and H1.

## Changes after approval

* 2026-11-29: approved by you ("run the queued work"), as written. Frozen from here.
* 2026-11-29, before any run: section 4 says "12 on CRSP"; the tests define 9 primary endpoints on CRSP (P1 to P9). The 12 was an error in the text; no endpoint is added or removed, and Holm runs over the 9.
* 2026-11-29, before any run: H2 to H5 use both feature sets together (38 columns on CRSP); the design did not say which set, H1 already used both.
* 2026-11-29, before any run: in H6 the null reference for the detection rate is the distribution of each statistic over the simulations with $\delta = 0$ (a Monte Carlo test), not sign flip draws, which would multiply the run time by 20. Under the sign flip null the CRSP features of set (a) that depend on $|$residual$|$ (`resvol21`, `idio21`, the residual volatility) are unchanged by construction, as stated in section 4.
* 2026-11-29, before any run: the pair files carry no sector field (`pairs_index.csv` has none), so the pair groups in H2 are pair, year and cluster.
* 2026-11-29, before the H6 run (after one pipeline smoke test at a single strength, which showed the planted effect was too weak to calibrate anything): the planted contrast is a pure OU residual ($\phi = 0.8$) against a pure random walk, mixed with weight $\lambda = \text{clip}(0.5 + s_g \delta c, 0, 1)$, $\delta \in \{0, 0.25, 0.5, 1, 2, 4\}$. Even the strongest setting reaches a per group $R^2$ of about 0.025, not 0.05: that is the ceiling of this mechanism, and the size bound is stated against it. Synthetic markets are 10 years, 200 stocks. 20 simulations at $\delta = 0$ (the null reference), 10 at each other $\delta$, for run time.
* 2026-11-29, after the first pairs pass failed (before any pairs result): H4 skips a walk-forward year whose training set has fewer windows than the largest $k$ (1,000). This affects only the early years of the pair data (2010 had 778 training windows); CRSP is unaffected (its smallest training set is far larger).
