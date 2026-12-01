# When can we expect mean reversion in US equity residual spreads, and can machine learning tell in advance?

**TL;DR.** On daily data, per stock OU forecasts on US large cap residuals, a CNN filter and a regime switching model on stock pairs all found nothing beyond a surrogate null with the reversion removed. The tests were shown to have power, so the "nothing" has a size: a constant OU share of about 0.3 to 0.5 in a fifth of stocks would have been found. The most probable explanation is that the reversion that does exist is the short, shared, market level reversal that Nagel (2012) explains as pay for providing liquidity, not a per stock property of a spread. Every apparent success on the way dissolved under a stricter test.

![The CNN trained on the out-of-sample target: rank correlation with the gain after the window, real data against the sign flip null](results/narrative/evidence/E1_oos.png)

*A CNN trained to predict whether an OU forecast beats a random walk over the next 20 days ranks that outcome better on surrogate series with the reversion removed (orange) than on real ones (blue). Fama-French portfolios and FF5 residual stocks, test windows 2020 to 2026; bars are 90% intervals over months.*

residualization methods?? not present. 
## The route

**Pairs and cointegration** (Yahoo prices, 2006 to 2024). Cointegration rarely held: 45 of 295 candidate pairs pass a full sample screen, and in rolling two year windows it held at most 25% of the time. An ML layer on 16 pairs reached an AUC of 0.65 for the next day's spread direction, but 78% of that target was the drift of the rolling hedge ratio, and "tomorrow moves like today" scored 0.67. [E7](notebooks/evidence/E7_route.ipynb)

**The CNN filter, the backbone**, in three increasingly strict tests (381 Fama-French portfolios and 116 FF5 residual stocks, 126 day windows, test period 2020 onward). [E1](notebooks/evidence/E1_cnn_filter.ipynb)
1. *In the window:* AUC 0.987 (a logistic baseline 0.916), but the label is an exact function of the window the network sees.
2. *Beyond the window:* a better in-window score goes with a worse OU forecast over the next 21 days (from −0.076 in the lowest to −0.174 in the highest score decile), as on the null.
3. *Trained on the out-of-sample target* (days 1 to 106 in, OU against random walk on days 107 to 126 out): rank correlation 0.216 on real data, 0.363 on the null. About a third of the real result is in-window trend strength; with it removed, 0.136 against 0.293, still below the null.

**CRSP residuals** (daily, the point in time top 25% of US common stocks by market cap, delisted stocks included, 1999 to 2025):
* No rule picks the residualization: the counting rules' median $k$ ranges from 1 to 18, and defensible methods rank stocks by OU speed with a median rank correlation of only 0.75. [E3](notebooks/evidence/E3_residualization.ipynb)
* Detrending mostly adds bias here: CRSP residual windows trend no more than noise (3.5% beyond the null's 95th percentile, 5% expected), while on synthetic data a fitted trend biases $\phi$ (−0.12 against −0.07 without, true $\phi = 0.9$) and makes 97% of random walks look mean reverting (77% without). [E4](notebooks/evidence/E4_detrending.ipynb)
* Per stock OU forecasts do not beat the null at any window or horizon tried, and fall behind at long windows (skill gap −0.051 at 252 days and 21 days ahead); gating on a stationarity test does not help (−0.329 real, −0.314 null). [E2](notebooks/evidence/E2_ou_against_null.ipynb)
* No subgroups or operating conditions with hidden reversion: 0 of 9 pre-registered heterogeneity endpoints after Holm, and the operating conditions' gain on real data (0.78%) lies within the null's interval (−0.18% to 0.86%). [E5](notebooks/evidence/E5_operating_conditions.ipynb), [E6](notebooks/evidence/E6_heterogeneity.ipynb)

**The regime model** (a 3 state level HMM, Yahoo pairs). On 42 pairs chosen without look-ahead (screened on 2006 to 2014, tested from 2017 to the end of 2024, hedge ratio fitted on 2006 to 2014), the HMM has a better predictive density than a Gaussian single regime model in 52% of pairs, but is never better than a single regime Student t model (0%, interval up to 6%): heavy tails, not regimes. The fits were weakly estimated (one restart, EM often stopping before convergence, some states unused); see the [procedure notebook](notebooks/hmm_procedure/hmm_procedure.ipynb). <!-- check -->

## Why the "nothing" can be trusted

* **The pipeline finds planted signal** ([E0](notebooks/evidence/E0_synthetic_validation.ipynb), synthetic markets): the PCA residual correlates 0.91 with the true one, and about 87% of a planted reversion survives residualization.
* **The nulls are surrogate data**: every daily move gets a random sign, which keeps volatility clustering and fat tails and removes only the direction.
* **Detection limits**: at CRSP size a constant OU share of about 0.3 in a fifth of stocks is detected 80% of the time on the true residual, about 0.5 through the PCA pipeline; reversion that switches on and off is detected only 10% of the time even at 0.6. A group effect with a per group $R^2$ of 0.024 is detected 80% of the time.
* **Design notes and decision rules were written before the runs** (`narrative/heterogeneity/DESIGN.md`, `narrative/route/HMM_DESIGN.md`, `narrative/cnn_oos/DESIGN.md`).

## The most probable explanation

*A hypothesis, not a finding of this project.* Nagel (2012) explains short term reversal returns as compensation for providing liquidity: a shared, market level, time varying effect lasting days, not a stable per stock property of a spread. That fits what I found. An earlier market level check, not audited to the standard of the evidence notebooks, is consistent with it: a 5 day reversal portfolio on the PCA residuals earned about 11% a year before costs in 2000 to 2007 and about 4% from 2013 (3.9% in 2013 to 2019, 3.6% in 2020 to 2025); after 5 basis points per trade, about +5% in 2000 to 2007 and about −3% from 2013 (`results/reversal_summary.csv`; daily, the same CRSP universe). <!-- check -->

## Open questions

* Why the CNN finds the null easier. Hypothesis: the sign flip removes drift and short lag autocorrelation; test it with the drift preserving null and a block sign flip.
* A properly estimated HMM (several restarts, EM to convergence).

**What would reopen it:** structural spreads (share classes, an ETF against its basket) at intraday frequency, where the spread's definition is fixed by construction.

**Limitations:** daily data; US large caps; a linear OU model; the market level check is unaudited; the pair work uses Yahoo prices on hand chosen tickers.

## Reading order

Main path:
* [E0](notebooks/evidence/E0_synthetic_validation.ipynb): the pipeline on synthetic data, recovery and power.
* [E1](notebooks/evidence/E1_cnn_filter.ipynb): the CNN filter, in the window, beyond it, and trained on the out-of-sample target.
* [E2](notebooks/evidence/E2_ou_against_null.ipynb): per stock OU forecasts against the null on CRSP.
* [E3](notebooks/evidence/E3_residualization.ipynb): no right residualization.
* [E4](notebooks/evidence/E4_detrending.ipynb): detrending, needed for the PoC data, not for CRSP residuals.
* [E5](notebooks/evidence/E5_operating_conditions.ipynb): operating conditions as a warning.
* [E6](notebooks/evidence/E6_heterogeneity.ipynb): heterogeneity, pre-registered.
* [E7](notebooks/evidence/E7_route.ipynb): cointegration, the pairs ML layer and the regime model.

Procedure notebooks (every setting from one config, editable):
* [cnn_procedure](notebooks/cnn_procedure/cnn_procedure.ipynb): the CNN experiment step by step, with a quick retrain.
* [hmm_procedure](notebooks/hmm_procedure/hmm_procedure.ipynb): the HMM step by step on one pair, with checks of the fits.

`notebooks/methods/` and `notebooks/story/` are earlier work, not on the main path. The full write-ups are in `narrative/` (start with `narrative/STOP_REPORT_2.md`).

## Reproducing

* **Without CRSP:** E0 (synthetic, `python narrative/e0_synthetic.py`); the CNN work given the Fama-French portfolio files and the PoC code (`narrative/cnn_oos/`: `build.py`, `train.py`, `report.py`, `analysis.py`, each with `--config`); the pair and HMM work given a Yahoo price database (`python narrative/route/run_hmm_config.py --config narrative/route/hmm_config.yaml`). The Yahoo prices are not included.
* **With a WRDS subscription:** download CRSP with `scripts/wrds_download.py`, then the CRSP pipeline (`residual_reversion/`) and the CRSP checks in `narrative/`.
* **Notebooks:** `python narrative/make_evidence_notebooks.py` rebuilds E0 to E7 from the results files.
* **Tests:** `pip install -e .` then `pytest tests narrative environment`.

## Data and licence

Wharton Research Data Services (WRDS) was used in preparing this project. This service and the data available thereon constitute valuable intellectual property and trade secrets of WRDS and/or its third-party suppliers. Data source: CRSP®, Center for Research in Security Prices, University of Chicago Booth School of Business. No CRSP data is included in this repository; the CRSP-based results can be reproduced only with a WRDS subscription.

Fama-French factors and portfolios: Kenneth R. French Data Library. Pair prices: Yahoo Finance.

Nagel, S. (2012), "Evaporating Liquidity", *Review of Financial Studies* 25(7), 2005 to 2039.

Code: MIT licence (`LICENSE`). The previous README (26 November 2026) is kept as `docs/README_v0.**md**