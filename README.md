# Mean reversion in US equity residuals: is it there, and can a neural network time it?

**TL;DR.** Plain OU captures a small but real reversion in US equity residuals. Its forecast of how far a stretched residual spread closes ranks windows better on real data than on a sign-flip null: by +0.059 in rank correlation on the test period from 2019 (90% interval +0.021 to +0.094), against +0.013 on the development data to 2018. CNNs and TCNs add nothing reliable on top. Their extra signal over OU is as large on the sign-flip null as on real data, and the network picked on development data failed the pre-registered rule on the test period.

![Test period: rank correlation with the closure target for the picked CNN and the OU closure baseline, real CRSP data against the sign-flip null](results/narrative/evidence/E1_cnn_tcn_test.png)

*Test period (windows from 2019, 110 test stocks). Black: real CRSP residual spreads; orange: the same series with every daily move given a random sign. OU (closure baseline) separates real from null; the CNN's margin over OU is larger on the null. Bars are 90% intervals over months.*

## What was tested

* **Data.** CRSP daily, a point-in-time universe: the top 25% of US common stocks by market cap at the previous close, delisted stocks included, 1999 to 2025. Splits by time only: development to 2018, test from 2019.
* **Residuals.** Two stage rolling PCA that handles stocks entering and leaving, with $k = 18$ factors (the Marchenko Pastur edge). Residuals are cumulated into a spread per stock.
* **The null, and its power.** Every daily residual move gets a random sign: volatility clustering and fat tails stay, the direction (and with it any reversion) goes. On synthetic markets of CRSP size, a constant OU share of about 0.3 in a fifth of stocks is detected 80% of the time on the true residual, and about 0.5 through the PCA pipeline. As a forecaster of the spread's level, per stock OU does not beat this null (skill gap −0.051 at 252 day windows, 21 days ahead); as a ranker of how much a stretched spread closes, it does (above).
* **CNN and TCN.** Input: 126 days of a residual spread, its daily moves and market volatility. Target: how much the gap closes over the next $H = 10$ days, against the OU closure baseline
$$y = \frac{|\tilde Y_M| - \frac{1}{H}\sum_{k=1}^{H}|\tilde Y_{M+k}|}{\sigma_{\text{pre}}}, \qquad \hat y_{\text{OU}} = \frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(1 - \frac{1}{H}\sum_{k=1}^{H}\hat\phi^{k}\right).$$
A search over window length, horizon, screens and inputs, 5 fold cross validation grouped by stock, for a CNN and a TCN of equal size. Pick rule, fixed before the test run: the gap over OU is larger on real data than on the null, and real minus null is above 0. The pick, a CNN with the Avellaneda Lee screen, beat OU by +0.038 on real data and +0.033 on the null (the TCN with the same setup: +0.032 and +0.030). On the test period it beat OU by +0.021 on real data and +0.044 on the null, and once trend strength is controlled for its real minus null is +0.033 (−0.004 to +0.069): **it does not count**.
* **HMM.** A regime model on 30 CRSP residual spreads has a better predictive density than a Gaussian single regime model in 20 of 30 stocks, and than a Student t single regime model in 0 of 30. On 42 stock pairs (Yahoo prices): 52% and 0% (interval up to 6%). Heavy tails, not regimes.

## Three checks on the CNN pick (development data)

* **Part of the edge is a one-day bounce.** With the first day after the window left out of the target, real minus null falls from +0.015 to +0.009 (−0.002 to +0.019), for the CNN and for OU alike.
* **Half of the CNN's extra over OU comes from ranking dates.** With the target demeaned by date, the CNN's gap over OU halves (+0.037 to +0.017), on real and null alike; real minus null is unchanged (+0.016).
* **The real and null models attribute to the same part of the window.** Their integrated gradients profiles over lags correlate 0.96; the last 5 days carry 42% of the attribution on real data and 38% on the null.

## Where to look

* [`residual_reversion/universe.py`](residual_reversion/universe.py): the point-in-time universe, rebuilt every day from the previous close, delisted stocks included.
* [`residual_reversion/factor_residuals.py`](residual_reversion/factor_residuals.py): the rolling PCA residuals for a changing universe.
* [`narrative/power_check.py`](narrative/power_check.py): the sign-flip null test and its power on synthetic markets with planted reversion.
* [`tests/`](tests/) and the `test_*.py` files next to the scripts: unit tests, and [`tests/test_readme_public_numbers.py`](tests/test_readme_public_numbers.py), which checks every number in this README against its results file.

Notebooks:
* [cnn_tcn_procedure](notebooks/cnn_crsp/cnn_tcn_procedure.ipynb): the CNN and TCN study, from the target to the test period and the three checks.
* Evidence, one question each: [E0](notebooks/evidence/E0_synthetic_validation.ipynb) recovery and power on synthetic data, [E1](notebooks/evidence/E1_cnn_filter.ipynb) the first CNN (Fama-French portfolios), [E2](notebooks/evidence/E2_ou_against_null.ipynb) OU against the null on CRSP, [E3](notebooks/evidence/E3_residualization.ipynb) residualization, [E4](notebooks/evidence/E4_detrending.ipynb) detrending, [E5](notebooks/evidence/E5_operating_conditions.ipynb) operating conditions, [E6](notebooks/evidence/E6_heterogeneity.ipynb) heterogeneity, [E7](notebooks/evidence/E7_route.ipynb) cointegration and the regime model.
* Procedures: [cnn_procedure](notebooks/cnn_procedure/cnn_procedure.ipynb) (the first CNN step by step) and [hmm_procedure](notebooks/hmm_procedure/hmm_procedure.ipynb) (the HMM on one pair).

Design notes with their decision rules were written before each run: [`narrative/cnn_crsp/DESIGN.md`](narrative/cnn_crsp/DESIGN.md), [`narrative/route/HMM_DESIGN.md`](narrative/route/HMM_DESIGN.md), [`narrative/heterogeneity/DESIGN.md`](narrative/heterogeneity/DESIGN.md).

## How it was built

The research questions, designs and decision rules are mine; much of the code was written with Claude Code in sessions I directed, and I checked every result.

**Reproducing.** Tests: `pip install -e .` then `pytest tests narrative environment`. The notebooks read only the aggregate files in `results/`. Rerunning the CRSP work needs a WRDS subscription (`scripts/wrds_download.py`); E0 runs on synthetic data (`python narrative/e0_synthetic.py`).

## Data and licence

Wharton Research Data Services (WRDS) was used in preparing this project. This service and the data available thereon constitute valuable intellectual property and trade secrets of WRDS and/or its third-party suppliers. Data source: CRSP®, Center for Research in Security Prices, University of Chicago Booth School of Business. No CRSP data is included in this repository; the CRSP-based results can be reproduced only with a WRDS subscription.

Fama-French factors and portfolios: Kenneth R. French Data Library. Pair prices: Yahoo Finance.

Code: MIT licence (`LICENSE`). The previous README (26 November 2026) is kept as `archive/market_level/docs/README_v0.md`.
