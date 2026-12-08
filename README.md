# Where does mean reversion in US equity residuals survive a null? OU, PCA residuals and ML judges

**TL;DR.** We tested whether US stock residuals mean-revert, and whether a machine learning layer on top of an Ornstein-Uhlenbeck (OU) model can tell when OU will be wrong. An OU fit finds reversion almost everywhere, but a null that keeps every move's size and removes its direction shows that most of it is estimation bias. What survives is small. OU ranks how far stretched spreads close better than the null (+0.059), the clearest reversion in the residuals is a one-day bounce, and networks on top learn nothing the null cannot explain, apart from a judge signal of +0.004 to +0.006 that is statistically detectable but economically negligible.

**In short.** Statistical arbitrage in the style of Avellaneda and Lee (2010) removes common factors from stock returns and bets that the residual spreads revert, with an Ornstein-Uhlenbeck (OU) model. We asked whether a machine learning layer on top of OU can tell how far OU is to be trusted. The residual has no ground truth, and on a synthetic market we show that what the residualization removes depends on the path the market took before, so OU's local fit needs a judge, a second model that predicts for each window how far OU's prediction of the next 10 days will miss. We built a point-in-time universe from CRSP, rolling PCA residuals and a null that keeps every move's size and removes its direction, and read every result as real minus null.

*Scope.* Daily CRSP data, 1999 to 2025, the largest 25% of US common stocks each day. Residuals from rolling PCA ($k = 18$). A test period from 2019, kept closed until the end. The years 1985 to 1998 were built only for one final check of the judge.

**The notebooks**

* **This page (5 minutes).** The question, how we tested it without a ground truth, and the answer.
* **[Methods](notebooks/01_methods.ipynb).** How the residuals are built and why $k = 18$, the null and how much reversion it can detect, and where we looked for stronger reversion without finding it.
* **[The effect of regime history](notebooks/01b_effect_of_regime_history.ipynb).** On a synthetic market, how the path before a window moves OU's fit on days that are identical in every history.
* **[Assessing OU with networks](notebooks/02_assessing_ou.ipynb).** A network that predicts closure against OU, and a judge that predicts OU's error, with a synthetic control and a paired test.
* **[Discussion](https://thiesweel.github.io/residual-reversion/discussion.html).** What the results do and do not show, competing explanations, what we learned, and what to test next.

## What we found

### 1. Noise looks like OU, so every result is read against a null

Fit OU to a 60-day window of a pure random walk and it looks mean reverting 77% of the time, because the fit estimates the level from the same days. So we compare every result with a null, the same residuals with a random sign on every daily move. It keeps the size of each move, and with it volatility clustering and fat tails, and removes the direction, and with it reversion.

![A simulated spread and its null: same volatility, no pull back](figures/null_example.png)

### 2. Against the null, little survives

As a forecast of the next moves, OU is about as good on the null as on real data. As a ranking of how far stretched spreads close over the next 10 days, it beats the null by +0.059 in the test period. A CNN ranks closure better than OU, but gains even more on the null, so what it adds is not reversion.

![Left: OU's forecast skill, real minus null, by window and horizon. Right: the closure ranking, real minus null, for OU and the CNN, and the CNN's gain over OU on real data and on the null](figures/hero.png)

### 3. The clearest survivor is a one-day bounce

Real residual moves are partly undone the next day, by about 2% on average (lag one autocorrelation −0.020), with a step down after 1999 to 2006 and flat since. Reversal of individual stocks over a week or a month is well documented (Lehmann 1990; Jegadeesh 1990). Ours is shorter, one day, and measured on residuals rather than on returns. OU on windows of 60 to 160 days is built for slow reversion to a level, so it cannot forecast with this bounce. Most of it is not the bid-ask bounce in closing prices. Measured from bid-ask midpoints on the same days, lag 1 moves from −0.018 to −0.014, the bid-ask part is about a quarter before 2015 and almost nothing after, and since 2007 what remains is a one-day reversal of about −0.009.

![Left: autocorrelation of daily residual moves at lags 1 to 5, from closing prices and from midquotes. Right: the lag one autocorrelation by period, from both](figures/bounce.png)

### 4. The residualization shapes the answer

The PCA on a day looks back 252 days, so what it removes depends on the path the market took. On a synthetic market, identical days give a different OU fit depending on the history before them, and the PCA adds a slow drift that makes the test lean against reversion. The residualization shapes the results more than any model on top.

![Left: one synthetic stock's fitted phi after 40 histories, on identical days. Right: how far a stock's fit moves between histories, fading as the blocks leave the PCA windows](figures/regime_history.png)

### 5. A judge on top learns almost nothing the null cannot explain

A judge is a network that predicts for each window how far OU's closure prediction will miss. CNN, TCN, GRU, transformer and boosting judges rank OU's error about as well on the null as on real data. One paired test found the judge trained on real data slightly better than the one trained on the null, by +0.004 to +0.006 in three data sets the search never touched. That is statistically detectable but economically negligible, and it does not help pick OU's windows.

![Left: real minus null for each judge, on the synthetic control and on real data. Right: the paired test on unseen stocks and unseen years](figures/judge.png)

## Discussion

The [discussion](https://thiesweel.github.io/residual-reversion/discussion.html) says what the results do and do not show. In short, the tests could see an effect of moderate size in our synthetic markets, so our reading is a weak signal, though that is an interpretation. One caveat cuts the other way. After the PCA the forecast skill test leans against reversion, more so for longer fit windows, so on real data it may be partly blind. Real minus null shows directional structure, which is consistent with reversion but does not prove it, since the null also removes momentum, skew, the leverage effect and same-day sign alignment across stocks. The residualization shapes the results more than any judge does, so the research plan starts there. It tests candidate residualizations for false alarms, power and stability, then checks the null with a date-shared flip and a null that keeps the conditional asymmetry of the signs.

## How we got there

Each step below opens with a click.

<details markdown="1">
<summary><strong>1. Where the question comes from</strong></summary>

Can a neural network tell, from a window of a spread (a stock's residual returns added up over time), when OU can be trusted? That was my master's thesis proposal from May 2026, accepted by the Time Series Intelligence group at the Pattern Recognition Lab, FAU. I continued it as an independent project.

The universe is, each day, the largest 25% of US common stocks by market value at the previous close, about 1,000 stocks. Stocks that later fail stay in, so no result is flattered by survivors.

![The universe: how many stocks qualify each day, and how many former members left the data each year](figures/universe.png)

</details>

<details markdown="1">
<summary><strong>2. Why OU cannot simply be trusted</strong></summary>

The plan is a chain from returns to an ML layer on top of OU, and every link is a choice.

![The plan as a chain: daily returns, residuals, spread, OU fit, signal, and an ML layer on top](figures/plan.png)

The first choice is what counts as common to all stocks. Standard counting rules disagree. Rules that count only factors moving nearly all stocks give 1 to 4, and the noise edge of random matrix theory, which also counts industry and style factors, gives 18. Reasonable choices also disagree on which stocks revert fastest (rank correlation 0.75).

![One simulated stock under three choices of k gives three spreads; five counting rules disagree on k](figures/residuals.png)

We estimate the factors by principal component analysis (PCA) over the past 252 days, in two stages so that stocks can enter and leave the universe, and keep $k = 18$ factors, close to the 15 eigenportfolios of Avellaneda and Lee. No rule finds the right $k$, and the results do not hang on it. OU's forecast skill is never above the null with $k$ = 6, 18 or 50, or with the market alone.

The residual also depends on the market's path. The PCA on a day looks back 252 days, so what it removes depends on what came before, and in which order. On a synthetic market we let histories start with random blocks of calm, stress and rotation, then continue with days that are identical in every history. On those identical days a stock's fitted $\hat\phi$ still differs between histories, by about a quarter of the fit's own noise, and the difference fades only when the blocks have left every PCA window. The average over stocks hides it. In real data there is only one path, a single random realization, so a fitted half life is partly a product of that realization.


**Verdict.** No choice is right, and OU's fit moves with a path it cannot see. So we fix $k = 18$, judge OU against a null, and need a judge on top of it.

</details>

<details markdown="1">
<summary><strong>3. How we tested without a ground truth</strong></summary>

We run the same pipeline on the real residuals and on the null, the same residuals with a random sign on every daily move. The null keeps the size of every move, and with it volatility clustering and fat tails, and removes the direction, and with it reversion.


Whatever a model finds in the null is not reversion, so only real minus null counts. To check the test's strength, we planted reversion of known strength in simulated markets. The test finds it 80% of the time once a fifth of the stocks have an OU share (the part of the residual that reverts) of 0.3, or 0.5 after our PCA step.

![How often the test finds planted reversion, by its strength](figures/power.png)

**Verdict.** Real minus null measures what the null cannot explain, which is reversion together with anything else that lives in the signs of the moves, such as momentum, skew and the leverage effect. Weaker reversion, or reversion only in stressed periods, could hide.

</details>

<details markdown="1">
<summary><strong>4. Does OU find real reversion?</strong></summary>

As a forecast of the next moves, OU barely differs from the null. Real minus null in forecast skill stays between −0.003 and +0.008 up to 60-day windows, and falls to −0.051 at 252 days (figure 2 above, left).

As a prediction of how much a stretched spread closes over the next 10 days, it does better, 0.292 against 0.234 on the null in the test period (figure 2 above, right), on windows screened the same way. The difference, +0.059 (90% interval +0.021 to +0.094), is what the null cannot explain. Intervals are 90%. For the closure gap they come from 2,000 resamples of test months, and for the judge's paired test from 1,000 resamples of whole stocks. In figure 2 the bars on the left are the spread of the 19 null draws, and in figure 5 the synthetic controls use a t-interval over five folds of stocks and the real-data rows resamples of months. On other stocks before 2019 it was only +0.013.


**Verdict.** Plain OU finds a small effect that the null cannot explain.

</details>

<details markdown="1">
<summary><strong>5. Can a network predict closure better than OU?</strong></summary>

We trained a CNN and a TCN to predict how much of a stretched spread closes over the next 10 days, from 126-day windows of the spread, its daily moves and market volatility, against OU's own prediction,

$$y = \frac{|\tilde Y_M| - \frac{1}{H}\sum_{k=1}^{H}|\tilde Y_{M+k}|}{\sigma_{\text{pre}}}, \qquad \hat c = \frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(1 - \frac{1}{H}\sum_{k=1}^{H}\hat\phi^{k}\right),$$

with $|\tilde Y_M|$ the gap at the end of the fit days, $\sigma_{\text{pre}}$ the stock's daily residual volatility over the year before the window, and $\hat\phi$ the share of a gap that OU expects to remain after one day.

A rule fixed before the test run picked one setup on the development data, a CNN on windows that pass Avellaneda and Lee's filter. On the test period it beat OU by +0.021 on real data but by +0.044 on the null, so it fails the rule. About half of its edge ranks dates rather than stocks, on real data and on the null alike.

**Verdict.** A network beats OU's prediction, but what it adds is not reversion.

</details>

<details markdown="1">
<summary><strong>6. Can a layer above OU judge the fit?</strong></summary>

A judge does not compete with OU. It predicts OU's error on a window, $|y - \hat c|$, the gap between the realised and the predicted closure of section 5, both measured in units of $\sigma_{\text{pre}}$, the standard deviation of the stock's daily residual over the 252 days before the window. It reads the spread and signals from outside the model (volatility, liquidity), from the residualization (how the factor structure moved) and from OU's own fit.

* **The standard test finds nothing.** CNN, TCN, GRU, transformer and boosting judges rank OU's error about as well on the null as on real data.
* **The judges work.** On a synthetic market where OU's accuracy switches and market volatility shows it, they pass. On real data OU's accuracy barely changes beyond noise, so there is little to judge.
* **What the judge reads.** Most of the CNN judge's output follows OU's own bet, its predicted closure, the gap and $\hat\phi$, on real data and on the null alike ([notebook 2](notebooks/02_assessing_ou.ipynb), section 7).
* **A paired test finds a small real signal.** Scored on the same windows, the CNN trained on real data ranks OU's error better than the CNN trained on the null. It held at +0.006 (+0.003 to +0.010) on 192 stocks no model had seen, +0.005 (+0.004 to +0.006) on 124,782 windows of 2,505 stocks from 1985 to 1998, and +0.004 (+0.003 to +0.006) on 61,440 windows of 1,020 stocks from 2019 to 2025. Neither set of years had been built before. Only the judge with the base inputs held.


**Verdict.** A judge above OU learns a small, real part of when OU will be wrong, statistically detectable but economically negligible. It does not help pick OU's windows. From 2019 to 2025, OU's skill on the half each judge rates best is 0.313 with the real judge and 0.311 with the null judge, against 0.267 on all windows.

</details>

## What we do not claim

We do not claim that this reversion can be traded after costs, nor that short bursts of reversion are absent, since after PCA our test would mostly miss them. The judge's real signal is statistically detectable but economically negligible, was found in a logged search of 14 tries, confirmed on three data sets the search never touched, and holds for one network only. The plan was to distil a working judge into something interpretable, but its signal was too small to make that worthwhile.

**Limitations.** Daily data, one family of factor models, synthetic markets for the regime history, and development and test sets that differ in stocks, not only years.

## Where to look

* The notebooks [Methods](notebooks/01_methods.ipynb), [The effect of regime history](notebooks/01b_effect_of_regime_history.ipynb) and [Assessing OU with networks](notebooks/02_assessing_ou.ipynb).
* [`residual_reversion/universe.py`](residual_reversion/universe.py), the point-in-time universe, rebuilt every day from the previous close, delisted stocks included.
* [`residual_reversion/factor_residuals.py`](residual_reversion/factor_residuals.py), the rolling PCA residuals for a changing universe.
* [`narrative/power_check.py`](narrative/power_check.py), the null test and its power on simulated markets with planted reversion.
* [`tests/`](tests/) and the `test_*.py` files next to the scripts, unit tests, and [`tests/test_readme_public_numbers.py`](tests/test_readme_public_numbers.py), which checks the numbers on this page against their results files.
* Earlier work, including a regime-switching HMM on pair spreads that added nothing beyond fat tails, is in [`archive/`](archive/).

## How it was built

Most of the code was written with Claude Code, in sessions I directed. The research questions, the designs, the decision rules fixed before each run, and the checks of every result are mine.

**Reproducing.** Install with `pip install -e .` and run the tests with `pytest tests narrative environment`. The notebooks read the aggregate files in `results/` and are edited by hand. The notebook on the effect of regime history reads the files that `narrative/regime_history/run_paths.py` makes. The figures are drawn by `narrative/make_universe_figure.py` (from CRSP), `narrative/make_regime_history_figure.py`, and the functions `hero`, `plan`, `residuals`, `null_example`, `power`, `bounce` and `judge` in `narrative/showcase.py`, each with a save path. Rerunning the CRSP work needs a Wharton Research Data Services (WRDS) subscription (`scripts/wrds_download.py`).

## Data and licence

Wharton Research Data Services (WRDS) was used in preparing this project. This service and the data available thereon constitute valuable intellectual property and trade secrets of WRDS and/or its third-party suppliers. Data source: CRSP®, Center for Research in Security Prices, University of Chicago Booth School of Business. No CRSP data is included in this repository; the CRSP-based results can be reproduced only with a WRDS subscription.

Fama-French factors and portfolios come from the Kenneth R. French Data Library, pair prices and the VIX (`data/public/vix_daily.csv`) from Yahoo Finance.

Code is under the MIT licence (`LICENSE`). The previous README (26 November 2026) is kept as `archive/market_level/docs/README_v0.md`.
