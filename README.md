# Where does mean reversion in US equity residuals survive a null? OU, PCA residuals and ML judges

## Summary

**The research question.** Statistical arbitrage removes common factors from stock returns, fits an Ornstein-Uhlenbeck (OU) model to what is left, and trades the residuals whose fit suggests fast reversion (Avellaneda and Lee 2010). We asked how much of that apparent reversion is real, and whether a neural network on top of OU can tell when OU will be wrong.

**Why that is hard.** Fitting OU with an intercept on a window of $T$ days means fitting an AR(1) and reading reversion off $\hat\phi < 1$,

$$Y_t = c + \phi\, Y_{t-1} + \varepsilon_t .$$

On a random walk ($\phi = 1$) the least squares estimate is biased below one. Dickey and Fuller (1979) derived the distribution of $T(\hat\phi - 1)$, and with an intercept its mean is about $-5.4$ whatever $T$, so

$$\hat\phi \approx 1 - \frac{5.4}{T}, \qquad T = 60: \quad \hat\phi \approx 0.91, \ \text{a half life of about 7 days}.$$

In our simulation of 20,000 random walks of 60 days, a plain fit calls 77% of them mean reverting, with $0 < \hat\phi < 1$ and a mean reversion time $-1/\ln\hat\phi$ under 30 days, Avellaneda and Lee's filter ([Methods, The trend](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#the-trend)).

The Dickey-Fuller test allows for this bias by moving its bar, and on short windows the bar is so low that slow reversion rarely clears it. On 60 days it rejects a unit root only when $T(\hat\phi - 1) < -13.1$, that is when $\hat\phi < 0.78$. It finds a spread with a one-week half life ($\phi = 0.9$) about 1 time in 5, and one with a two-week half life ($\phi = 0.95$) about 1 time in 10. Longer windows help, to 57% and 83% for $\phi = 0.9$ at 116 and 160 days. Failing the test says little ([df_power.csv](results/narrative/df_power.csv), from `narrative/df_power.py`).

So we judge every result against a null. Each daily residual move gets a random sign, which keeps the size of every move, with its fat tails and volatility clusters, and removes its direction. The null's spreads are random walks with the same bias as the real ones, so the bias cancels in real minus null ([Methods, section 2](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#2-how-we-test-without-a-ground-truth); [Discussion, What the null can and cannot show](https://thiesweel.github.io/residual-reversion/discussion.html#what-the-null-can-and-cannot-show)).

The null also shows that filtering by the test backfires. It passes 6.9% of null windows instead of 5%, since its critical values do not fit fat tailed, clustered noise. On the windows that pass, OU forecasts worse than on all windows whose fit looks reverting. The filter keeps truly reverting windows too, but also the windows where noise faked reversion hardest, and on our data those dominate. Real stays below the null in 3 of 4 periods ([Methods, section 4](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#4-looking-for-reversion-under-specific-conditions); [Discussion, Why filtering windows does not help](https://thiesweel.github.io/residual-reversion/discussion.html#why-filtering-windows-does-not-help)).

A longer window shrinks the bias, since it is about $-5.4/T$ in $\hat\phi$, but it lets in more of the bias the rolling PCA adds to the residuals ([Methods, section 3](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#3-what-the-test-can-see); see the last finding). No single fit, test or window length settles it.

**How we tested it.**

* **Data without survivors.** Daily CRSP data, 1999 to 2025, the largest 25% of US common stocks each day (about 1,000), delisted stocks included. Residuals come from a rolling PCA with 18 factors ([Methods, The residual](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#the-residual) and [How many factors](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#how-many-factors)).
* **The null for every result.** The sign flip above, applied after the PCA and run through the same pipeline as the real residuals. Only real minus null counts.
* **Power checks.** On synthetic markets with planted reversion of known strength, the test finds steady reversion of moderate size, and misses weak reversion or reversion only in stressed periods ([Methods, section 3](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#3-what-the-test-can-see)).
* **No peeking.** Decision rules were fixed before each run, the test period from 2019 stayed closed until the end, and every try in the network search was logged before it ran.
* **A lesson from the first model.** Our first CNN scored an AUC of 0.987 because its label was a function of its own input. Since then every target is scored out of sample and against the null ([Notebook 2, section 3](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#3-a-network-beats-ous-prediction-on-the-null-too); [Discussion, How the research changed](https://thiesweel.github.io/residual-reversion/discussion.html#how-the-research-changed)).

**What we found.**

* **Most apparent reversion is estimation bias.** It shows up just as strongly on the null ([Methods, sections 3 and 4](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#3-what-the-test-can-see)).
* **A small real effect survives.** OU ranks how far stretched spreads close better than the null, by +0.059 in the test period (90% interval +0.021 to +0.094), though by only +0.013 on the development data ([Notebook 2, section 2](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#2-ous-prediction-beats-the-null-on-screened-windows)).
* **The clearest reversion is a one-day bounce** (lag one autocorrelation −0.020). Measured from bid-ask midpoints, about a fifth of it is bid-ask bounce, and almost none since 2015. It is too fast for OU fitted on 60 to 160 days ([Notebook 2, section 9](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#9-what-the-signal-is-and-what-it-is-not); [Discussion, The short bounce](https://thiesweel.github.io/residual-reversion/discussion.html#the-short-bounce-in-real-residuals)).
* **Networks learn almost nothing the null cannot explain.** A CNN beats OU's prediction, but by more on the null ([Notebook 2, section 3](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#3-a-network-beats-ous-prediction-on-the-null-too)). Judges, networks that predict how far OU's prediction will miss on each window (CNN, TCN, GRU, transformer, boosting), do about as well on the null ([Notebook 2, sections 5](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#5-no-judge-beats-the-null) and [6](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#6-the-judges-work-but-real-data-give-them-little)). One paired test kept an edge of +0.004 to +0.006 on 192 unseen stocks and in two periods never built before (1985 to 1998, 2019 to 2025; [Notebook 2, section 8](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#8-a-sharper-test)). It is statistically detectable but economically negligible, and it was try 12 of 14 ([Discussion, Limits](https://thiesweel.github.io/residual-reversion/discussion.html#limits)).
* **The residualization shapes the results.** In synthetic markets with nothing to find, the rolling PCA makes OU look worse than the null (z of $-1.18$, $-3.39$ and $-4.57$ at 60, 116 and 160 days; [Methods, section 3](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#3-what-the-test-can-see)), so the residualization itself adds a bias that OU misreads, larger over longer windows and most likely from re-estimating the loadings every day, and the same day gets a different OU fit depending on the market's path before it ([The effect of regime history](https://thiesweel.github.io/residual-reversion/notebooks/01b_effect_of_regime_history.html#5-what-this-means)).

**What it means.**

* **A weak signal, or a test that cannot see it?** In synthetic markets the tests find steady reversion from an OU share of about 0.5 after the PCA, so its absence on real data is evidence against it. They miss weaker reversion, and reversion only in stressed periods is never found after the PCA, so such reversion could exist unseen. Our reading is a weak signal, but that is our interpretation, not something the tests establish ([Discussion](https://thiesweel.github.io/residual-reversion/discussion.html#weak-signal-or-a-test-that-cannot-see-it)).
* **Competing explanations.** The closure result and the paired test could come from reversion, but also from asymmetry between up and down moves, daily moves shared across stocks, momentum, or the PCA's own artifacts, since the sign flip removes all of these. Each has a test that would separate it, a flip shared by all stocks on a date, a null that keeps the asymmetry, and the PCA rerun on flipped returns ([Discussion](https://thiesweel.github.io/residual-reversion/discussion.html#competing-explanations)).
* **Economic relevance.** On the half of the windows each judge rates best, OU's skill is 0.313 with the judge trained on real data and 0.311 with the one trained on the null. We have not run a trade after costs, and we do not claim any of this can be traded ([Discussion](https://thiesweel.github.io/residual-reversion/discussion.html#economic-relevance)).
* **What we would test next.** The residualization first. Each candidate (a longer or exponentially weighted PCA, sector factors, loadings that follow a Kalman filter, a graph-based factor model) is checked for false alarms on markets with nothing to find, for how much planted reversion it keeps, and for how much its residuals depend on the market's path. Then better nulls, and only then a trade ([Discussion](https://thiesweel.github.io/residual-reversion/discussion.html#what-we-would-test-next)).

**The notebooks**

* **This page (5 minutes).** The question, how we tested it without a ground truth, and the answer.
* **[Methods](notebooks/01_methods.ipynb).** How the residuals are built and why $k = 18$, the null and how much reversion it can detect, and where we looked for stronger reversion without finding it.
* **[The effect of regime history](notebooks/01b_effect_of_regime_history.ipynb).** On a synthetic market, how the path before a window moves OU's fit on days that are identical in every history.
* **[Assessing OU with networks](notebooks/02_assessing_ou.ipynb).** A network that predicts closure against OU, and a judge that predicts OU's error, with a synthetic control and a paired test.
* **[Discussion](https://thiesweel.github.io/residual-reversion/discussion.html).** What the results do and do not show, competing explanations, what we learned, and what to test next.

## The findings in five figures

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
