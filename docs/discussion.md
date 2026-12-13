# Discussion

## What the results tell us

Three results, with three levels of confidence.

* **OU's closure prediction does slightly better than the null, within noise.** On the test period (other stocks, from 2019) it ranks real spreads better than the null by +0.059, the closure edge, but on the development data (2000 to 2018, the stocks used to build the setup) only by +0.013. On the test period its 90% interval is +0.021 to +0.094 when months are resampled and +0.015 to +0.098 when stocks are, but −0.010 to +0.121 when both are, so it is not distinguishable from 0 once stocks and months are both resampled (`narrative/closure_stock_interval.py`). Requiring the stock to stay in the universe only through the fit days, not also through the scored days, changes the closure edge by less than 0.001 on both samples (`narrative/eligibility_window_check.py`). Something in the signs of real residual moves may help OU, and it is small.
* **Closure networks add nothing beyond the null.** The closure networks, a CNN and a TCN, rank closure better than OU, but by as much or more on the null, which removes all sign structure. What they learn is how big OU's bet is and in which market states gaps close more overall, not reversion.
* **A judge of OU's error learns a little from real data.** A judge is a model that reads the 116 fit days of a stock's spread, its daily moves and market volatility, and predicts how far OU's closure prediction for the next 10 days will miss, $a = |y - \hat c|$, with $y$ the realised closure and $\hat c$ OU's predicted closure ([notebook 2](notebooks/02_assessing_ou.ipynb)). A CNN judge trained on real data ranks how wrong OU will be slightly better than the same judge trained on the null, when both are scored on the same real windows. The gain, +0.004 to +0.006 on a rank correlation of about 0.25, held on 192 held-out stocks, on windows of development stocks in 2019 to 2025 that had not been built before, and on 1985 to 1998. It was found after a search of 14 tries, and its intervals leave out training noise, which is as large as the effect, so it is the least certain of the three. Its economic value is untested, and the real-trained judge picks OU's windows no better than the null-trained one.

All three measure real minus null, so they show structure in the signs of residual moves, not necessarily reversion. The null also removes the short next-day bounce, momentum, asymmetry and common daily moves. The results also rest on a residualization that shapes what OU sees, which we discuss under [Limits](#limits). Intervals are 90%, from bootstrap resamples (of months for the closure edge and the bounce, with stocks and both as a check for the closure edge, of whole stocks for the judge), or a t-interval over five folds of stocks on the development data.

### Weak signal, or a test that cannot see it?

These are different conclusions, and the experiments separate them only in part.

* **The tests could see an effect that is large for daily data, in our synthetic markets.** Planted steady reversion, with a 6.6-day half life ($\phi = 0.9$ a day) in a fifth of the stocks, is found 80% of the time from an OU share of about 0.5 after the PCA, and from about 0.36 on the true residual of the same market. At an OU share of 0.5 that design gives pooled autocorrelations of about −0.005, −0.0045 and −0.004 at lags 1 to 3, and the real lag 3 interval (−0.002 to +0.002) already excludes that, so for this design the autocorrelations are the stronger evidence. On a synthetic market where OU's accuracy switches with market volatility, every judge passes, on fewer windows than the real development data. So, at least in our synthetic markets, the tests can see steady reversion and switches as clear as in the control, and finding nothing on real data is evidence that effects of that kind are absent. But the synthetic markets are easy for the PCA, since the loadings never change, the moves are Gaussian and the PCA keeps exactly the true number of factors. So this holds only if the real PCA removes no more reversion than ours does in simulation.
* **The estimate is precise, but it was chosen after a search.** On 2019 to 2025, with 61,440 windows, the paired test $d = \rho(R, a) - \rho(N, a)$ is $+0.0045$. Here $a = |y - \hat c|$ is OU's error on a window, $\rho$ the rank correlation, and $R$ and $N$ the judges trained on real data and on the null, both scored on the same real windows. Its 90% interval is $+0.0032$ to $+0.0058$ when whole stocks are resampled, which allows for the overlap of a stock's windows, and $+0.0025$ to $+0.0066$ when 12 month blocks are resampled, which allows for stocks sharing dates. So sample size is not what limits this test, training noise does. The intervals hold the five trained judges fixed, and across the five seeds $d$ ranges from 0.000 to +0.022 (standard deviation 0.008), with one seed carrying much of the mean. The second difference, which removes how well each judge happened to train, is positive for every seed. And the paired test was try 12 of 14 in a logged search, so the interval holds for the test we chose, not for the search as a whole.
* **What the tests cannot rule out.** In the same synthetic markets, the tests miss reversion below an OU share of about 0.5 and reversion that switches on only in stressed periods (never found after PCA, even when planted), so such reversion could exist in real data unseen. The stress case is lost in the residualization itself. On the true residual it is found from an OU share of about 0.8, after the PCA never. That fits the regime history notebook, where what the PCA removes depends on the market's recent path, and a stressed period is exactly when that path changes most. Beyond that, the judges never saw information such as the stock's factor loadings, order flow or news.
* **The power numbers hold for 60 day fits.** They match the forecast skill test on real data, which also fits OU on 60 days, but with longer fits the test leans further against reversion (see [Limits](#limits)).
* **The target is noisy by construction.** OU's error on a window is dominated by the noise of the next 10 days, so even a perfect judge of the expected error would rank it only partly.

The evidence is consistent with a weak signal. In our synthetic markets the tests rule out steady reversion as strong as the planted one, but not weaker reversion or reversion that depends on the market's regime, and after the PCA the forecast skill test leans against reversion. The residualization's dependence on the market's path is a plausible source of extra noise that no judge on the window can remove. Our reading is a weak signal, but that is our interpretation, not something the tests establish.

## How the research changed

* **The first plan ran into an identification problem.** A fitted OU is biased in several ways, so the master's thesis proposal planned a classifier that tells from a window whether OU works well there, and keeps only those windows for OU and the judge layer on top. But there is no ground truth for "OU works here", so there is no rule for which windows to keep. The first label was therefore computed from the window itself, and the problem showed up in two ways. The CNN predicted that label with an AUC of 0.987, because the label was an exact function of the z-scored window it was given, and 27% of pure 126-day random walks passed the label's threshold, so the network recomputed its label instead of predicting anything. And part of what decides whether OU works lies outside the window. The rolling residualization carries the market's past into every window, so the same days look different depending on what came before, and when old days with their own fingerprint leave the PCA window, their effect disappears at once ([regime history notebook](notebooks/01b_effect_of_regime_history.ipynb)). A classifier that sees only the window cannot catch that. In principle it could be modelled, by also giving the classifier the state of the residualization, but that is where we stopped. Since then every target is scored out of sample, and every result against a null.
* **Fama-French factors gave way to PCA.** Neither has a ground truth. PCA is the standard in statistical arbitrage, and it let us test the choice of $k$ directly.
* **A probabilistic target was dropped.** A forecast score (CRPS) failed its positive control on synthetic data, because it mixes reversion with how well the variance is fitted. The closure target replaced it.
* **Regime-switching models added only fat tails.** The HMMs beat Gaussian errors but never beat fat-tailed ones, so we archived them.
* **Eleven tries failed before the paired test.** The paired test asks a different question. We checked first that it gives about 0 on a market without reversion, and confirmed it on held-out stocks, on windows of 2019 to 2025 that had not been built before, and on 1985 to 1998, but it was still found after a search.
* **The decision that changed the conclusions most** was reading every result against the null. Without it, a fitted OU looks strongly reverting on almost any spread. 77% of 60-day random walks look mean reverting to a plain fit. The null does not cover what the residualization adds, though, which is why the research plan below starts there.

## Limits

The first four limits concern the study as a whole, the others the test itself.

* **The positive results are small, and one was found after a long search.** The paired test was try 12 of 14, run with the CNN judge only, and its holdout check passed only by a hair. The other architectures had only the standard test, which cannot see an effect this small. Two looks at new windows, from 2019 to 2025 and from 1985 to 1998, decided it.
* **The null removes all directional structure at once, and its theory does not fully carry over.** It removes momentum, skew, the leverage effect and same-day sign alignment along with reversion, and the wild bootstrap's results are for regression errors, exact only in one very specific case, while our PCA residuals depend on each other across stocks and days (see [the theoretical background](#theoretical-background-and-its-limits)). Until the alternative nulls are run, we cannot call the closure result reversion.
* **The synthetic markets are much cleaner than real data.** The power checks and the judges' control are upper bounds on what the tests can see in real markets. The regime-history markets run every order of three illustrative regimes, realistic or not, so they show that the path matters, not how much it matters in real markets.
* **The search set shares dates.** Its cross-validation folds and the 192-stock holdout share dates with the training windows, and the market volatility input is the same for all stocks on a date, so part of what a judge learns there can be about dates rather than stocks. The confirmations on 1985 to 1998 and 2019 to 2025 use other dates, so this weakens only the search-set evidence.
* **After the PCA the test leans against reversion.** On synthetic markets with no reversion, 10 in all, we compare OU's forecast skill on the residuals with its skill on 19 flipped copies, as $z$, the distance in units of the null's standard deviation, with 10 day forecasts and a trend term in the fit. A valid test gives $z$ about 0 on average. On the true residual, taken straight from the simulation, the mean is +0.40, +0.16 and +0.21 with 60, 116 and 160 day fits, but with 60 day fits 3 of the 10 markets raise a false alarm where 0.5 are expected, so 10 markets cannot show that the test holds its 5% rate. After our PCA the mean is −1.18, −3.39 (the window of notebook 2) and −4.57, lower than on the true residual in all 10 markets at every length, and no market raises a false alarm, which here signals lost power rather than a sound test ([Methods](notebooks/01_methods.ipynb), section 3). The only difference between the two is the PCA, so the PCA puts a pattern into the signs that the flip removes, more like slow drift than reversion, and it grows with the fit window.
* **The trailing mean is part of that lean, not all of it.** Every residual subtracts the stock's mean return over the past 252 days. We fixed before the run that it counts as the main cause only if $z$ without it comes within 0.63 of the true residual at every window length (`narrative/null_window_intercept.py`). Rebuilt without it, the mean $z$ moves most of the way back, to +1.00, −0.68 and −1.49, but at 116 and 160 days it stays more than 0.63 below the true residual, so the trailing mean is part of the cause, not all of it. A mean over all earlier days instead gives +0.78, −0.61 and −1.16. One candidate for the rest is that the factors are estimated from past days only, so a factor move on the day itself is removed with loadings that lag behind. Real data lean the same way at long windows. With 252 day fits, OU's forecast skill on the real residuals is below all 19 null draws at every horizon, with and without a trend term (`results/narrative/q6_null_grid_19.csv`), so part of that shortfall may be the PCA rather than the market. We have not checked whether the closure ranking and the judges lean the same way, and an average $z$ does not tell us how often the test rejects. Steps 1 and 5 of the plan below test this.
* **Nineteen draws are few.** With 19 draws the test works at the 5% level, but it cannot show anything stronger than $p = 0.05$, and the null's standard deviation, and so every $z$, rests on 19 values. For the networks, each draw also mixes the randomness of the null with the randomness of training. A final analysis would use 999 draws and train several times per draw.
* **The forecast skill is one way to score OU.** $S$ is an out-of-sample $R^2$ against a forecast of no move, pooled over stocks and days, so volatile stocks, volatile periods and fat-tailed days dominate it. It scores the size of the forecast, so the estimation bias, which makes $\hat\phi$ too small and the predicted pull back too large, pushes $S$ down even where some reversion exists. Its 10 day forecasts overlap from day to day, so it is noisier than its sample size suggests. The null shares the bias and the overlap, so these cancel in $z$, but not the weighting. A hit rate on direction, or $S$ on moves divided by each stock's volatility, would check that the lean does not come from a few volatile stocks.
* **The eligibility check covers only the closure ranking.** The forecast skill test also requires each stock to stay in the universe through its forecast days, and we have not measured what relaxing that changes, though for the closure ranking the same condition dropped only 0.3% to 0.4% of windows.
* **The paired test needs its own calibration.** It gives about 0 on one synthetic market without reversion (point 4 of the competing explanations below). Its second difference would need its own null distribution, checked on several synthetic markets, before it carries more weight.

## What the null can and cannot show

### What exactly is flipped

The PCA runs once, on the real returns. Then every daily residual move gets a random sign, and everything after that, from the spreads to OU's fit and the networks, is rebuilt from the flipped moves. Only the judges' market and residualization signals stay identical for both the null and the real data.

So the null asks whether the direction of the residual moves matters for OU, given the residuals as the PCA built them. It does not ask what would happen if the returns themselves had no direction, which would need flipped returns and a new PCA.

This matters because the PCA itself could create reversion. The factors are re-estimated every day on the past 252 days, and each estimate lags on the market, so on one day part of a factor's move could end up in a stock's residual and look like reversion. Every residual also subtracts the stock's trailing 252-day mean return, which adds its own slow pattern. Real residuals may contain such artificial reversion, and the flip destroys it, so real minus null counts it as if it were reversion in the market. We do not know how large it is. The [regime history notebook](notebooks/01b_effect_of_regime_history.ipynb) shows that the PCA's day-to-day estimation does move the fit. The negative mean $z$ in our markets with no reversion (−1.18 with 60 day fits, −3.39 with 116 day fits, the window of notebook 2, both with 10 day forecasts, [Methods](notebooks/01_methods.ipynb), section 3, and below) shows that the PCA does change the signs, but in our synthetic markets in the other direction. There it makes OU look worse, not better, so whether the PCA's artifact inflates or deflates real minus null on real data is open. Of the two mechanisms, the trailing mean accounts for part of the lean in our synthetic markets, not all of it (see [Limits](#limits)).

A cleaner null would flip the returns and rerun the whole residualization, so that the PCA's artifacts appear in the null too. A sign per stock and day on the returns would destroy the factors themselves, because stocks would no longer move together, so the flip would have to be shared by all stocks on a day. It is expensive, since the PCA is re-estimated every day for every draw, and we have not run it.

### What the flip keeps and what it removes

| Property of the residuals                                   | Our null (a sign per stock and day) | A date-shared flip (one sign per day) |
| ----------------------------------------------------------- | ----------------------------------- | ------------------------------------- |
| Size of every move, volatility clustering, fat tails, jumps | kept                                | kept                                  |
| Temporal dependence in the signs (reversion, momentum)      | removed                             | removed                               |
| Asymmetry between up and down moves (skew) | removed | removed |
| Leverage effect (down moves followed by larger moves)       | removed                             | removed                               |
| Same-day sign alignment across stocks (common daily moves) | removed | kept |

The last row is the only difference between the two nulls, and what the date-shared flip would test. It is related to point 3 of the competing explanations below, where the networks learn in which market states gaps close more for all stocks on a day. So real minus null measures all directional structure beyond the sizes of the moves at once, and is evidence for four claims to very different degrees.

1. **Directional structure.** Shown for the residuals as our PCA built them, and small. Part of it may come from the PCA itself (see above).
2. **Mean reversion.** Consistent with the results, but not identified (see the competing explanations below).
3. **Nonlinear predictability.** No evidence beyond what the networks also find on the null.
4. **Economically exploitable predictability.** Not tested.

### Theoretical background, and its limits

**Why this framework.** Our null gives every move a random sign of +1 or −1, the same sign weights (Rademacher weights) that the wild bootstrap uses. Davidson and Flachaire (2008) study the wild bootstrap in regressions with heteroskedastic errors. They show that it gives exact inference in one very specific case, and otherwise a substantial reduction in the error in a test's rejection probability. This is a methodological analogy, not a guarantee that our test is valid. Comparing the real statistic with simulated draws is a Monte Carlo test (Barnard 1963; Dufour 2006), which is exact when the joint distribution of the signs, given the sizes, does not change under the flips (the condition below). When we built the test, this was the closest existing framework for a null that keeps the size of every move and removes its direction, so we used it.

<details markdown="1">
<summary>The wild bootstrap's setting, and why ours differs</summary>

**What Davidson and Flachaire cover.** Their results are for the errors of a regression with heteroskedastic disturbances. Flipping signs at random is exact there only in one very specific case, and otherwise reduces, but does not remove, the error in the test's size.

**Why our setting is different.** Our moves are residuals of a rolling PCA. They depend on each other across stocks and across days, so Davidson and Flachaire's results do not cover our test. What the test needs instead is that the real signs look like one more random draw of the flip, given the sizes of the moves. In symbols, with $\mathbf{s}$ the signs of all moves and $\mathbf{m}$ their sizes,

$$P(\mathbf{s} \mid \mathbf{m}) = P(D\,\mathbf{s} \mid \mathbf{m})$$

for every way $D$ of flipping the signs. This is called joint conditional sign symmetry.

**We have reasons to expect it is broken.** Every property the flip removes in the table above is a way of breaking it, namely signs that depend on earlier signs (reversion and momentum), asymmetry between up and down moves, the leverage effect, and common daily moves across stocks. Each of these makes some patterns of signs more likely than their flipped versions. 

Breaking an assumption does not mean the method fails. Empirical finance often relies on methods whose assumptions hold only roughly, such as treating errors as zero-mean white noise when they are not. But how much these departures matter has to be measured before the test can be relied on, and we have not measured it. The negative $z$ limitation under [Limits](#limits) could very well be a manifestation of this.

</details>

## Why fitting a trend does not fix it

The PCA's slow drift looks like a trend, so an obvious fix is to fit one. But the drift wanders like a random walk of its own rather than following a line ([Methods](notebooks/01_methods.ipynb), section 3), so a line takes out only part of it, and the line brings its own problems. Over a short window a fitted line and a pull back explain the same wiggles, so $\hat\phi$ comes out too low and OU bets on more reversion than there is (Kendall 1954; Dickey and Fuller 1979; [Methods](notebooks/01_methods.ipynb), section 1). Taking a fitted line out of a pure random walk even leaves swings that look regular, as if the series kept coming back (Nelson and Kang 1981). Carrying the line forward turns part of the forecast into momentum. The null check in Methods already removes a line from every window, and the negative $z$ remains, growing with the fit window.

<details markdown="1">
<summary>The numbers on real data</summary>

On real data OU's skill drops from −0.13 without a trend to −0.25 with a line removed and −0.40 with the line carried forward, and in none of the three is it above the null ($z$ of −4.1, −2.2 and −1.6 with 60 day fits). With 252 day fits and 21 day forecasts $z$ falls to −8.4 and −9.1, the same pattern as in the synthetic markets ([Methods](notebooks/01_methods.ipynb), section 3, with the table). A more flexible trend would absorb more of the drift, but also more of any real reversion, since both live in the same slow moves. So for this PCA artifact the fix has to come from the null, not from the fit. Flipping the returns and rerunning the PCA puts the drift in the null too.

</details>

## Why filtering windows does not help

If OU fails because it is also fitted to windows that never revert, it should do better on windows that pass a Dickey-Fuller test. We kept only forecasts whose 60 day window rejects a unit root in the test's t-statistic form (constant, no lags, 5% from asymptotic p-values), on the CRSP subsample with $k = 18$, against 3 draws of the null (`narrative/ou_gated.py`, `results/narrative/q7_gated.csv`).

<details markdown="1">
<summary>The results and why filtering backfires</summary>

| 2000 to 2025 | Real | Null |
|---|---|---|
| Windows that pass | 7.8% | 6.9% |
| OU's pooled skill on passing windows | −0.329 | −0.314 |

The null's spreads are random walks, yet 6.9% pass instead of 5%. Two causes add up. The p-values are asymptotic, and on Gaussian random walks of 60 days the same test passes 5.5%, so 0.5 of the 1.9 extra percentage points come from the p-values. The rest comes from our noise. With Student t noise (4 degrees of freedom) it passes 5.8%, and with that noise in GARCH volatility clusters 7.0%, though those GARCH parameters are illustrative, not fitted (`narrative/df_ttest_size.py`, `results/narrative/df_ttest_size.csv`). On the windows that pass, OU forecasts worse than on all windows where its fit looks reverting (−0.258), and real stays below the null in 3 of 4 periods. Filtering selects the windows where noise faked reversion hardest, the most underestimated $\hat\phi$, so OU bets hardest on a pull back that does not come. Real passes slightly more often than the null, and the next section gives a likely reason that is not stationarity.

</details>

<details markdown="1">
<summary>How often the test finds real reversion on short windows</summary>

The test allows for the bias of $\hat\phi$ by moving its bar, and on short windows the bar is so strict that slow reversion rarely clears it. We simulated windows of a stationary AR(1) with Gaussian noise, fitted them with the package's own OU fit and tested $T(\hat\phi - 1)$ against a 5% bar taken from random walks of the same length, 100,000 windows per cell (`narrative/df_power.py`, `results/narrative/df_power.csv`). The table shows how often the test rejects a unit root.

| True $\phi$ | Half life | 60 days | 116 days | 160 days |
|---|---|---|---|---|
| 0.70 | 1.9 days | 92% | 100% | 100% |
| 0.80 | 3.1 days | 61% | 99% | 100% |
| 0.85 | 4.3 days | 40% | 89% | 99% |
| 0.90 | 6.6 days | 22% | 57% | 83% |
| 0.95 | 13.5 days | 10% | 21% | 33% |
| 0.97 | 23 days | 8% | 12% | 16% |
| 1 (random walk) | none | 5% | 5% | 5% |
| Bar on $\hat\phi$ | | below 0.78 | below 0.88 | below 0.91 |

On the 60 day windows of our filter, a spread with a one-week half life passes about 1 time in 5. So the windows that pass are mostly those whose $\hat\phi$ came out low, and on short windows that is often noise. The table uses the coefficient form of the test on clean noise. Our filter uses the t-statistic form, whose power is similar but not identical, and fat tails change the numbers somewhat.

</details>

## The short bounce in real residuals

The clearest sign structure in real residuals is short. A daily move is partly undone over the next one or two days (`results/narrative/q6_autocorrelation.csv`, 90% intervals from months drawn with replacement).

| Lag in days | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Autocorrelation, 2000 to 2025 | −0.020 | −0.009 | 0.000 | −0.003 | +0.001 |
| 90% interval | −0.024 to −0.014 | −0.012 to −0.006 | −0.002 to +0.002 | −0.006 to −0.001 | −0.001 to +0.004 |

At lag 1 it steps down from −0.030 in 2000 to 2006 to between −0.010 and −0.008 in each later period and stays flat. Our first period runs to 2006, so the split cannot date the step. The move to decimal prices in 2001 is one candidate, but the midquote lag 1 steps down as well (from −0.021 to −0.009, below), so the step is not only a smaller bid-ask bounce. Reversal of individual stocks over a week or a month is well documented (Lehmann 1990; Jegadeesh 1990) and usually read as a return to providing liquidity (Nagel 2012). It is documented for residuals too. Reversal strategies built on residuals after the Fama and French factors earn about twice the risk-adjusted return of conventional ones (Blitz, Huij, Lansdorp and Verbeek 2013), and Avellaneda and Lee trade the reversion of daily PCA residuals. Ours is measured over one day on PCA residuals, so it belongs to the same family. Part of it could be the bid-ask bounce in closing prices (Roll 1984), so we also measured it from bid-ask midpoints (`narrative/bounce_midquote.py`, `results/narrative/q6_autocorrelation_midquote.csv`). The script approximates the midquote residual by swapping one stock's closing return for its midquote return, without rerunning the PCA.

| Lag 1, on the same stock days | 2000 to 2006 | 2007 to 2014 | 2015 to 2018 | 2019 to 2025 |
|---|---|---|---|---|
| From closing prices | −0.028 | −0.013 | −0.010 | −0.008 |
| From midquotes | −0.021 | −0.009 | −0.010 | −0.008 |

The midquote removes about a quarter of the lag one reversal before 2015 and almost none after it, so the bid-ask bounce is a small part and mostly an early one. Lag 2 is a 2000 to 2006 effect (−0.019 from midquotes, with an interval that includes 0 in every later period), so since 2007 the structure is a one-day reversal of about −0.009 that is mostly not bid-ask bounce. Removing the bid-ask bounce does not remove all microstructure. If the closing auction also moves the closing quotes, midquotes keep that pressure, so whether this reversal can be traded at the close is a separate question. A delayed reaction to factor moves would also produce it. If a stock follows a factor move partly a day late, because it trades less often or adjusts slowly, its residual moves one way on the day of the move and back the next, with no reversion of its own (returns of large stocks lead those of small ones, Lo and MacKinlay 1990). We regressed each residual, stock by stock, on its fitted factor return and the market return of the two days before (`narrative/bounce_lagged_factors.py`, `results/narrative/bounce_lagged_factors.csv`). The factors are re-estimated every day, so we use the factor return the PCA subtracted from each stock rather than the factors themselves. The lagged terms explain a median 0.5% of a residual's variance, and lag 1 stays at −0.021 (90% interval −0.026 to −0.016) against −0.020 before. So the bounce survives, and it is not a delayed reaction to factors, as Blitz and coauthors also report for their residual reversal.

The flip sets the bounce to exactly 0, so it is part of what real minus null measures. It matters in three ways.

* **OU cannot use it.** A lag one correlation of −0.02 explains about $\rho^2 \approx 0.0004$ of the next day's variance, and less of a 5 or 10 day move. OU forecasts a pull toward the window's level, not the undoing of yesterday's move. So real data can carry reversion while OU's forecast skill stays at the null.
* **It may carry part of the closure edge.** A spread just stretched by a large move gets part of it back the next days. On the development data, where the closure edge is +0.013 (90% interval 0.000 to +0.026), skipping the first scored day leaves the edge at +0.013, but measuring the gap only after the first day's move lowers it to +0.009 (−0.001 to +0.019) (`narrative/cnn_crsp/check_t2.py`). So part of the edge possibly comes from these short lags, not all of it. The judge's edge also moves with the lag one autocorrelation ([notebook 2](notebooks/02_assessing_ou.ipynb), section 9).
* **It may raise the Dickey-Fuller pass rate.** A Dickey-Fuller test without lags rejects too often when daily moves are negatively autocorrelated (Schwert 1989). At −0.02 the effect is small, but it pushes in the direction we see, real passing in 7.8% of windows against 6.9% on the null.

The PCA does not seem to create it. In an earlier synthetic market with no planted reversion, the two-day variance ratio is 1.003 after our pipeline against 0.998 on the true residual (`results/narrative/e0_vr.csv`), so the pipeline adds no negative lag one autocorrelation, though that market has only 120 stocks. The drift we checked at full size goes the other way too. Put together, the reversion we can measure directly in real residuals happens mostly within one or two days and undoes a few percent of each move. OU on windows of 60 to 160 days is built for slow reversion to a level, so it cannot forecast with the bounce, while the bounce can still leak into the closure ranking and the Dickey-Fuller filter.

A recent graph-based residualization shows the same pattern from the trading side. Zhu, Zhu, Martin and Cucuringu (2026, "Graph-Informed Deep Factor Model for Statistical Arbitrage") build residuals from a learned one-factor model whose loadings depend on a network of stocks, and trade them daily with Avellaneda and Lee's rule. They report a gross Sharpe ratio of 1.78 against 0.55 for a PCA baseline, falling to 0.90 at 2 basis points of costs and −0.43 at 5, with no null or placebo test ([arXiv 2611.34209](https://arxiv.org/abs/2611.34209)). A daily signal that disappears at a few basis points of costs fits the short bounce, although their holding period is not given.

## Competing explanations

|     | Observation                                                   | Explanations we cannot yet separate                                                 | Test that would separate them                                                                       |
| --- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| 1   | OU's closure prediction does slightly better than the null, within noise | reversion, asymmetry between up and down moves, common daily moves across stocks, or the PCA's own artifacts | a flip that keeps common daily moves, a null that keeps the asymmetry between up and down moves, and flipped returns with the PCA rerun |
| 2 | The closure edge is larger on the test period than on development data | the years from 2019 (for example COVID), or the test stocks | the development stocks scored in the test years, and the closure edge by year |
| 3   | Networks beat OU, equally on the null                         | they learn the size of OU's bet and the market's state                              | settled                                                                                             |
| 4 | The paired test finds a small signal | reversion, asymmetry between up and down moves, common daily moves, momentum, or the PCA's own artifacts | the paired test with the three nulls of row 1 |
| 5   | OU's fit depends on the market's path                         | the PCA's memory, or estimation noise                                               | settled                                                                                             |

<details markdown="1">
<summary>How each test would decide</summary>

1. **Four alternatives, four tests.**
    * **What reversion means here.** The clearest reversion we measured in real residuals is the short bounce of the previous section, so reversion in this table may mostly be that bounce, not a slow pull toward a level.
    * **Momentum** pushes the other way. Reversion makes a stretched spread move back, so OU's predictions come true. Momentum makes it keep moving away, so they fail. The null removes both, so real minus null only shows which one is stronger. On real data OU does better than on the null (+0.059, though with stocks and months resampled together its 90% interval is −0.010 to +0.121, so it is not distinguishable from 0). If the other alternatives in this table are excluded, that would indicate net reversion over momentum at a 10-day horizon. The forecast skill test, read the same way, points the other way ($z$ of −4.1 and −2.2 with 60 day fits, below), and we cannot explain that. Neither result would mean momentum is absent. A mix of strong reversion and some momentum would give the same small positive number. There is a hint of a slow, persistent drift at longer horizons. When OU is fitted on a full year and forecasts 21 days ahead, real data does worse than the null (−0.047 with a trend term in the fit and −0.017 without, both below all 19 null draws). Possible reasons are factor returns leaking into the residual, residual momentum, or a stock's fair level changing over the year. We have not tested which.
    * **Common daily moves across stocks** are tested by the date-shared flip (see what the flip keeps and removes, above), which keeps them and still removes all dependence over time. If the closure edge of +0.059 stays, co-movement does not explain it.
    * **Asymmetry between up and down moves** (skew, and the leverage effect, where large down moves are followed by larger moves) changes how the size of the gap evolves, and our target uses absolute gaps. Only a null that keeps that asymmetry while removing the dependence over time can separate it from reversion. Such a null keeps every move's size, as now, but draws each sign from a fitted probability instead of a coin flip. The probability that a move is down depends on its own size, which keeps the skew (large moves are more often down), and on the size of the next move, which keeps the leverage effect (a down move is followed by a larger one). The probability would be estimated on the real residuals, for example by a logistic regression. Given the sizes, the signs are then drawn independently of each other, so a sign no longer depends on earlier signs, and reversion and momentum are gone. The probability must not be conditioned on earlier signs, or it would learn the reversion.
    * **The PCA's own artifacts** are in the real residuals but not in the null, because the flip comes after the PCA. Flipping the returns and rerunning the PCA puts them in the null too (step 1 of the plan below). In our synthetic markets they push OU's forecast skill below the null, but we have not checked whether they push the closure ranking up or down.
2. **Years or stocks.** Score the development stocks on 2019 to 2025. If their closure edge is also near +0.059, the later years are different. If it stays near +0.013, the 110 test stocks happened to revert more. The judge study already gives an indication. On the development stocks in 2019 to 2025, with a slightly different window build but the same design and screen, OU's closure ranking is 0.267 on real data and 0.245 on the null, a closure edge of +0.022. That suggests part of the jump comes from the later years and most from the test stocks or from chance, since the test set is small (3,478 windows). A candidate for the year effect is COVID. The test years hold the crash and fast rebound of March 2020 and the rate shock of 2022, when many spreads stretched far and closed again within weeks, which is what OU's closure prediction rewards. A breakdown of the closure edge by year would show whether 2020 carries most of it. We have not run it.
3. **Settled.** The networks never saw dates, but their market-wide volatility input is the same for all stocks on a day, so it tells them the market's state. To measure how much of their edge comes from that, we kept the trained networks and their predictions of the normal closure as they were, and changed only the outcome we score them against. From each window's realised closure we subtracted the average closure of all windows on the same day, which removes what all stocks share that day, and looked at how much of the edge over OU remained. It halved, on real data and on the null alike ([Assessing OU](notebooks/02_assessing_ou.ipynb), section 3; the check is `demeaned()` in [`narrative/cnn_crsp/check_t2.py`](https://github.com/ThiesWeel/residual-reversion/blob/main/narrative/cnn_crsp/check_t2.py)). So about half of what the networks add is knowing in which market states gaps close more overall, and the rest works just as well without reversion. We did not retrain the networks on the adjusted outcome.
4. **The judge's small signal has the same alternatives as point 1.**
    * **What the paired test measures.** A judge is a network that predicts how wrong OU will be on a window. We train one judge $R$ on real data and one judge $N$ on the null, score both on the same real windows, and compare how well each puts the windows in order of OU's actual error, $d = \rho(R, |y - \hat c|) - \rho(N, |y - \hat c|)$, with $\rho$ the rank correlation. The real-trained judge orders them slightly better, $d$ = +0.004 to +0.006. The standard test instead scores the real-trained judge on real windows and the null-trained judge on null windows, so it asks a different question, whether OU's error is easier to predict on real windows than on null windows.
    * **Why that is not yet reversion.** The real-trained judge saw everything that lives in the signs of the moves, and the null-trained judge saw none of it. Its edge could come from reversion, from asymmetry between up and down moves, from common daily moves, or from momentum.
    * **Momentum cannot be ruled out here.** In point 1 the sign of the effect ruled out momentum, because momentum would make OU look worse, not better. That argument does not carry over. The judge predicts the size of OU's error, not whether a gap closes, and momentum could make those errors more predictable too.
    * **What the two new nulls would show.** Rerunning the paired test with the date-shared flip tests whether common daily moves carry the edge. Rerunning it with the null that keeps the asymmetry between up and down moves tests whether that asymmetry carries it, and rerunning it with flipped returns and the PCA rerun tests whether the PCA's artifacts carry it.
    * **What would remain.** If the edge survives all three nulls, it comes from dependence between signs over time. That is reversion or momentum, and none of these tests can tell the two apart.
5. **Settled.** In the [regime history notebook](notebooks/01b_effect_of_regime_history.ipynb), on synthetic markets whose last 400 days are identical in every history, a stock's fit still differs between histories, and the difference ends exactly when the earlier blocks leave the PCA's 252-day windows. Estimation noise would not end on that day, so it is the PCA's memory.

</details>


## Robustness and generalizability

**Tested.** The number of factors ($k$ = 6, 18 and 50, and the market alone, for OU's forecast skill; the closure ranking and the judges only at $k = 18$), 16 residualizations for the rankings, fit windows from 30 to 252 days, horizons of 1, 5 and 21 days, five judge architectures (CNN, TCN, GRU, transformer, gradient-boosted trees; the paired test with the CNN only), several input sets and screens, and three periods (development, 2019 to 2025, 1985 to 1998).

**Not tested.** Small caps, ETFs, futures or other asset classes, intraday data, other OU estimators (maximum likelihood, a Kalman filter), a PCA window other than 252 days, the networks' hyperparameters and the training window.

**What we expect.** The path dependence of the residual is mechanical, so it should hold for any rolling estimator and any universe. The size of the reversion is likely specific to the universe. Small caps tend to revert more and cost more to trade, so the conclusion there could differ in both directions.

## Economic relevance

A judge of OU's error matters if it changes what a trader does. It could size positions inversely to the predicted error, filter out windows where OU is likely wrong, or stop a strategy whose model has gone stale. The judge we found does not, as far as we can tell without a trade. Its signal is small. On the half of the windows each judge rates best, OU's closure ranking is 0.313 with the real-trained judge and 0.311 with the null-trained judge, against 0.267 on all windows, so the selection gain is just as large without real structure. Against the Dickey-Fuller test as a filter (step 9 of the plan, below), the judge ranks OU's error far better on real windows (rank correlation 0.25 against 0.00), and its best half lifts OU's closure ranking more (0.313 against 0.297), but both advantages are slightly larger on the null (+0.264 against +0.253 in rank correlation with OU's error, and 0.307 against 0.280 on the best half; `results/narrative/judge_vs_df_filter.csv`). The judge sees the size of the moves, how far the spread is stretched and the market's volatility, and OU's error grows with all three, while the Dickey-Fuller statistic is scale-free by design. All three survive the sign flip, so the judge's lead most likely comes from scale, not reversion, which fits [notebook 2](notebooks/02_assessing_ou.ipynb), section 7, where most of the judge's output follows OU's own bet.

The test that would decide it is a simple OU trade, sized or filtered by the judge, after costs, on real data against the null. We have not run it.

## What we would test next

As discussed under [Limits](#limits), the residualization plays a fundamental role. It adds noise, drift and other effects, which makes fitting ML models tricky, because we cannot say with certainty how the noise behaves, what shape it has, or how large it is compared with the signal. The most important next step is therefore a residualization we can trust, then a better-controlled null, not a better network. We have not run these steps. They are the research plan this project leads to.

**Choosing the residualization.**

Ideally, we would work with a structural relationship between equities, for example an ETF and its holdings, an oil company and the oil price, or an investment company and the stocks it holds. Such relationships are widely known, so trading them on a daily time frame is very hard. If we stay with daily data and focus on a better residualization, we would do the following:

* **1. False alarms.** Does a method create or hide reversion when there is none? Run it on synthetic markets with no reversion, and on real returns with a sign flip shared by all stocks on each date and the residualization rerun on every draw. $z$ should be about 0 at fit windows of 60, 116 and 160 days. This decides which methods are safe to test on.
* **2. Power.** Does a method keep reversion that is there? Plant OU of known strength in the same markets and in real residuals, and measure how much each method recovers. This decides which safe method sees the most.
* **3. Stability.** Does the residual depend on the path and the window? Measure how much the loadings move from day to day and how results change with the PCA window, as in [notebook 1b](notebooks/01b_effect_of_regime_history.ipynb). This decides whether a fitted $\hat\phi$ means anything on its own.
* **4. Candidate methods.** Rolling PCA as the baseline, a longer or exponentially weighted PCA, observed factors such as sector returns, a factor model whose loadings follow a Kalman filter, and a learned, graph-based factor model such as that of Zhu et al. (2026), each through steps 1 to 3. The winner is the residualization for every later step.

<details markdown="1">
<summary>The math of the false-alarm check in step 1</summary>

We need no formula for how often a random walk looks like OU. On one window of $T$ days it often does, since with an intercept $T(\hat\phi - 1)$ follows the Dickey-Fuller distribution with a mean of about $-5.4$, so on 60 days $\hat\phi \approx 0.91$ from pure noise. The null has the same $T$, the same overlap and about the same bias, so most of the bias cancels in real minus null. It cancels exactly only where the real residuals are random walks too, and the drift the residualization adds changes the bias, so the cancellation is not complete (see [Limits](#limits)). What needs a rule is the check across markets. If the test is valid, each market's $z$ is roughly standard normal and each market raises a false alarm with probability $\alpha$. Over $M$ markets with no reversion, a method passes at each window length if

$$|\bar z| < \frac{2}{\sqrt{M}} \qquad \text{and} \qquad K \sim \text{Binomial}(M, \alpha), \quad \mathbb{E}[K] = M\alpha, \quad \operatorname{sd}(K) = \sqrt{M\alpha(1-\alpha)},$$

with $K$ the number of false alarms. With 10 markets the band for $\bar z$ is $\pm 0.63$ and only 0.5 false alarms are expected at $\alpha = 0.05$, too few to measure a rate. With $M = 100$ it is $\pm 0.2$ and $5 \pm 2.2$ false alarms, so step 1 needs at least 100 markets. On real returns, $M$ is the number of draws of the date-shared flip.

</details>

**Checking the null.**

* **5. Joint sign symmetry.** Is the flip valid for the chosen residuals? Run the flip before and after the residualization on the same synthetic markets, measure sign balance and dependence across stocks and days, and count rejections at several significance levels. Everything after this rests on it.
* **6. A date-shared flip.** Do common daily moves drive the result? Use one sign per date shared by all stocks, and one per industry cluster, on all three questions (OU's forecast skill, the closure ranking and the judges). This settles part of row 1 of the competing explanations.
* **7. A null that keeps the asymmetry.** Do skew and the leverage effect drive the result? Draw each sign from a probability that depends on the size of the move and of the next move, never on earlier signs. This settles the rest of rows 1 and 4.
* **8. More draws.** Hundreds to thousands of draws for the null's standard deviation, and repeated training within each draw for the networks. This sharpens every $z$, but more draws do not fix an invalid null.

**Asking whether it pays.**

* **9. The judge as a risk filter** in a simple trade, after costs, real against null, and against the Dickey-Fuller test as a filter on the same windows. The comparison with the test is done, on the 2019 to 2025 windows of the development stocks (`narrative/judge_vs_df_filter.py`, `results/narrative/judge_vs_df_filter.csv`). The rule, fixed before the run, was that the judge beats the test if its advantage in ranking OU's error, the rank correlation with OU's error minus that of the Dickey-Fuller t-statistic, is larger on real windows than on null windows, with a 90% interval from 1,000 resamples of stocks above 0. The advantage is +0.253 on real windows and +0.264 on null windows, a difference of −0.011 (−0.024 to +0.001), so the judge does not beat the test. The t-statistic itself says nothing about OU's error (rank correlation 0.00), while the judges reach 0.25 on real windows and 0.26 on null windows. The trade remains, and decides whether the small signal has economic value.

The outcome of step 6 reads as follows.

| Outcome | Reading |
|---|---|
| Both nulls give similar results | same-day sign alignment across stocks does not drive the result |
| The per-stock flip gives the larger effect | removing common directional structure matters |
| The date-shared flip gives the larger effect | the same-day sign pattern interacts with the temporal structure, which needs its own investigation |

Steps 1 to 4 choose the residualization, and steps 5 to 7 clarify what the closure result represents. Only then is it worth asking whether it pays.

## What remains open

In synthetic markets the residualization moves our results more than any judge does, and whether it does so on real data is open, so a residualization that passes steps 1 to 3 comes before any claim about reversion. Even if the closure result and the judge's signal survive every null above, that shows only that the signs of residual moves depend on each other over time. Such dependence can be reversion or momentum, and the nulls alone cannot tell which. We do not read any positive result here as reversion until that is settled.

---

The works cited on this page are listed, with their DOIs, on the [References](references.md) page.

Wharton Research Data Services (WRDS) was used in preparing this project. This service and the data available thereon constitute valuable intellectual property and trade secrets of WRDS and/or its third-party suppliers. Data source: CRSP®, Center for Research in Security Prices, University of Chicago Booth School of Business. No CRSP data is included in this repository.
