# Where does mean reversion in US equity residuals survive a null? OU, PCA residuals and ML judges

## Summary

**In short.**

* We test the classic statistical arbitrage recipe, PCA residuals and an OU fit on each, on the largest 25% of US common stocks each day, with residuals from 2000 to 2025, delisted stocks included, and read every result against a null that gives each daily residual move a random sign.
* Most apparent reversion is estimation bias. A random walk fitted on 60 days looks mean reverting 77% of the time, and the null shows the same reversion as the real data. But the null removes more than reversion. The sign flip also takes out momentum, skew and moves shared across stocks, and it cannot see what the PCA adds, so real minus null is not only reversion. Sharper nulls would separate these, namely a flip shared by all stocks on a date, a null that keeps the asymmetry between up and down moves, and the PCA rerun on flipped returns.
* What survives is small. OU's ranking of which stretched spreads close comes out +0.059 above the null, which is not distinguishable from 0 once stocks and months are both resampled (90% interval −0.010 to +0.121). Residual moves are partly undone the next day (lag one autocorrelation −0.020), too fast for OU. Whether either survives trading costs is untested.
* Networks on top of OU (CNN, TCN, GRU, transformer and gradient-boosted trees) learn almost nothing the null cannot explain. A paired test leaves a small edge of +0.004 to +0.006. A final test would train each network several times on each of many null draws, so the effect can be told apart from training noise.
* In synthetic markets the residualization, a rolling PCA, moves the result more than any model on top, and whether it does so on real data is open. The next step is a residualization we can trust, such as an ETF against its holdings, where the relationship between the spread's parts is known rather than estimated.

**The research question.** A classic form of statistical arbitrage (Avellaneda and Lee 2008) removes common factors from stock returns, fits an Ornstein-Uhlenbeck (OU) model to what is left, and trades the residuals whose fit suggests fast reversion. We asked how much of that apparent reversion is real, and whether a neural network on top of OU can tell when OU will be wrong.

**Why that is hard.** Fitting OU with an intercept on a window of $T$ days means fitting an AR(1) and reading reversion off $\hat\phi < 1$,

```math
Y_t = c + \phi\, Y_{t-1} + \varepsilon_t .
```

On a random walk ($\phi = 1$) the least squares estimate is biased below one. Dickey and Fuller (1979) derived the distribution of $T(\hat\phi - 1)$. With an intercept its mean is about $-5.1$ on 60-day windows, and it approaches $-5.4$ as the window grows ($T \to \infty$), so

```math
\mathbb{E}[\hat\phi] - \phi \approx -\frac{5.4}{T} \quad (\phi = 1), \qquad T = 60: \quad \hat\phi \approx 0.91, \ \text{a half life of about 7 days}.
```

In our simulation of 20,000 random walks of 60 days, a plain fit calls 77% of them mean reverting by the trading rule of Avellaneda and Lee (2008) ([Methods, The trend](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#the-trend)). The Dickey-Fuller test corrects for the bias, but on short windows it has too little power to help, and as a filter it does not work as intended. So on short windows neither a plain fit nor the test can tell real reversion from noise, and we compare every result with a null instead.

In the null, each daily residual move gets a random sign, which keeps the size of every move, with its fat tails and volatility clusters, and removes its direction. Comparing real with null takes out much of the estimation bias, but not all of it, and it also removes momentum, skew and moves shared across stocks, so real minus null is not only reversion. The Discussion proposes three further nulls to separate these ([Methods, section 2](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#2-how-we-test-without-a-ground-truth); [Discussion, What the null can and cannot show](https://thiesweel.github.io/residual-reversion/discussion.html#what-the-null-can-and-cannot-show)).

A longer window shrinks this bias, so 120 days has about half the bias of 60. But it lets in more of a second bias, the residualization bias. The rolling PCA adds a slow drift to the residuals that makes OU look worse than the null, and more so over longer windows ([Methods, section 3](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#3-what-the-test-can-see); see the last finding). No single fit, test or window length settles it.

<details markdown="1">
<summary><strong>The numbers behind this</strong></summary>

Avellaneda and Lee convert the fitted $\hat\phi$ into a mean reversion time, $\tau = -1/\ln\hat\phi$ days, and trade only spreads that revert within half the fit window, $\tau$ under 30 days for 60-day windows, which means $0 < \hat\phi < 0.967$ ([Methods, The trend](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#the-trend)). The bias puts a typical random walk at $\hat\phi \approx 0.91$, below that bar, so most of them pass. The share stays about the same, 78%, when the daily moves have fat tails or volatility clusters, and $\hat\phi$ does not depend on their scale ([bias_noise_shape.csv](results/narrative/bias_noise_shape.csv)). The bias comes from how the fit works, estimating the level from the same days, not from what the noise looks like. The shape of the noise matters elsewhere, for the Dickey-Fuller test below.

The Dickey-Fuller test accounts for this bias with a stricter bar, and on short windows that bar is so strict that slow reversion rarely clears it. In its coefficient form, with critical values we simulate for each window length, on 60 days it only rejects a unit root when $T(\hat\phi - 1) < -13.1$, that is when $\hat\phi < 0.78$. It detects a spread with a half life of 6.6 trading days ($\phi = 0.9$) about 1 time in 5, and one with 13.5 days ($\phi = 0.95$) about 1 time in 10. Longer windows help. With 116 and 160 days it detects the $\phi = 0.9$ spread 57% and 83% of the time. In other words, the test has little power on short windows, so failing it says little ([Discussion, the power table](https://thiesweel.github.io/residual-reversion/discussion.html#why-filtering-windows-does-not-help); [df_power.csv](results/narrative/df_power.csv)).

The null also shows that filtering by the test does not work as intended. Our filter uses the Dickey-Fuller t-statistic with p-values from its large-sample distribution (MacKinnon), and it passes 6.9% of null windows instead of 5%. On Gaussian random walks of 60 days it passes 5.5%, so 0.5 of the 1.9 extra percentage points come from the large-sample p-values and most of the other 1.4 most likely from the volatility clusters and fat tails the null keeps ([df_ttest_size.csv](results/narrative/df_ttest_size.csv)). On the windows that pass, OU forecasts worse than on all windows whose fit looks reverting. The filter keeps truly reverting windows too, but also the windows where noise faked reversion hardest. Real windows pass only slightly more often than null windows (7.8% against 6.9%). Since the null passes 6.9% with no reversion at all, about 6.9 of every 7.8 real passes are what noise alone produces, and at most about 1 in 8 can reflect real reversion. On the windows that pass, OU even forecasts worse on real data than on the null, in 3 of 4 periods ([Methods, section 4](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#4-looking-for-reversion-under-specific-conditions); [Discussion, Why filtering windows does not help](https://thiesweel.github.io/residual-reversion/discussion.html#why-filtering-windows-does-not-help)).

</details>

**How we tested it.**

* **Data free of survivorship bias.** Daily CRSP data, 1999 to 2025 (residuals from 2000, after the first year of the PCA window, and 1985 to 1998 added for one late check), the largest 25% of US common stocks each day (about 1,000; Avellaneda and Lee use a fixed cut of 1 billion USD), delisted stocks included. Residuals come from a rolling PCA with 18 factors ([Methods, The residual](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#the-residual) and [How many factors](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#how-many-factors)).
* **The null for every result.** The sign flip described in the Summary, applied after the PCA and run through the same pipeline as the real residuals. Only real minus null counts.
* **Power checks.** On simulated markets of 300 stocks over 10 years, driven by a market factor, 10 industry factors and 3 style factors, with planted reversion of known strength, the test finds steady reversion that is large for daily data (a 6.6-day half life in a fifth of the stocks, from an OU share of about 0.5 after the PCA), and misses weaker reversion or reversion only in stressed periods ([Methods, section 3](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#3-what-the-test-can-see)).
* **Models on top of OU.** Every model works on 126-day windows. OU is fitted on the first 116 days, and the next 10 are scored.

    Let $Y_t$ be the stock's spread, its cumulative residual, on day $t$ of the window. Let $\bar Y$ be its mean over the fit days and $\tilde Y_t = Y_t - \bar Y$ its distance from that mean. The last fit day is $M = 116$, so $|\tilde Y_M|$ is the gap when the forecast is made. $\sigma_{\text{pre}}$ is the stock's daily residual volatility before the window.

    The question is how much this gap closes over the next 10 days. What actually happened is

    ```math
    y = \frac{|\tilde Y_M| - \frac{1}{10}\sum_{k=1}^{10} |\tilde Y_{M+k}|}{\sigma_{\text{pre}}},
    ```

    the average shrinkage of the gap in units of daily volatility, with every gap measured from the same fit-day mean $\bar Y$.

    OU predicts the same quantity. Under the fitted OU, an AR(1) around $\bar Y$, the gap is expected to shrink by a factor $\hat\phi$ each day,

    ```math
    \mathbb{E}\big[\tilde Y_{M+k} \mid \tilde Y_M\big] = \hat\phi^{k}\,\tilde Y_M .
    ```

    Putting this expected path in place of the realised gaps in $y$ gives OU's prediction

    ```math
    \hat c = \frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\Big(1 - \frac{1}{10}\sum_{k=1}^{10}\hat\phi^{k}\Big).
    ```

    So $y$ is the closure that happened and $\hat c$ is the closure OU expected. $\hat c$ is a point forecast. With noise the realised gaps are larger on average, which is part of why OU's error grows with the gap.

    The closure ranking is the rank (Spearman) correlation of $\hat c$ with $y$ over the windows. It is 1 if OU orders the windows exactly as they closed, and 0 if the two are unrelated. Every model is scored the same way, by the rank correlation of its predictions with what happened, always on stocks it did not train on, on real data and on the null. Two kinds of networks sit on top. Closure networks (a CNN and a TCN) predict the closure directly, to beat OU. Judges (CNN, TCN, GRU, transformer and gradient-boosted trees) predict how far OU's prediction will miss, from the spread, the market and the residualization ([Notebook 2, sections 1, 4 and 8](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#1-windows-target-and-ous-prediction)).

* **The paired test.** The standard test compares the real-trained judge on real windows with the null-trained judge on null windows, so the noise between two different sets of windows enters the difference, and that noise is larger than the effect. The paired test trains one judge on real data and one on the null, $R$ and $N$, and scores both on the same real windows,

    ```math
    d = \rho(R, a) - \rho(N, a),
    ```

    with $a$ OU's error on a window and $\rho$ the rank correlation. The two tests answer different questions. The standard test asks whether OU's error is easier to predict on real windows than on null windows, and the paired test asks whether real data teach a judge anything about OU's error that the null does not. On a simulated market with no reversion it gives +0.001 (−0.010 to +0.013), so it does not pass by construction, though that check cannot rule out a bias as small as the effect. We ran it with the CNN judge only, because of the order we worked in. We started from a CNN and tried the other judges only with the standard test. All of them failed it. At try 12 we moved to the paired test and ran it with the CNN we started from. The other judges never got the paired test ([Notebook 2, section 8](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#8-a-sharper-test)).

* **No peeking.** Decision rules were fixed before each test (the regime history experiment, an illustration, had none), the test period from 2019 used stocks kept out of all development, first scored once for the closure ranking and the CNN, and every try in the network search was logged before it ran. One condition looks ahead. A window counts only if its stock stays in the universe through the 10 scored days, which drops 0.3% of the test windows. Requiring it only through the last fit day changes the closure edge from +0.059 to +0.058 (How we got there, section 4).

**Where it started.** As shown above, a fitted OU is hard to trust, because its estimate is biased in several ways. My master's thesis proposal (accepted in May 2026 by the Time Series Intelligence group at the Pattern Recognition Lab, FAU) planned to work around that with a classifier, a network that tells from a window whether OU works well there, so that the layer on top only sees windows where OU can be trusted. That runs into an identification problem. There is no ground truth for "OU works here", so we have no rule for which windows to keep that would make the layer on top work. A label computed from the window itself only teaches the network to recompute it. And part of what decides whether OU works lies outside the window. Each day's residual comes from a PCA fitted on the 252 days before, so the same days give a different spread after a different market path, and none of that is visible from the window. Think of a day about 240 days before the window ends. From the window we cannot tell what its effect is, or that it will leave the PCA window 12 days later. Therefore, we closed this direction and decided that every target uses only days after the model's input, and that every score is read against the null ([Discussion, How the research changed](https://thiesweel.github.io/residual-reversion/discussion.html#how-the-research-changed)). As one can imagine, the same reasons as for the classifier also apply here, so every model on top of OU starts from the same weak foundation.

**What we found.**

| What we measured | Against the null | Reading |
|---|---|---|
| OU forecast skill, 24 combinations of window, horizon and trend | real above all 19 null draws in 3, below all in 10 | about chance up to 60-day fits, worse with longer fits |
| OU closure ranking, test period | edge +0.059 (0.292 real, 0.234 null), 90% interval −0.010 to +0.121 with stocks and months resampled together | small, not distinguishable from 0 |
| CNN closure network | edge over the null +0.036, and a larger gain over OU on the null than on real data | what it adds is not reversion |
| Five judge architectures, standard test | $\rho(\hat a, a) \approx 0.25$ on real data and on the null | nothing beyond the null |
| CNN judge, paired test | $d$ = +0.004 to +0.006 in three data sets outside the search | small, found at try 12 of 14 |
| Judge as a window filter | closure ranking 0.313 (real-trained), 0.311 (null-trained), 0.267 (all windows) | real data add almost nothing |
| One-day bounce | lag one autocorrelation −0.020, −0.021 after removing lagged factor moves | clearest survivor, too fast for OU |
| Residualization bias, 10 synthetic markets without reversion | $\bar z$ = −1.18, −3.39 and −4.57 at 60, 116 and 160 days | the PCA makes OU look worse |

* **Most apparent reversion is estimation bias.** It shows up just as strongly on the null ([Methods, sections 3 and 4](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#3-what-the-test-can-see)).
* **A small closure edge over the null, not distinguishable from 0.** OU's closure ranking (defined under Models on top of OU) is, in the test period, 0.292 on real data and 0.234 on the null, a closure edge of +0.059, against only +0.013 on the development data. The edge stays above 0 when we resample months or stocks, but not when we resample both (−0.010 to +0.121). So OU's closure prediction may hold a little real reversion, but we cannot tell it apart from chance, from the one-day bounce discussed below, or from the other directional structure the flip removes ([closure_stock_interval.csv](results/narrative/closure_stock_interval.csv); [Notebook 2, section 2](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#2-ous-prediction-does-slightly-better-than-the-null-on-screened-windows)).
* **The clearest reversion is a one-day bounce** (lag one autocorrelation −0.020). Measured from bid-ask midpoints, about a fifth of it is bid-ask bounce, and almost none since 2015. Taking out what the factor moves of the two days before explain leaves it unchanged, so it is not a delayed reaction to factors. It is too fast for OU fitted on 60 to 160 days ([Notebook 2, section 9](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#9-what-the-signal-is-and-what-it-is-not); [Discussion, The short bounce](https://thiesweel.github.io/residual-reversion/discussion.html#the-short-bounce-in-real-residuals)).
* **Networks learn almost nothing the null cannot explain.** Our closure network (a CNN) beats OU's prediction, but by as much or more on the null ([Notebook 2, section 3](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#3-a-network-beats-ous-prediction-on-the-null-too)). Judges are models that predict how far OU's prediction will miss on each window. CNN, TCN, GRU, transformer and gradient-boosted tree judges all do about as well on the null as on real data ([Notebook 2, sections 5](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#5-no-judge-beats-the-null) and [6](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#6-the-judges-work-but-real-data-give-them-little)). The paired test kept a small edge, $d$ = +0.004 to +0.006, in three data sets outside the search, namely 192 unseen stocks, 1985 to 1998 (built only for this check), and the development stocks in 2019 to 2025, whose windows had not been built before ([Notebook 2, section 8](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#8-a-sharper-test)). Its intervals cover the sampling of stocks, not training noise. Across five training seeds it ranges from 0.000 to +0.022 in 2019 to 2025. It is small, its economic value is untested, and it was try 12 of 14 ([Discussion, Limits](https://thiesweel.github.io/residual-reversion/discussion.html#limits)). It may partly come from the one-day bounce.
* **In synthetic markets the residualization shapes the results.** Before fitting OU we remove the common factors with a rolling PCA, and this step also adds a slow drift to the residuals, the residualization bias of the Summary ([figure 4](#4-the-residualization-shapes-the-answer-in-synthetic-markets) shows it on a synthetic market). Our null cannot correct for it, because the sign flip is applied after the PCA, so the drift is in the real residuals but not in the null. On 10 simulated markets with no reversion, OU forecasts worse on the PCA residuals than on their null, and more so over longer fit windows ($z = (S - \bar S^{\,\text{null}}) / \operatorname{sd}(S^{\,\text{null}})$, averaged over the markets, is $-1.18$, $-3.39$ and $-4.57$ at 60, 116 and 160 days), while on the true residual $z$ is close to 0. In these markets the bias works against finding reversion. Whether it does the same on real data is open. The stock's trailing 252-day mean return, which every residual subtracts, is part of the cause, not all of it.

<details markdown="1">
<summary><strong>How we measured the residualization bias</strong></summary>

We simulated 10 markets like those of the power checks, but with no reversion. We built the PCA residuals and fitted OU on windows of 60, 116 and 160 days. Then we measured OU's forecast skill against a random walk, pooled over all stocks $i$ and days $t$,

```math
S = 1 - \frac{\sum_{i,t} \big(\Delta Y_{i,t} - \widehat{\Delta Y}_{i,t}\big)^2}{\sum_{i,t} \Delta Y_{i,t}^{\,2}},
```

with $\Delta Y_{i,t}$ the move of the spread over the next 10 days and $\widehat{\Delta Y}_{i,t}$ OU's forecast of it. A random walk forecasts no move, so $S > 0$ means OU forecasts better than a random walk. Being a pooled squared error, $S$ weighs volatile stocks and days most, and it punishes a forecast that is too large as well as one in the wrong direction. We did the same on 19 draws of the null, the same PCA residuals with a random sign on every daily move. As these markets hold no reversion, OU should do equally badly on the residuals and on their null. It does not. OU forecasts worse on the PCA residuals than on their null, and more so over longer fit windows. We measure the gap in market $m$ by

```math
z_m = \frac{S_m - \bar S_m^{\,\text{null}}}{\operatorname{sd}\left(S_m^{\,\text{null}}\right)}, \qquad \bar z = \frac{1}{10}\sum_{m=1}^{10} z_m,
```

with $S_m$ the skill on the market's PCA residuals, and $\bar S_m^{\,\text{null}}$ and $\operatorname{sd}(S_m^{\,\text{null}})$ the mean and standard deviation of the skill over its 19 null draws. So $z_m = -2$ means OU forecasts two null standard deviations worse on the residuals than on their null. $z$ shows how far beyond chance the gap is, not how large it is. Averaged over the 10 markets, these are the values above (with a trend term in OU's fit; [Methods, section 3](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#3-what-the-test-can-see)). The flip keeps the size of every move but removes the drift, so on the null OU's bets on a pull back only lose to noise, while on the PCA residuals they also lose to the drift. The estimation bias of $\hat\phi$ does not simply cancel either. It depends on the process it is estimated on, and besides the drift the flip also removes autocorrelation in the daily moves and asymmetry between up and down moves, which change the bias too, so part of the gap may be the drift changing how biased the fit is. On the true residual (the residual we generated the market with, so known beforehand), the daily moves are Gaussian and uncorrelated, so a random sign leaves their distribution unchanged and the estimation bias is the same as on its null. There $\bar z$ is close to 0, so the bias alone does not open the gap. The gap needs what the PCA adds, either the drift itself or the way the drift changes the bias, and we cannot separate the two. In these markets the bias works against finding reversion; whether it does the same on real data is open.

One suspect is the stock's trailing 252-day mean return. Every residual subtracts it, so each residual is measured against a level that drifts slowly as the PCA window moves. Without it $z$ moves most of the way back, to $+1.00$, $-0.68$ and $-1.49$, against the true residual's $+0.40$, $+0.16$ and $+0.21$, but not all the way at 116 and 160 days, so the trailing mean is part of the cause, not all of it ([null_window_intercept.csv](results/narrative/null_window_intercept.csv)). The rest is unexplained. One candidate is that the factors are estimated from past days only, so a factor move on the day itself is removed with loadings that lag behind. The same day also gets a different OU fit depending on the market's path before it ([The effect of regime history](https://thiesweel.github.io/residual-reversion/notebooks/01b_effect_of_regime_history.html#5-what-this-means)).

</details>

**What it means.**

* **A weak signal, or a test that cannot see it?** To know what the test can see, we planted reversion in simulated markets. When a fifth of the stocks revert with a 6.6-day half life ($\phi = 0.9$ a day), and about half of each planted residual's movement is that reversion after the PCA (an OU share of 0.5), the test finds it in 80% of the markets. This is after the same PCA as on real data, which weakens reversion (on the true residual an OU share of 0.36 suffices). But the simulated market is easy for the PCA. Its loadings never change, its moves are Gaussian and the PCA keeps exactly the true number of factors. On real data the test finds nothing, so reversion that strong is unlikely, unless the real PCA removes more of it than ours does in simulation. The autocorrelations of the real residuals give a tighter bound for that design. Reversion that strong would make the daily moves slightly negatively correlated a few days apart (about −0.004 at lag 3), and the real lag 3 autocorrelation is between −0.002 and +0.002, which rules it out there. Weaker reversion, reversion only in stressed periods (never found after the PCA in those simulated markets), and reversion the real PCA removes could therefore exist unseen. Our reading is a weak signal, but that is our interpretation, not something the tests establish ([Discussion](https://thiesweel.github.io/residual-reversion/discussion.html#weak-signal-or-a-test-that-cannot-see-it)).
* **Competing explanations.** The closure result and the paired test could come from reversion, but also from asymmetry between up and down moves, daily moves shared across stocks, momentum, or the PCA's own artifacts, since the sign flip removes all of these. Three have a test that would separate them from reversion, a flip shared by all stocks on a date, a null that keeps the asymmetry, and the PCA rerun on flipped returns. None of these separates reversion from momentum ([Discussion](https://thiesweel.github.io/residual-reversion/discussion.html#competing-explanations)).
* **Does the judge help pick windows?** On the half of the windows where a judge predicts OU's error to be smallest (the windows it trusts OU most on), OU's closure ranking rises from 0.267 (all windows) to 0.313 with the judge trained on real data (so OU's closure predictions are more reliable on the windows the judge picks), and to 0.311 with the one trained on the null, so the real data add almost nothing to the selection. Against the Dickey-Fuller test as a filter on the same windows, the judge ranks OU's error far better (rank correlation 0.25 against 0.00). But it leads the test by slightly more on null windows than on real ones, so its lead comes from what the null also has, and it does not beat the test. Real lead minus null lead is −0.011 (90% interval −0.024 to +0.001 when we resample stocks; [judge_vs_df_filter.csv](results/narrative/judge_vs_df_filter.csv)). The judge's lead most likely comes from what the flip keeps, such as how far the spread is stretched and how volatile the window is, which the scale-free test statistic ignores ([Discussion](https://thiesweel.github.io/residual-reversion/discussion.html#economic-relevance)).
* **What we would test next.** The residualization first. Each candidate method is checked for false alarms on markets with nothing to find, for how much planted reversion it keeps, and for how much its residuals depend on the market's path (candidates and why this is hard in the Discussion). Run the regime-history check on realistic histories, drawn by a block bootstrap of the real market or from a regime-switching model fitted to it, to measure how large the path effect is in real data. Then better nulls ([Discussion](https://thiesweel.github.io/residual-reversion/discussion.html#what-we-would-test-next)).

**The notebooks**

* **This page.** The question, how we tested it without a ground truth, and the answer.
* **[Methods](notebooks/01_methods.ipynb).** How the residuals are built and why $k = 18$, the null and how much reversion it can detect, and where we looked for stronger reversion without finding it.
* **[The effect of regime history](notebooks/01b_effect_of_regime_history.ipynb).** On a synthetic market, how the path before a window moves OU's fit on days that are identical in every history.
* **[Assessing OU with networks](notebooks/02_assessing_ou.ipynb).** A network that predicts closure against OU, and a judge that predicts OU's error, with a synthetic control and a paired test.
* **[Discussion](https://thiesweel.github.io/residual-reversion/discussion.html).** What the results do and do not show, competing explanations, what we learned, and what to test next.

## The findings in five figures

### 1. Noise looks like OU, so every result is read against a null

Fit OU to a 60-day window of a pure random walk and it looks mean reverting 77% of the time, because the fit estimates the level from the same days. So we compare every result with a null, the same residuals with a random sign on every daily move. It keeps the size of each move, and with it volatility clustering and fat tails, and removes the direction, and with it reversion, but also momentum, skew and moves shared across stocks.

![A simulated spread and its null: same volatility, no pull back](figures/null_example.png)

*The spread is synthetic. Its daily moves have the median CRSP residual's volatility (1.9% a day), heavy tails, slowly varying volatility and lag one autocorrelation, plus a planted pull back with a half life of about 23 days. The null below has the same daily moves with random signs.*

### 2. Against the null, little survives

As a forecast of the next moves, OU is close to the null with fits of up to 60 days and below it with longer ones. Against 19 null draws, real is above all of them in 3 of 24 combinations of window, horizon and trend, about what chance gives, and below all of them in 10, including every 252-day fit. That OU does worse on real residuals than on their null, more so for longer fits, matches the drift the PCA adds in simulated markets (finding 4 below), though momentum could do the same. As a ranking of how far stretched spreads close over the next 10 days, it comes out +0.059 above the null in the test period, the closure edge, though that is not distinguishable from 0 once stocks and months are both resampled (90% interval −0.010 to +0.121). Our closure network (a CNN, see Models on top of OU) ranks closure better than OU, but gains even more on the null, so what it adds is not reversion.

![Left: OU's forecast skill, real minus null, by window and horizon. Right: the closure ranking, real minus null, for OU and the CNN, and the CNN's gain over OU on real data and on the null](figures/hero.png)

### 3. The clearest survivor is a one-day bounce

Real residual moves are partly undone the next day, by about 2% on average (lag one autocorrelation −0.020). The effect is strongest in 2000 to 2006 (−0.030). Since 2007 it is about a third of that (−0.008 to −0.010 in each later period) and no longer shrinking. Reversal of individual stocks over a week or a month is well documented (Lehmann 1990; Jegadeesh 1990), also for residuals after the Fama and French factors (Blitz, Huij, Lansdorp and Verbeek 2013), and Avellaneda and Lee trade the reversion of daily PCA residuals. Ours belongs to that family, measured over one day on PCA residuals. It is not a delayed reaction to factor moves either. If a stock reacts to a factor move partly a day late, for example because it trades less often, its residual is pushed one way on the day of the move and back the next, which looks like a bounce without any reversion of the stock itself. To check this, we took for each stock what the PCA subtracted from it each day (its fitted factor return) and the market return, and regressed its residual on both of these from the two days before. What these lagged moves explain we removed, and on the rest we measured the bounce again. It is unchanged. Removing them leaves lag 1 at −0.021 (90% interval −0.026 to −0.016; [bounce_lagged_factors.csv](results/narrative/bounce_lagged_factors.csv)), against −0.020 before, so the lagged factors explain none of it. OU on windows of 60 to 160 days is built for slow reversion to a level, so it cannot forecast with this bounce. Most of it is not the bid-ask bounce in closing prices. Measured from bid-ask midpoints on the same days, lag 1 moves from −0.018 to −0.014, the bid-ask part is about a quarter before 2015 and almost nothing after, and since 2007 what remains is a one-day reversal of about −0.009.

![Left: autocorrelation of daily residual moves at lags 1 to 5, from closing prices and from midquotes. Right: the lag one autocorrelation by period, from both](figures/bounce.png)

### 4. The residualization shapes the answer in synthetic markets

The PCA on a day looks back 252 days, so what it removes depends on the path the market took. On a synthetic market, identical days give a different OU fit depending on the history before them, and the PCA adds a slow drift that makes the test lean against reversion. The trailing mean return that every residual subtracts is part of that drift, not all of it. In these synthetic markets the residualization moves the result more than any model on top, and whether it does so on real data is open.

![Left: one synthetic stock's fitted phi after 40 histories, on identical days. Right: how far a stock's fit moves between histories, fading as the blocks leave the PCA windows](figures/regime_history.png)

### 5. A judge on top learns almost nothing the null cannot explain

A judge is a model that predicts for each window how far OU's closure prediction will miss. CNN, TCN, GRU, transformer and gradient-boosted tree judges rank OU's error about as well on the null as on real data (left). The paired test, which scores a real-trained and a null-trained judge on the same windows, finds the real-trained one ahead by a small margin (right).

![Left: real minus null for each judge, on the synthetic control and on real data. Right: the paired test on held-out stocks, on windows of 2019 to 2025 not built before, and on 1985 to 1998](figures/judge.png)

## Discussion

The [discussion](https://thiesweel.github.io/residual-reversion/discussion.html) sets out what the results do and do not show, the competing explanations and the tests that would separate them, and the research plan, which starts with the residualization.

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

The plan goes in layers, from daily returns to an ML layer on top of OU. Every layer involves design choices, and each choice changes what the next layer receives, so an error in an early layer carries through to every layer after it.

![The plan as a chain: daily returns, residuals, spread, OU fit, signal, and an ML layer on top](figures/plan.png)

The first choice is what counts as common to all stocks. Rules for choosing the number of PCA factors assume a stable factor model with well-behaved noise, which daily returns are not, so we read them as rough guides, and they disagree. Rules that count only factors moving nearly all stocks give 1 to 4, and the noise edge of random matrix theory, which also counts industry and style factors, gives 18. Avellaneda and Lee use either 15 factors or as many as explain 55% of the variance, a number that varies strongly over time, with few factors in crises and many in calm years. Reasonable choices also disagree on which stocks revert fastest (rank correlation 0.75).

![One simulated stock under three choices of k gives three spreads; five counting rules disagree on k](figures/residuals.png)

We estimate the factors by principal component analysis (PCA) every day over the past 252 days, in two stages. First on the stocks with a full year of returns, then each other stock gets its own regression on those factors, so stocks can enter and leave the universe. We keep $k = 18$ factors, the noise edge from random matrix theory, close to the 15 eigenportfolios of Avellaneda and Lee. No rule finds the right $k$, because what the PCA removes changes with the market's history. With 60-day fits and 5-day forecasts, OU's forecast skill is never above the null with $k$ = 6, 18 or 50, or with the market alone. We did not run the other tests at other $k$. The closure ranking and the judges were run only at $k = 18$. The noise edge stays between 16 and 20 on 80% of days from 2000 to 2025, so $k = 18$ is stable in that sense. Which $k$ gives the best results, and whether that changes over time, we did not test.

The residual also depends on the market's path. The PCA on a day looks back 252 days, so what it removes depends on what came before, and in which order. On a synthetic market we let histories start with random blocks of calm, stress and rotation, in every order, realistic or not, and with regimes chosen to be clearly different rather than calibrated to real markets, then continue with days that are identical in every history. On those identical days a stock's fitted $\hat\phi$ still differs between histories, by about a fifth of the fit's own noise once the fit holds only identical days, and the difference fades only when the blocks have left every PCA window. The average over stocks hides it. In real data there is only one path, a single random realization, so a fitted half life is partly a product of that realization.

**Verdict.** No choice is right, and OU's fit moves with a path it cannot see. So we fix $k = 18$, compare OU with a null, and try a judge on top of it as an exploratory step.

</details>

<details markdown="1">
<summary><strong>3. How we tested without a ground truth</strong></summary>

We run the same pipeline on the real residuals and on the null of figure 1.

Whatever a model finds in the null is not reversion, so only real minus null counts. Since the flip also removes momentum, real minus null counts reversion minus any momentum, along with the other directional structure the flip removes, so momentum can hide reversion, and the two cannot be told apart with this null (see Competing explanations). To check the test's strength, we planted reversion with a 6.6-day half life ($\phi = 0.9$ a day) in a fifth of the stocks of simulated markets. In a market of 300 stocks and 14 factors the test finds it 80% of the time from an OU share (the part of those stocks' residual that reverts) of about 0.36 on the true residual, and about 0.5 after our PCA step. That is large for daily data. In a one-factor market of 370 stocks the true residual gets there at 0.3.

![How often the test finds planted reversion, by its strength](figures/power.png)

**Verdict.** Real minus null measures what the null cannot explain, which is reversion together with anything else that lives in the signs of the moves, such as momentum, skew and the leverage effect. Weaker reversion, or reversion only in stressed periods, could hide.

</details>

<details markdown="1">
<summary><strong>4. Does OU find real reversion?</strong></summary>

As a forecast of the next moves, OU is not reliably better on real data than on the null. On a 1,600-stock subsample, with 19 null draws for each combination of fit window, horizon and trend term, real minus null in forecast skill stays between −0.005 and +0.008 up to 60-day windows and falls to −0.047 at 252 days (figure 2 above, left; [q6_null_grid_19.csv](results/narrative/q6_null_grid_19.csv)). Real is above all 19 draws in 3 of the 24 combinations (30 and 60-day fits forecasting 21 days without a trend term, and 60-day fits forecasting 1 day with one), below all of them in 10 (every 252-day fit, 126-day fits forecasting 5 days, or 21 days with a trend term, and 60-day fits forecasting 5 days without one), and in between in 11. With 24 combinations about 1.2 would fall above all draws by chance (2.4 beyond them on either side), and the combinations overlap, so the 3 above are weak evidence, while the fall at long windows is systematic and may be partly the PCA (section 3).

As a prediction of how much a stretched spread closes over the next 10 days, it does better, 0.292 against 0.234 on the null in the test period (figure 2 above, right), on windows screened the same way. The difference, +0.059, the closure edge, is what the null cannot explain. On other stocks before 2019 it was only +0.013. For those stocks in 2019 to 2025 it is about +0.022, so the jump to +0.059 comes partly from the later years and mostly from the 110 test stocks or from chance. Resampling test months gives a 90% interval of +0.021 to +0.094, and resampling stocks +0.015 to +0.098, but resampling both gives −0.010 to +0.121, so the test-period closure edge is not distinguishable from 0 once stocks and months are both resampled. A window counts only if its stock stays in the universe through the 10 scored days, which depends on the future. That drops 0.3% of the test windows, and with the universe required only through the last fit day the closure edge is +0.058 instead of +0.059 ([eligibility_window_check.csv](results/narrative/eligibility_window_check.csv)).

Intervals are 90%. For the closure edge they come from 2,000 resamples of test months, of stocks, or of both, for the judge's paired test from 1,000 resamples of whole stocks, and in figure 5 from a t-interval over five folds of stocks. In figure 2 the bars on the left are one standard deviation of 19 null draws, and filled markers show real beyond all of them. On the right, bars resample test months, and the grey bar under OU resamples stocks and months together.

**Verdict.** Plain OU's closure edge is positive, +0.059 on the test period, but not distinguishable from 0 once both stocks and months are resampled.

</details>

<details markdown="1">
<summary><strong>5. Can a network predict closure better than OU?</strong></summary>

We trained a CNN and a TCN to predict how much of a stretched spread closes over the next 10 days, from the 116 fit days of each 126-day window of the spread, its daily moves and market volatility, against OU's own prediction,

```math
y = \frac{|\tilde Y_M| - \frac{1}{H}\sum_{k=1}^{H}|\tilde Y_{M+k}|}{\sigma_{\text{pre}}}, \qquad \hat c = \frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(1 - \frac{1}{H}\sum_{k=1}^{H}\hat\phi^{k}\right),
```

with $|\tilde Y_M|$ the gap at the end of the fit days, $\sigma_{\text{pre}}$ the stock's daily residual volatility over the year before the window, and $\hat\phi$ the share of a gap that OU expects to remain after one day.

On the development data we picked one setup, a CNN on windows that pass a screen adapted from Avellaneda and Lee (a mean reversion time under 30 days, their cut for 60-day windows, and a half life of at least one day). On the test period its edge over the null does not survive trend strength (+0.033, interval −0.004 to +0.069). Its real minus null, +0.036, is also smaller than OU's +0.059. About half of its edge ranks dates rather than stocks, on real data and on the null alike.

**Verdict.** A network beats OU's prediction, but what it adds is not reversion.

</details>

<details markdown="1">
<summary><strong>6. Can a layer above OU judge the fit?</strong></summary>

A judge predicts OU's error on a window, $|y - \hat c|$, the distance between the realised and the predicted closure of section 5, both measured in units of $\sigma_{\text{pre}}$, the standard deviation of the stock's daily residual $\Delta Y$ over the 252 days before the window, $\sigma_{\text{pre}} = \operatorname{sd}\big(\Delta Y_{t_0 - 252}, \dots, \Delta Y_{t_0 - 1}\big)$ with $t_0$ the window's first day. It reads the spread and signals from outside the model (volatility, liquidity), from the residualization (how the factor structure moved) and from OU's own fit.

* **The standard test finds nothing.** CNN, TCN, GRU, transformer and gradient-boosted tree judges rank OU's error about as well on the null as on real data.
* **The judges work.** On a synthetic market where OU's accuracy switches and market volatility shows it, they pass. On real data OU's error is predictable, $\rho(\hat a, a) \approx 0.25$ with $\hat a$ the judge's predicted error and $a = |y - \hat c|$ OU's realised error, but just as predictable on the null.
* **What the judge reads.** Most of the output of the CNN judge (the one the paired test uses) follows OU's own bet, its predicted closure, the gap and $\hat\phi$, which explain 80% of it on real data and 60% on the null ([notebook 2](notebooks/02_assessing_ou.ipynb), section 7).
* **A paired test finds a small signal beyond the null.** Scored on the same windows, the CNN trained on real data ranks OU's error better than the CNN trained on the null. It held at +0.006 (+0.003 to +0.010) on 192 stocks no model had seen, +0.005 (+0.004 to +0.006) on 124,782 windows of 2,505 stocks from 1985 to 1998, and +0.004 (+0.003 to +0.006) on 61,440 windows of 1,020 stocks from 2019 to 2025. The three values are about the same size; the intervals overlap, so the data do not show it growing or fading. The 1985 to 1998 windows were built only for this check. The 2019 to 2025 windows are those of the development stocks, which had not been built before, while the test stocks of those years had been scored in the first round and during the search. Its intervals resample stocks for the trained judges and leave out training noise. Across five training seeds $d$ (the real-trained judge's rank correlation with OU's error minus the null-trained judge's, on the same windows) ranges from +0.002 to +0.021 on the holdout and from 0.000 to +0.022 in 2019 to 2025, with one seed carrying much of the mean, while the second difference, which removes how well each judge happened to train, is positive for every seed in 2019 to 2025. Only the judge with the base inputs held.

**Verdict.** A judge above OU learns a small part of when OU will be wrong that the null does not hold. Both the real-trained and the null-trained judge pick windows where OU does better, but the real-trained one picks no better than the null-trained one. From 2019 to 2025, OU's closure ranking on the half each judge rates best is 0.313 with the real-trained judge and 0.311 with the null-trained judge, against 0.267 on all windows. The null-trained judge gets there from what real data and the null share. OU's error grows with the gap and with the window's volatility, so both judges trust OU on calmer, less stretched windows, and on those $y$ is less noisy around $\hat c$, so the rank correlation rises with or without reversion. So the judge most likely bases its choice on what the null also has, OU's own bet (the gap $|\tilde Y_M|$, $\hat\phi$ and the predicted closure $\hat c$) and how far stretched and how volatile the window is, not on real structure. That fits the Dickey-Fuller comparison, where its lead is as large on the null.

</details>

## Limits

Daily data, one family of factor models, synthetic markets for the regime history, and development and test sets that differ in stocks, not only years. The judge's signal comes from the paired test, found in a logged search of 14 tries and run with the CNN judge only; the other architectures had only the standard test, which cannot see an effect this small. The full list is in the [discussion](https://thiesweel.github.io/residual-reversion/discussion.html#limits).

## Where to look

* The notebooks [Methods](notebooks/01_methods.ipynb), [The effect of regime history](notebooks/01b_effect_of_regime_history.ipynb) and [Assessing OU with networks](notebooks/02_assessing_ou.ipynb).
* [`residual_reversion/universe.py`](residual_reversion/universe.py), the point-in-time universe, rebuilt every day from the previous close, delisted stocks included.
* [`residual_reversion/factor_residuals.py`](residual_reversion/factor_residuals.py), the rolling PCA residuals for a changing universe.
* [`narrative/power_check.py`](narrative/power_check.py), the null test and its power on simulated markets with planted reversion.
* [`tests/`](tests/) and the `test_*.py` files next to the scripts, unit tests, and [`tests/test_readme_public_numbers.py`](tests/test_readme_public_numbers.py), which checks the numbers on this page against their results files.
* [References](https://thiesweel.github.io/residual-reversion/references.html), every work cited on these pages, with its DOI.
* Earlier work, including a regime-switching HMM on pair spreads that added nothing beyond fat tails, is in [`archive/`](archive/).

## How it was built

I finalized the codebase and ran the last experiments with Claude Code, in sessions I directed. The research questions, the designs, the decision rules fixed before each run, and the checks of every result are mine.

**Reproducing.**

```
pip install -e .
pytest tests narrative environment
```

The notebooks read the aggregate files in `results/` and are edited by hand. The notebook on the effect of regime history reads the files that `narrative/regime_history/run_paths.py` makes. The figures are drawn by `narrative/make_universe_figure.py` (from CRSP), `narrative/make_regime_history_figure.py`, and the functions `hero`, `plan`, `residuals`, `null_example`, `power`, `bounce` and `judge` in `narrative/showcase.py`, each with a save path. Rerunning the CRSP work needs a Wharton Research Data Services (WRDS) subscription (`scripts/wrds_download.py`).

## Data and licence

Wharton Research Data Services (WRDS) was used in preparing this project. This service and the data available thereon constitute valuable intellectual property and trade secrets of WRDS and/or its third-party suppliers. Data source: CRSP®, Center for Research in Security Prices, University of Chicago Booth School of Business. No CRSP data is included in this repository. The CRSP-based results can be reproduced only with a WRDS subscription.

Fama-French factors and portfolios come from the Kenneth R. French Data Library, pair prices and the VIX (`data/public/vix_daily.csv`) from Yahoo Finance.

Code is under the MIT licence (`LICENSE`). The previous README (26 November 2026) is kept as `archive/market_level/docs/README_v0.md`.
