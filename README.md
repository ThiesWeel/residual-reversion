# Where does mean reversion in US equity residuals survive a null? OU, PCA residuals and ML judges

*Thies Weel. Independent research on daily US stock data, 2000 to 2025. Contact [weel.thies@gmail.com](mailto:weel.thies@gmail.com).*

A classic statistical arbitrage recipe, from [Avellaneda and Lee (2008)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1153505), takes the part of a stock's move that common factors do not explain and bets that it comes back. It fits an Ornstein-Uhlenbeck (OU) model to the running total of that leftover. But an OU model can be fitted to anything, even pure noise. I wanted to know how much of that apparent return is real, and whether a network can tell in advance when the model will be wrong. This started as my accepted thesis proposal. The thesis route later closed, but I continued it on my own.

**Less than it looks.** Most of the apparent return to normal also shows up in a null test, a copy of the data where the direction of every move is random.

**What I found**

* Fitted on 60 days, the trading rule of Avellaneda and Lee accepts 77% of simulated random walks.
* OU ranks closing gaps only a little better on real stocks than in the null test, and the difference cannot be told apart from zero.
* The clearest effect is a small negative autocorrelation in the residual. It is about −0.02 from one day to the next, so roughly 2% of a move is undone.
* In a simulated market the same days give a different fit after a different past, because the PCA looks back a year.
* The networks I tried show no clear sign of finding reversion that OU misses.

**The story in six questions**

1. [Does a fit that reverts mean anything?](#1-does-a-fit-that-reverts-mean-anything)
2. [Does OU find more on real stocks than in the null test?](#2-does-ou-find-more-on-real-stocks-than-in-the-null-test)
3. [What does survive?](#3-what-does-survive)
4. [Does the model always see the same thing?](#4-does-the-model-always-see-the-same-thing)
5. [What could a network learn from?](#5-what-could-a-network-learn-from)
6. [Can a network predict when OU will be wrong?](#6-can-a-network-predict-when-ou-will-be-wrong)

<details markdown="1">
<summary>What I expected and what I found</summary>

| Expected | Found |
| --- | --- |
| A fit that reverts means reversion | 77% of simulated 60 day random walks pass the trading rule |
| OU ranks closing gaps better on real data | A little, but not clearly more than in the null test |
| The residual is pulled back over days to weeks | The clearest effect is a negative autocorrelation of about −0.02 from one day to the next |
| The same days give the same fit | In a simulated market, earlier history moves the fit |
| A classifier can learn where OU works | On a short window such as 60 days, a random walk and an OU process with a slow pull look alike, so those days alone cannot tell which it is. A much longer window could, if the pull stayed the same |
| A network adds skill | In the setups I tried, a network beat OU by even more in the null test, so what it added there is not reversion |

</details>

## The recipe being tested

The recipe of Avellaneda and Lee has three parts.

1. **Remove what the market explains.** A statistical method, principal component analysis (PCA), finds what stocks do together. What is left of one stock on a day is its **residual**. The factors are removed from ordinary daily returns, and what is left is turned into a log difference. I add these up day after day into a running total, and that total is what gets modelled.
2. **Model the residual as a spring.** An Ornstein-Uhlenbeck (OU) process is pulled back towards a level and pushed around by noise.
3. **Bet on the return.** When the residual is far from its level and the pull is fast enough, bet that it comes back.

```math
dX_t = \kappa\,(\mu - X_t)\,dt + \sigma\,dW_t \qquad\qquad X_{t+1} = \mu + \phi\,(X_t - \mu) + \varepsilon_{t+1}
```

$X_t$ is the residual added up over time, $\mu$ the level, $\kappa$ the strength of the pull and $\sigma$ the size of the noise. On the right is the same model in daily steps, which is what gets fitted. There $\phi$ is how much of the gap is still there a day later.

### What adding up does

Adding up has a price. A running total of pure noise is a random walk, which wanders off and often returns by luck, and a short fit reads that as a pull (step 1). Small errors add up too. If the average subtracted each day is slightly off, the total drifts.

<details markdown="1">
<summary>One difference from the original recipe</summary>

The original recipe has one more effect. It measures a stock's link to the factors on the same 60 days that it adds up, which forces the total to end at zero. [Avellaneda and Lee](https://www.math.nyu.edu/faculty/avellane/AvellanedaLeeStatArb20090616.pdf) call this an artifact themselves. My residual on each day uses only earlier days, so it avoids this one.

</details>

## 1. Does a fit that reverts mean anything?

Before trusting a fit on real stocks, I wanted to see what it does when there is nothing to find. So I simulated random walks, which have no pull at all, and fitted OU to 60 days of each. Avellaneda and Lee only trade a stock if the fit passes a screen. The fitted time to come back, $\tau = -1/\ln\hat\phi$, has to be under 30 days, which means $0 < \hat\phi < 0.967$. The 30 days are their choice. It is half of the 60-day window, so that the return they bet on is fast compared with the window it is estimated on. **77%** of the random walks passed it.

![The fitted value on 20,000 random walks, against the true value of 1](figures/landing_noise.png)

*The fitted $\hat\phi$ on 20,000 random walks of 60 days each. The true value is 1, which means no pull at all. The average fit is 0.91. The orange fits are below 0.967, so they pass the screen of Avellaneda and Lee and would be traded. The grey ones are above it and are rejected.*

Deeper &rarr; [How the random walks were simulated and fitted](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#the-trend)

So a fit that reverts on real data means little on its own, because noise gives the same thing. Every result needs something to compare against.

### The null test

So every result from here on is read against a **null test**. Take the real residuals and give every daily move of every stock a random sign. Each move keeps its size, so fat tails and calm and wild periods stay. The direction is gone, so nothing in the copy can come back. Everything after the PCA is then run again on the copy, and only what the real data shows beyond it counts.

<details markdown="1">
<summary>What the null test cannot tell apart, and sharper versions</summary>

| Property of the residuals                            | In the null test |
| ---------------------------------------------------- | ---------------- |
| Size of moves, volatility clusters, fat tails, jumps | kept             |
| Reversion and momentum                               | removed          |
| Difference between up and down moves                 | removed          |
| Large moves following falls                          | removed          |
| Stocks moving together on the same day               | removed          |

So a gap between real and null is not only reversion. The PCA also runs once, on the real data, so anything it creates itself counts as real too. Three sharper versions would separate these. None of them has been run.

* One random sign per day, shared by all stocks, keeps the moves stocks make together.
* A null that keeps the difference between up and down moves separates skew from reversion.
* Flipping the returns and running the PCA again puts what the PCA creates into the null as well.

[The full analysis of the null](https://thiesweel.github.io/residual-reversion/discussion.html#what-the-null-can-and-cannot-show)

</details>

### Checking the test itself

A test like this can fail in two ways. It can miss reversion that is there, and it can be biased when nothing is there. I checked both on simulated markets.

* **What it can miss.** I planted reversion in simulated markets. The test finds it 80% of the time only when it is strong, which here means a half life of about a week in a fifth of the stocks, making up about half of the movement of their residuals. Reversion only in stressed periods is never found. So weaker reversion could exist unseen.
* **Where it is biased.** In simulated markets where nothing reverts, OU still scores worse on the data than in the null test, and more so with longer fits. So the test is biased against finding reversion. The 252-day average that is subtracted from each return explains part of that bias, not all of it. Whether real data have the same bias is open.

Both checks are for OU's forecast of the next moves, a score that step 2 gives in its fold-out.

### Is it only a matter of settings?

<details markdown="1">
<summary>Would removing a trend help?</summary>

Adding the residuals up can leave a slow drift, while OU assumes a fixed level. Fitting a line and removing it looks like the natural fix. It makes things worse. On 60 days a line and a pull can explain the same wiggles, and 97% of random walks then pass.

</details>

<details markdown="1">
<summary>Would another window length or a standard test help?</summary>

I use 60 days because Avellaneda and Lee do. The fit is a regression of each day on the day before, and on a random walk ($\phi = 1$) its slope comes out too low on a window of $T$ days.

```math
\mathbb{E}[\hat\phi] - \phi \approx -\frac{5.4}{T} \qquad \tau = -\frac{1}{\ln\hat\phi}
```

At $T = 60$ pure noise typically gets $\hat\phi \approx 0.91$, a half life of about 7 days. The rule trades when $\tau < 30$ days, which is $\hat\phi < 0.967$, so noise passes easily. Changing the length trades one problem for another.

| Window | Bias in the slope | Real reversion caught by a unit root test | Bias of my own test, 0 is none |
| --- | --- | --- | --- |
| 60 days | about 0.09 | 22% | −1.18 |
| 116 days | about 0.05 | 57% | −3.39 |
| 160 days | about 0.03 | 83% | −4.57 |

The test column is for a half life of 6.6 days ($\phi = 0.9$). The last column is the bias described under *Checking the test itself*, counted in standard deviations of the null. A negative number means OU looks worse than it is. No length solves both.

This is the standard test for reversion, the Dickey-Fuller test, on simulated series where the true answer is known. A longer half life means slower reversion, and a higher line means the test catches it more often. Even reversion with a half life of about a week is caught only 22% of the time on a 60-day window. The dashed line is the false alarm rate, the 5% of pure random walks that the test wrongly calls reverting.

![How often the unit root test catches real reversion](figures/landing_df_power.png)

Used as a filter across all windows, the test passes 7.8% of the real ones and 6.9% of the null ones, so about 1 in 8 of the windows it passes can reflect real reversion. That number mixes all speeds of reversion. The test catches fast reversion more often, which is what I am mostly interested in, so the filter may do better there. I have not tested that separately.

</details>

<details markdown="1">
<summary>The tradeoff between bias and variance in the OU fit</summary>

A short window follows changes quickly, but the fit on it is noisy and biased. A long window is steadier, but it mixes in a past that may no longer apply.

```math
\text{bias} \approx -\frac{1+3\phi}{W} \qquad \text{variance} \approx \frac{1-\phi^2}{W}
```

Both shrink as the window $W$ grows, as long as $\phi$ stays the same. If $\phi$ drifts, a long window also lags behind, and then there is a best length in between. The longer the window, the more likely it is to mix different market periods, where the pull need not be the same. I have not measured this.

Avellaneda and Lee chose 60 days because it is about one earnings cycle. For the PCA they use 252 days, about a trading year, as a balance between having enough data and leaving out the distant past.

</details>

More detail in [why short windows fool the fit](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#the-trend), [what the unit root test can detect](https://thiesweel.github.io/residual-reversion/discussion.html#why-filtering-windows-does-not-help) and [what the PCA adds](https://thiesweel.github.io/residual-reversion/notebooks/01_methods.html#3-what-the-test-can-see).

## 2. Does OU find more on real stocks than in the null test?

Here the model is plain OU, with no network. Each window is 126 days. OU is fitted on the first 116 days and the next 10 are scored. Only windows that pass the screen of step 1 are used. The stocks were kept out of everything I developed on, and the period is 2019 on.

On the last fit day the residual sits at some distance from its average over the fit days. Call that distance the gap. OU says how much of each gap should close in the next 10 days. Ten days later I can see how much did close.

The question is whether OU gets the order right, so whether the gaps it expects to close most really do close most. The score for this is a rank correlation. It is 1 if the order is exactly right and 0 if the expected and the real order have nothing to do with each other.

| Score on data from 2019 on | | 95% interval |
| --- | --- | --- |
| Real stocks | 0.292 | 0.237 to 0.343 |
| Null test, the same stocks with random directions | 0.234 | 0.174 to 0.289 |
| Difference | +0.059 | −0.022 to +0.137 |

In the null test nothing can come back, and OU still scores 0.234. So most of the score on real data needs no reversion at all. Only the difference could be reversion, and it **cannot be told apart from zero**. Its 95% interval includes zero when stocks and months are both resampled.

![The edge of real stocks over the null test, with three ways of resampling](figures/landing_edge.png)

*The difference between real stocks and the null test, with its 95% range. The range says how much the difference could move with other data. Resampling only months or only stocks keeps it above zero. Resampling both, which is the honest version because both were drawn by chance, does not.*

<details markdown="1">
<summary>More numbers behind this step</summary>

* On the stocks I developed on, before 2019, the same difference was only +0.013.
* As a plain forecast of the next moves, OU beats all 19 copies of the null in 3 of 24 settings of window, horizon and trend, where chance gives about 1.2. It is below all of them in 10.

</details>

Deeper &rarr; [The test against the null](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#2-ous-prediction-does-slightly-better-than-the-null-on-screened-windows)

## 3. What does survive?

A slow pull is hard to find, so I looked at something simpler, the autocorrelation of the daily moves of the residual. It says how much of a move tends to be repeated or undone on a later day.

A move is partly undone over the next one or two days. The autocorrelation is −0.020 after one day, with a 95% interval of about −0.025 to −0.013, and −0.009 after two days. From the third day on it is about zero. So roughly 2% of a move is undone the next day.

![Autocorrelation of daily residual moves](figures/landing_autocorrelation.png)

*Left, the autocorrelation of daily residual moves at lags of 1 to 5 days, from closing prices and from midquotes. Right, the value at lag 1 by period. It was larger in 2000 to 2006 and has been flat since. The black bars are 95% intervals.*

This is the clearest effect I found, and it is not what the OU model describes. A steady pull towards a level would leave a small negative autocorrelation at every lag, fading slowly. Here it is gone after two days, which is too fast for an OU fit on 60 to 160 days to use.

It is also a known kind of effect. Short reversal in single stocks is well documented (Lehmann 1990; Jegadeesh 1990, see the [references](https://thiesweel.github.io/residual-reversion/references.html)). Measured from midquotes, about a fifth of it is bid-ask bounce.

Deeper &rarr; [What the signal is and is not](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#9-what-the-signal-is-and-what-it-is-not)

## 4. Does the model always see the same thing?

So far the residual was taken as given. But the model never sees the raw stock, only what is left after the PCA, and the PCA learns from the past 252 days. So the same days could give a different fit after a different past. To test that I made a simulated market, gave one stock different histories followed by identical days, and fitted OU to those days. The fitted pull still differed.

![The fitted pull on identical days after different histories](figures/landing_history.png)

*The fitted $\hat\phi$ of one stock on identical days. Each blue line follows a different earlier history. The PCA has seen a different past in each, so it estimates different factor loadings, leaves a different residual and OU gets a different fit. The black line is OU on the true residual, which only a simulation knows.*

<details markdown="1">
<summary>How the history experiment works and what it shows</summary>

I simulated 300 stocks driven by 18 factors, each with a pull planted in it. Then I made 40 histories of 350 days out of random blocks of calm, stress (the market moves three times as much) and rotation (stocks move to another industry). Every history continues with the same 400 days, with the same factors and the same shocks. On each day the residual comes from the same rolling PCA over the past 252 days, and OU is fitted on the last 116 days.

* **Left of the first dashed line** the fit still contains days from the histories, so the lines should differ.
* **Right of it** the fit uses identical days only, and the lines still differ. The PCA still looks back into the histories.
* **At day 368** the last history day leaves the PCA window and the lines meet. Ordinary estimation noise would not stop on that day, so the difference comes from the PCA's memory.

Across all stocks the difference between histories is about a fifth of the fit's own sampling noise (0.008 against 0.045). The average over stocks hides it, because history pushes some stocks up and others down. The picture is the same without a planted pull.

</details>

Across all stocks the effect is small, about a fifth of the fit's own sampling noise. This is one simulation, and I have not measured how large the effect is in real markets.

What it means for the rest is that a fitted number does not mean the same thing on every date. The same $\hat\phi$ can come from a different residualization, depending on the path the market took.

Deeper &rarr; [The regime history experiment](https://thiesweel.github.io/residual-reversion/notebooks/01b_effect_of_regime_history.html)

<details markdown="1">
<summary>Bias and variance of the PCA residual</summary>

The residual is only an estimate. The loadings come from the past $L$ days, with $K$ factors and $N$ stocks. If the loadings stay put there is no bias, and the error has roughly this variance, where $\sigma^2$ is the variance of the true residual.

```math
\operatorname{Var}(\hat e_t - e_t) \approx \sigma^2 \left( \frac{1+K}{L} + \frac{K}{N} \right)
```

If the loadings drift as a random walk with daily step variance $q$, the estimate lags behind. That error depends on where the loadings have been, which is the path dependence. It adds about $K q \sigma_f^2 L / 3$, where $\sigma_f^2$ is the variance of a factor. A short window is noisy and a long one lags, so there is a best length.

```math
L^* = \sqrt{\frac{3\sigma^2 (1+K)}{K q \sigma_f^2}}
```

With the drift calibrated to CRSP and volatilities from my simulated market, $L^*$ is about 300 days, and the curve is flat from 250 to 500. This is a rough estimate that I have not tested. The formula for stable loadings did match a simulation.

</details>

## 5. What could a network learn from?

My original plan was a neural network that picks the windows where OU can be trusted. Two things stand in the way.

The first is that there is no correct answer to learn from. Nobody observes whether a stretch of days really had a pull, and on 60 days a random walk and a slow pull look alike (step 1). A label computed from the window does not help, because the network then only learns to repeat that calculation. My proof of concept did exactly that. It scored very well, and what it had learned was the formula behind its own label.

The second is step 4. A network can learn an *absolute* rule, that a window which looks like this can be trusted. But if the past changes what a number means, such a rule may not carry over from one period to the next.

### A relative rule

A *relative* rule asks something else. Take only features measured after the PCA, such as the fitted pull and the noise level. The model has been working with them at certain values, so how have they changed since? What a level means depends on the past the PCA has seen, but the change since the model last worked might still say something. That is why I think a learned judge is still worth a try.

This is a concept I worked out, not a tested result. Part of a change can also come from old days leaving the PCA window, so it does not fully escape the path dependence.

What can be observed is how wrong OU turned out to be afterwards. Step 6 uses that.

Deeper &rarr; [How the research changed](https://thiesweel.github.io/residual-reversion/discussion.html#how-the-research-changed)

## 6. Can a network predict when OU will be wrong?

I tried two kinds of network. The first predicts the closing of the gap directly, in place of OU. It beats OU's prediction, but by as much or more in the null test, so what it adds is not reversion.

The second kind is a judge. Ten days after each window I can see how wrong OU's prediction was. That is a target which is observed, and which the network cannot recompute from its own input. A judge predicts it. It only counts if it does better on real data than its copy does in the null test.

* **Can the judges learn at all?** On a simulated market where OU's accuracy really switches and the inputs show it, the same networks beat the null (green in the picture). So finding nothing on real data does not come from networks that cannot learn.
* **On real data** they do about as well in the null test as on real data (blue, left).
* **A sharper test** trains one judge on real data and one on the null, and scores both on the same real windows. It finds a very small edge, +0.004 to +0.006 in three data sets outside the search (right). I found it on the twelfth of fourteen logged tries. Across five training runs it ranges from 0.000 to +0.022, so it is as small as the training noise.
* **For picking windows it adds nothing.** On the half of the windows a judge trusts most, OU scores 0.313 with the judge trained on real data and 0.311 with the one trained on the null, against 0.267 on all windows.

![Judges compared with the null, and the paired test](figures/landing_judges.png)

*Left, real minus null for four kinds of judge, with 95% intervals. Green is the simulated control, where there is something to learn, and blue is real data. Right, the sharper test in three data sets outside the search.*

The [relative rule](#a-relative-rule) has not been tested in that form. The closest test written up here gave the judge extra signals, among them how far the factor structure had shifted. With all extra signals together the edge looked larger on the data I developed on. **On new years it was gone.**

![The extra signals look useful in development and not on new years](figures/landing_extra_signals.png)

*What real data teach the judge beyond the null test, with 95% ranges. Grey is the judge with extra signals on the data I developed on. Orange is the same judge on new years. Blue is the judge with the basic inputs on new years, the small edge of the sharper test.*

Deeper &rarr; [The judges and the paired test](https://thiesweel.github.io/residual-reversion/notebooks/02_assessing_ou.html#5-no-judge-beats-the-null)

## What I would test next

* **A residualization I can trust**, before any model on top. One candidate is an ETF against its holdings, where the link between the parts is known and not estimated.
* **Sharper nulls**, first one random sign per day shared by all stocks, to separate moves that stocks make together from reversion in one stock.
* **Fast reversion only**, with a half life under 10 days and the rule fixed in advance. First OU alone against the null, then planted reversion in simulations, and only then a network.
* **The relative rule** of step 5.
* **A simple OU trade after costs**, real against null. This has not been run.

## How the tests were set up

* The rule for what counts as a result was fixed before each test. The history experiment is an illustration and had none.
* The stocks of the final test were kept out of all development.
* Every try in the network search was logged before it ran, including the ones that failed.
* I tested the test itself on simulated markets, for what it can miss and for bias (step 1).
* The data are about 1,000 large US stocks a day, with delisted stocks included, so no result is flattered by survivors.
* Every claim here is for large US stocks, daily data and one family of factor models.
* Intervals on this page are 95%. The full write-up still reports 90% intervals.

## The whole argument

I keep every question, decision and rejected idea of this project in a graph, with ClaimGraph, a small tool I built.

[![The argument of this project as a graph](figures/landing_claimgraph.png)](https://thiesweel.github.io/ClaimGraph/?g=argument)

**[Walk through the argument](https://thiesweel.github.io/ClaimGraph/?g=argument)**

[**Full write-up**](https://thiesweel.github.io/residual-reversion/writeup.html) · [Discussion](https://thiesweel.github.io/residual-reversion/discussion.html) · [Code](https://github.com/ThiesWeel/residual-reversion)

**Reference.** Avellaneda, M. and Lee, J.-H. (2008). Statistical arbitrage in the US equities market. Working paper, [SSRN 1153505](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1153505). Published 2010 in *Quantitative Finance* 10(7), 761 to 782. [doi:10.1080/14697680903124632](https://doi.org/10.1080/14697680903124632)

<small>Wharton Research Data Services (WRDS) was used in preparing this project. This service and the data available thereon constitute valuable intellectual property and trade secrets of WRDS and/or its third-party suppliers. Data source: CRSP®, Center for Research in Security Prices, University of Chicago Booth School of Business. No CRSP data is included in this repository.</small>
