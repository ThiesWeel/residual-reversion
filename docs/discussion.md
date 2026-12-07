# Discussion

This page says what the results do and do not show, what else could explain them, what we learned on the way, and what we would test next.

## What the results tell us

Three results, with three levels of confidence.

* **OU's closure prediction beats the null.** It ranks real spreads better than the null on the test period (+0.059), but much less on the development data (+0.013). Something in the signs of real residual moves helps OU, and it is small.
* **Networks add nothing beyond the null.** A CNN and a TCN beat OU's prediction of closure, but by as much or more on the null. What they add is the size of OU's bet and the dates, not reversion.
* **A judge of OU's error learns a little from real data.** The paired test finds +0.004 to +0.006 in three samples the search never touched. It is real and too small to pick better windows.

### Weak signal, or a test that cannot see it?

These are different conclusions, and the experiments separate them only in part.

* **The tests could see an effect of moderate size.** Planted steady reversion is found 80% of the time from an OU share of about 0.5 after PCA. On a synthetic market where OU's accuracy switches with market volatility, every judge passes, on fewer windows than the real development data. So for steady reversion, and for switches as clear as in the control, finding nothing is evidence that they are absent.
* **Sample size is not what limits us.** On 2019 to 2025 the paired test measures $d$ to within about $\pm 0.0015$. Effects of the size a trader would care about would be clearly visible.
* **What the tests cannot rule out.** Reversion below an OU share of about 0.5, reversion that switches on only in stressed periods (never found after PCA, even when planted), and information the judges never saw, such as the stock's factor loadings, order flow or news.
* **The target is noisy by construction.** OU's error on a window is dominated by the noise of the next 10 days, so even a perfect judge of the expected error would rank it only partly.

Our reading is a weak signal, with the residualization's dependence on the market's path adding noise that no judge on the window can remove.

## Competing explanations

| Observation | Explanations we cannot yet separate | What would separate them |
|---|---|---|
| OU's closure prediction beats the null | reversion, or momentum, skew, the leverage effect and same-day sign alignment, which the null also removes | a date-shared flip, then a null that keeps the conditional asymmetry of the signs |
| The gap is larger on the test period than on development data | the years from 2019, or the test stocks | the development stocks scored in the test years |
| Networks beat OU, equally on the null | they learn the size of OU's bet and the dates, not reversion | already shown, about half the edge ranks dates |
| The paired test finds a small signal | real structure in OU's errors, or another sign asymmetry the two judges learn differently | the paired test on a null that keeps skew |
| OU's fit depends on the market's path | the PCA's memory, or estimation noise | shown on synthetic markets with identical days, the effect is the PCA's memory and ends exactly when the blocks leave its windows |

We do not read any of the positive results as confirmation of reversion until the first row is settled.

## What the null can and cannot show

### What the flip keeps and what it removes

The null gives every daily residual move of every stock an independent random sign. That is a strong intervention, and it removes more than reversion.

| Property of the residuals | Our null (a sign per stock and day) | A date-shared flip (one sign per day) |
|---|---|---|
| Size of every move, volatility clustering, fat tails, jumps | kept | kept |
| Temporal dependence in the signs (reversion, momentum) | removed | removed |
| Skew of daily moves | removed | removed |
| Leverage effect (down moves followed by larger moves) | removed | removed |
| Same-day sign alignment across stocks | removed | kept |

So real minus null measures **all directional structure** beyond the sizes of the moves, at once. Reversion is one part of it. Momentum, skew, the leverage effect and the alignment of signs across stocks on the same day are the others.

Real minus null is therefore evidence for four claims to very different degrees.

1. **Directional structure.** Shown, and small.
2. **Mean reversion.** Consistent with the results, but not identified. The null cannot tell it apart from the other parts of directional structure.
3. **Nonlinear predictability.** No evidence. The networks add nothing beyond what they also find on the null.
4. **Economically exploitable predictability.** Not tested. No result here includes costs, and the judge does not pick better windows.

### How far the theory carries

We framed the test as a Monte Carlo test with random signs, as in the wild bootstrap (Davidson and Flachaire 2008). That paper does not validate our test. Its result concerns regression $t$-statistics with independent errors that are symmetric around zero. Our moves are residuals of a rolling, cross-sectional PCA, they are dependent across stocks and days, and their sign can depend on the previous move. The flip is an exact randomization test only if the signs are exchangeable given the sizes of the moves, and we have not shown that.

Three further limits of the current design.

* **The null is conditional on the residualization.** We flip the residual moves after the PCA. We do not re-estimate the PCA on flipped returns. This answers whether the directional structure of the residuals matters, given how they were built.
* **The negative $z$ is not yet explained.** With no reversion planted, the estimated residual scores below the null on average (mean $z$ of −1.04). This is consistent with a conservative test, but it does not show that the rejection rate is conservative. The null may remove useful structure beyond reversion, the PCA may add asymmetry, or the null distribution may be miscalibrated. We would check this on simulated markets with known dependence before correcting anything.
* **Nineteen draws are coarse.** With $B = 19$ the test is valid at 5% under exchangeability, but no $p$-value below 0.05 can be told apart, and the null's spread, and so every $z$, is estimated from 19 values. For the networks, each draw also mixes the variation of the null with the variation of training. A final analysis would use 999 draws and repeat training within draws.

The paired test of the judges is a predictive comparison. It asks whether training on real data rather than the null helps rank OU's errors on real data. It is not by itself a randomization test of reversion. It gives about 0 on one synthetic market without reversion, but its second difference would need its own null distribution and calibration on several synthetic markets before it carries more weight.

## Robustness and generalizability

**Tested.** The number of factors ($k$ = 6, 18 and 50, and the market alone), 16 residualizations for the rankings, fit windows from 30 to 252 days, horizons of 1, 5 and 21 days, five architectures (CNN, TCN, GRU, transformer, boosting), several input sets and screens, and three periods (development, 2019 to 2025, 1985 to 1998).

**Not tested.** Small caps, ETFs, futures or other asset classes, intraday data, other OU estimators (maximum likelihood, a Kalman filter), a PCA window other than 252 days, the networks' hyperparameters and the training window.

**What we expect.** The path dependence of the residual is mechanical, so it should hold for any rolling estimator and any universe. The size of the reversion is likely specific to the universe. Small caps tend to revert more and cost more to trade, so the conclusion there could differ in both directions.

## Economic relevance

A judge of OU's error matters if it changes what a trader does. It could size positions inversely to the predicted error, filter out windows where OU is likely wrong, or stop a strategy whose model has gone stale. The judge we found does not do that yet. On the half of the windows each judge rates best, OU's skill is 0.313 with the real judge and 0.311 with the null judge.

The test that would decide it is a simple OU trade, sized or filtered by the judge, after costs, on real data against the null. We have not run it.

## How the research changed

* **The proof of concept looked too good.** The first CNN predicted whether a local OU model was admissible with an AUC of 0.987. Its label turned out to be an exact function of the z-scored window the CNN was given, and 27% of pure 126-day random walks passed the label's threshold. The network recomputed its label from its input instead of predicting anything. Since then every target is scored out of sample, and every result against a null.
* **Fama-French factors gave way to PCA.** Neither has a ground truth. PCA is the standard in statistical arbitrage, and it let us test the choice of $k$ directly.
* **A probabilistic target was dropped.** A forecast score (CRPS) failed its positive control on synthetic data, because it mixes reversion with how well the variance is fitted. The closure target replaced it.
* **Regime-switching models added only fat tails.** The HMMs beat Gaussian errors but never beat fat-tailed ones, so we archived them.
* **Eleven judges failed before the paired test.** The paired test asks a different question. We checked first that it gives about 0 on a market without reversion, and confirmed it on unseen stocks and two unseen periods, but it was still found after a search.
* **The decision that changed the conclusions most** was reading every result against the null. Without it, a fitted OU looks strongly reverting on almost any spread. 77% of 60-day random walks look mean reverting to a plain fit.

## Three weaknesses

1. **The positive results are small, and one was found after a long search.** The paired test was try 12 of 14, and its holdout check passed only by a hair. Two looks at new years decided it.
2. **The null removes all directional structure at once, and its theory does not fully carry over.** It removes momentum, skew, the leverage effect and same-day sign alignment along with reversion, and the wild bootstrap's guarantees assume independent, symmetric errors that our PCA residuals are not. Until the alternative nulls are run, we cannot call the closure result reversion.
3. **The synthetic markets are much cleaner than real data.** The power checks and the judges' control are upper bounds on what the tests can see in real markets.

## What we would test next

In order of information gained per unit of effort.

1. **A date-shared flip**, and a flip shared within industry clusters. Both are cheap and reuse the whole pipeline. If the closure result survives a null that keeps same-day sign alignment, that alignment does not explain it.
2. **Why the real residuals score below the null** when nothing is planted. Simulated markets with known dependence (cross-sectional shocks, skew, leverage) show which of them moves the null, before any correction.
3. **A null that keeps the conditional asymmetry of the signs**, by modelling the probability of an up move given the previous moves and the volatility state, and removing only the dependence that reversion needs. This is the hardest step, because a null that keeps every conditional dependence also keeps reversion, so what it conditions on must be chosen with care.
4. **More draws and separated training noise.** 999 draws for the final tests, and repeated training within each draw for the networks.
5. **The judge as a risk filter in a simple trade**, after costs, real against null. It decides whether the small signal has economic value.

The first three come first because they decide what the closure result is. Only then is it worth asking whether it pays.
