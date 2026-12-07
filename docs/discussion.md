# Discussion

## What the results tell us

Three results, with three levels of confidence.

* **OU's closure prediction beats the null.** On the test period (other stocks, from 2019) it ranks real spreads better than the null by +0.059, but on the development data (2000 to 2018, the stocks used to build the setup) only by +0.013. Something in the signs of real residual moves helps OU, and it is small.
* **Networks add nothing beyond the null.** A CNN and a TCN rank closure better than OU, but by as much or more on the null, where reversion is removed. What they learn is how big OU's bet is and in which market states gaps close more overall, not reversion.
* **A judge of OU's error learns a little from real data.** A network trained on real data ranks how wrong OU will be slightly better than the same network trained on the null, when both are scored on the same real windows. The gain, +0.004 to +0.006 on a rank correlation of about 0.25, held on unseen stocks and in two unseen periods. It is too small to pick better windows.

### Weak signal, or a test that cannot see it?

These are different conclusions, and the experiments separate them only in part.

* **The tests could see an effect of moderate size, in our synthetic markets.** Planted steady reversion is found 80% of the time from an OU share of about 0.5 after PCA. On a synthetic market where OU's accuracy switches with market volatility, every judge passes, on fewer windows than the real development data. So, at least in our synthetic markets, the tests can see steady reversion and switches as clear as in the control, and finding nothing on real data is evidence that effects of that kind are absent. Real markets are noisier and less regular than our synthetic ones, so this holds only as far as the synthetic markets resemble them.
* **Sample size is not what limits us.** On 2019 to 2025, with 61,440 windows, the paired test $d = \rho(R, a) - \rho(N, a)$ is measured to within about $\pm 0.0015$. Here $a = |y - \hat c|$ is OU's error on a window, $\rho$ the rank correlation, and $R$ and $N$ the judges trained on real data and on the null, both scored on the same real windows. An effect large enough to matter for trading would stand out clearly.
* **What the tests cannot rule out.** In the same synthetic markets, the tests miss reversion below an OU share of about 0.5 and reversion that switches on only in stressed periods (never found after PCA, even when planted), so such reversion could exist in real data unseen. The stress case is lost in the residualization itself. On the true residual it is found from an OU share of about 0.8, after the PCA never. That fits the regime history notebook, where what the PCA removes depends on the market's recent path, and a stressed period is exactly when that path changes most. Beyond that, the judges never saw information such as the stock's factor loadings, order flow or news.
* **The target is noisy by construction.** OU's error on a window is dominated by the noise of the next 10 days, so even a perfect judge of the expected error would rank it only partly.

Our reading is a weak signal, with the residualization's dependence on the market's path adding noise that no judge on the window can remove.

## Competing explanations

|     | Observation                                                   | Explanations we cannot yet separate                                                 | Test that would separate them                                                                       |
| --- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| 1   | OU's closure prediction beats the null                        | reversion, asymmetry between up and down moves, or common daily moves across stocks | a flip that keeps common daily moves, and a null that keeps the asymmetry between up and down moves |
| 2 | The gap is larger on the test period than on development data | the years from 2019 (for example COVID), or the test stocks | the development stocks scored in the test years, and the gap by year |
| 3   | Networks beat OU, equally on the null                         | they learn the size of OU's bet and the market's state                              | settled                                                                                             |
| 4 | The paired test finds a small signal | reversion, asymmetry between up and down moves, common daily moves, or momentum | the paired test with the two nulls of row 1 |
| 5   | OU's fit depends on the market's path                         | the PCA's memory, or estimation noise                                               | settled                                                                                             |

**How each test would decide.**

1. **Three alternatives, three tests.**
    * **Momentum** pushes the other way. Reversion makes a stretched spread move back, so OU's predictions come true. Momentum makes it keep moving away, so they fail. The null removes both, so real minus null only shows which one is stronger. On real data OU does better than on the null (+0.059), so at a 10-day horizon reversion wins. That does not mean momentum is absent. A mix of strong reversion and some momentum would give the same small positive number. There is a hint of a slow, persistent drift at longer horizons. When OU is fitted on a full year and forecasts 21 days ahead, real data does worse than the null (−0.051). Possible reasons are factor returns leaking into the residual, residual momentum, or a stock's fair level changing over the year. We have not tested which.
    * **Common daily moves across stocks** are tested by a date-shared flip, which gives every stock the same random sign on a given day. It still removes all dependence over time, but keeps stocks moving together on the same day. If the gap of +0.059 stays, co-movement does not explain it.
    * **Asymmetry between up and down moves** (skew, and the leverage effect, where large down moves are followed by larger moves) changes how the size of the gap evolves, and our target uses absolute gaps. Only a null that keeps that asymmetry while removing the dependence over time can separate it from reversion. Such a null keeps every move's size, as now, but draws each sign from a fitted probability instead of a coin flip. The probability that a move is down depends on its own size, which keeps the skew (large moves are more often down), and on the size of the next move, which keeps the leverage effect (a down move is followed by a larger one). The probability would be estimated on the real residuals, for example by a logistic regression. Given the sizes, the signs are then drawn independently of each other, so a sign no longer depends on earlier signs, and reversion and momentum are gone. The probability must not be conditioned on earlier signs, or it would learn the reversion.
2. **Years or stocks.** Score the development stocks on 2019 to 2025. If their gap is also near +0.059, the later years are different. If it stays near +0.013, the 110 test stocks happened to revert more. The judge study already gives an indication. On the development stocks in 2019 to 2025, with a slightly different window build but the same design and screen, OU's closure skill is 0.267 on real data and 0.245 on the null, a gap of +0.022. That suggests part of the jump comes from the later years and most from the test stocks or from chance, since the test set is small (3,478 windows). A candidate for the year effect is COVID. The test years hold the crash and fast rebound of March 2020 and the rate shock of 2022, when many spreads stretched far and closed again within weeks, which is what OU's closure prediction rewards. A breakdown of the gap by year would show whether 2020 carries most of it. We have not run it.
3. **Settled.** The networks never saw dates, but their market-wide volatility input is the same for all stocks on a day, so it tells them the market's state. To measure how much of their edge comes from that, we kept the trained networks and their predictions of the normal closure as they were, and changed only the outcome we score them against. From each window's realised closure we subtracted the average closure of all windows on the same day, which removes what all stocks share that day, and looked at how much of the edge over OU remained. It halved, on real data and on the null alike ([Assessing OU](notebooks/02_assessing_ou.ipynb), section 3; the check is `demeaned()` in [`narrative/cnn_crsp/check_t2.py`](https://github.com/ThiesWeel/residual-reversion/blob/main/narrative/cnn_crsp/check_t2.py)). So about half of what the networks add is knowing in which market states gaps close more overall, and the rest works just as well without reversion. We did not retrain the networks on the adjusted outcome.
4. **The judge's small signal has the same alternatives as point 1.**
    * **What the paired test measures.** A judge is a network that predicts how wrong OU will be on a window. We train one judge $R$ on real data and one judge $N$ on the null, score both on the same real windows, and compare how well each puts the windows in order of OU's actual error, $d = \rho(R, |y - \hat c|) - \rho(N, |y - \hat c|)$, with $\rho$ the rank correlation. The real-trained judge orders them slightly better, $d$ = +0.004 to +0.006.
    * **Why that is not yet reversion.** The real-trained judge saw everything that lives in the signs of the moves, and the null-trained judge saw none of it. Its edge could come from reversion, from asymmetry between up and down moves, from common daily moves, or from momentum.
    * **Momentum cannot be ruled out here.** In point 1 the sign of the effect ruled out momentum, because momentum would make OU look worse, not better. That argument does not carry over. The judge predicts the size of OU's error, not whether a gap closes, and momentum could make those errors more predictable too.
    * **What the two new nulls would show.** Rerunning the paired test with the date-shared flip tests whether common daily moves carry the edge. Rerunning it with the null that keeps the asymmetry between up and down moves tests whether that asymmetry carries it.
    * **What would remain.** If the edge survives both nulls, it comes from dependence between signs over time. That is reversion or momentum, and none of these tests can tell the two apart.
5. **Settled.** In the [regime history notebook](notebooks/01b_effect_of_regime_history.ipynb), on synthetic markets whose last 400 days are identical in every history, a stock's fit still differs between histories, and the difference ends exactly when the earlier blocks leave the PCA's 252-day windows. Estimation noise would not end on that day, so it is the PCA's memory.

We do not read any of the positive results as confirmation of reversion until rows 1 and 4 are settled, and for the judge even then only as dependence between signs over time, reversion or momentum.

## What the null can and cannot show

### What exactly is flipped

The flip happens after the residualization and before everything else.

1. **The PCA runs on the real returns.** The factors and each day's residual move are estimated as usual. We never flip returns and re-estimate the PCA.
2. **Every residual move is flipped.** Each daily residual move of each stock, over the whole history, gets an independent random sign. That includes the fit days and the scored days.
3. **Everything after it is rebuilt from the flipped moves.** Spreads, windows, filters and screens, OU's fit on the 116 fit days, the scoring on the next 10 days, and the networks' training and scoring.
4. **The judges' signals are mixed.** The spread and OU's own fit come from the flipped series. The signals from outside the model and from the residualization describe the market and the PCA, so they come from the real data on both sides.

So the null asks whether the direction of the residual moves matters for OU, given the residuals as the PCA built them. It does not ask what would happen if the returns themselves had no direction, which would need flipped returns and a new PCA.

This has a consequence. The flipped series is a set of residuals that no PCA would have produced from any returns, and the residualization is not neutral. The PCA is re-estimated every day on a moving window, so a little factor return leaks into a residual and is taken out again a few days later, which can make the residual move out and back. That is reversion created by the estimation, not by the stock. Our null removes it along with any reversion in the market, so real minus null counts it as reversion. We do not know how large this part is. The regime history notebook shows how much the PCA's memory moves a fit, and the unexplained mean $z$ of −1.04 below is a further hint that the PCA affects the signs.

A cleaner null would flip the returns and rerun the whole residualization, so that the PCA's artifacts appear in the null too. A sign per stock and day on the returns would destroy the factors themselves, because stocks would no longer move together, so the flip would have to be shared by all stocks on a day. It is expensive, since the PCA is re-estimated every day for every draw, and we have not run it.

### What the flip keeps and what it removes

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
2. **Mean reversion.** Consistent with the results, but not identified. The null cannot tell it apart from the other parts of directional structure, and reversion and momentum partly cancel, so if momentum is present the measured effect understates the reversion.
3. **Nonlinear predictability.** No evidence. The networks add nothing beyond what they also find on the null.
4. **Economically exploitable predictability.** Not tested. No result here includes costs, and the judge does not pick better windows.

### How far the theory carries

We framed the test as a Monte Carlo test with random signs, as in the wild bootstrap (Davidson and Flachaire 2008). That paper does not validate our test. Its result concerns regression $t$-statistics with independent errors that are symmetric around zero. Our moves are residuals of a rolling, cross-sectional PCA, they are dependent across stocks and days, and their sign can depend on the previous move. The flip is an exact randomization test only under joint conditional sign symmetry. With $\mathbf{s}$ the signs of all moves and $\mathbf{m}$ their sizes, it needs

$$P(\mathbf{s} \mid \mathbf{m}) = P(D\,\mathbf{s} \mid \mathbf{m})$$

for every diagonal matrix $D$ of independent $\pm 1$ entries. That is stronger than zero-mean moves, and stronger than each stock being symmetric on its own. Dependence in the data does not by itself break the test. What matters is whether the joint distribution of the signs is unchanged by the flips we sample, and we have not shown that it is.

Two further limits of the current design.

* **The negative $z$ is not yet explained.** With no reversion planted, the estimated residual scores below the null on average (mean $z$ of −1.04). This is consistent with a conservative test, but a mean $z$ does not show a conservative rejection rate. The PCA may add departures from sign symmetry, building spreads and windows may add finite-sample effects, or the simulated markets and the null may not match in their joint dependence. The check is to run the flip before and after the PCA on the same simulated markets, measure the sign balance and the sign dependence across stocks and days, and count how often the test rejects at several nominal levels.
* **Nineteen draws are coarse.** With $B = 19$ the test is valid at 5% under exchangeability, but no $p$-value below 0.05 can be told apart, and the null's spread, and so every $z$, is estimated from 19 values. For the networks, each draw also mixes the variation of the null with the variation of training. A final analysis would use 999 draws and repeat training within draws.

The paired test of the judges (point 4 above) gives about 0 on one synthetic market without reversion. Its second difference would still need its own null distribution and calibration on several synthetic markets before it carries more weight.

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

The most important next experiment is a better-controlled null, not a better network. In order.

1. **Check joint sign symmetry and explain the negative $z$.** Run the flip before and after the PCA on the same simulated markets, measure the sign balance and the sign dependence across stocks and days, and count rejections at several nominal levels. Everything else rests on whether the flip is valid for our residuals.
2. **A date-shared flip**, and a flip shared within industry clusters, on all three questions (OU's forecast skill, the closure ranking and the judges). It is cheap and reuses the whole pipeline. The outcome reads as follows.

| Outcome | Reading |
|---|---|
| Both nulls give similar results | same-day sign alignment across stocks does not drive the result |
| The per-stock flip gives the larger effect | removing common directional structure matters |
| The date-shared flip gives the larger effect | the same-day sign pattern interacts with the temporal structure, which needs its own investigation |

3. **A date-shared flip of the returns, with the PCA rerun** on every draw. Its null contains the PCA's own artifacts, so real minus null no longer counts reversion created by the estimation. It is the most expensive of these steps.
4. **A null that keeps the asymmetry between up and down moves**, by drawing each sign from a probability that depends on the size of the move and of the next move, never on earlier signs (point 1 above). A null that conditions on earlier signs would bring reversion back, so what it conditions on must be chosen with care. The closure ranking and the paired test of the judges are rerun under it.
5. **More draws and separated training noise**, once the null is settled. Hundreds to thousands of draws for the null's spread and for comparing nulls, and repeated training within each draw for the networks. More draws do not fix an invalid null.
6. **The judge as a risk filter in a simple trade**, after costs, real against null. It decides whether the small signal has economic value.

The first four decide what the closure result is. Only then is it worth asking whether it pays.
