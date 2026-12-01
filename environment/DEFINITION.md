# Environment change as a warning for OU failure: definitions

*Fixed 2026-11-26, before any result of this study was looked at. Changes after that are listed at the bottom with their reason and date.*

Everything for this study lives in `environment/` so it can be removed as one folder. It reads the package `residual_reversion` but the package does not read it.

## Question

Per stock: once an OU model has been forecasting the residual spread well, does a change in the stock's environment, measured on raw data that no residualization touches, warn that the OU model is about to fail?

## Spread and daily OU forecast

* Residuals $\Delta Y_{i,t}$: the main method, two stage rolling PCA with $k = 18$ (`outputs/crsp/residuals_daily_k18.pkl`).
* On each day $d$, for each stock with 60 finite residuals ending at $d$: fit the AR(1) $Y_j = a + b\,Y_{j-1} + e_j$ on the cumulative residual (as `residual_reversion/dependence.py`). For $0 < b < 1$ the forecast of the move over the next $H = 5$ days is $(1 - b^H)(m - Y_d)$ with $m = a / (1 - b)$; otherwise the forecast is 0, the random walk.
* Errors, known on day $d + H$: $e^{OU}_d = (\text{move} - \text{forecast})^2$ and $e^{RW}_d = \text{move}^2$.

## Skill

On day $t$ only forecasts made on days $d \le t - H$ are resolved. Over the last $L$ resolved forecasts:

$$S_L(t) = 1 - \frac{\sum_d e^{OU}_d}{\sum_d e^{RW}_d}$$

$S_L > 0$ means OU beats the random walk. $S_{126}$ is the performance level, $S_{21}$ the recent performance. A value needs at least 90% of its $L$ forecasts finite.

## Episodes

* **Threshold** $\theta$: the 90th percentile of $S_{126}$ over all eligible stock days up to 2014-12-31.
* **Start** $s$: an eligible day on which $S_{126}$ crosses $\theta$ from below, for a stock not in an episode.
* **Reference window**: the days $s - 125 \dots s$, the period over which OU performed.
* **At risk**: from $s + 26$ on, so that $S_{21}$ is built only from forecasts made after the start.
* **Failure** (the end): the first at risk day with $S_{21} < -0.25$, OU error 25% above the random walk.
* **Censored** (the end without failure): the stock leaves the universe or its skill is undefined, 252 days after $s$, or the end of the data.
* After an end the stock can start a new episode at its next crossing.

## Rows and label

* Rows: at risk days $t = s + 26, s + 31, \dots$ before the end (every 5th day).
* Label $y = 1$ if the episode fails within $(t, t + 10]$, $y = 0$ if it is still running at $t + 10$. Rows censored within 10 days without failure are dropped.

## Features (environment), z scored against the stock's own reference window

For each feature $f$: $z(t) = (f(t) - \mu_{ref}) / \sigma_{ref}$, with $\mu_{ref}, \sigma_{ref}$ over the reference window ($\sigma_{ref}$ floored at 1% of $|\mu_{ref}|$ plus $10^{-8}$; $z$ clipped to $\pm 10$).

**A. Stock raw data** (CRSP `dsf_v2`; independent of the residualization)

| name | definition |
|---|---|
| rv5, rv21 | $\sqrt{\text{mean } r^2}$ of raw returns over 5 and 21 days |
| range5 | Parkinson: $\sqrt{\text{mean} (\ln H/L)^2 / (4 \ln 2)}$ over 5 days |
| dvol5 | log mean dollar volume (price times volume) over 5 days |
| turn5 | log mean turnover (volume over shares outstanding) over 5 days |
| spread5 | mean relative quoted spread $(ask - bid)/mid$ at the close over 5 days |
| amihud21 | log mean $|r|$ / dollar volume over 21 days |
| overnight21 | share of absolute overnight moves $|\ln(open_t / close_{t-1})|$ in all absolute moves over 21 days |
| jump21 | largest $|r|$ over 21 days divided by rv over the 63 days before |
| corr21 | correlation of the stock's return with the market return over 21 days |

**B. Market context** (identical across stocks; the z score is still against each stock's own window)

| name | definition |
|---|---|
| mkt_rv21 | realized volatility of the CRSP value weighted return over 21 days |
| vix | VIX close (`data/public/vix_daily.csv`, ends 2025-10-09) |
| disp21 | cross sectional standard deviation of eligible returns, mean over 21 days |
| lam1 | share of the top eigenvalue in the top 45 of the day's correlation spectrum |

**C. Residual based, for contrast** (depends on the residualization)

| name | definition |
|---|---|
| resvol21 | $\sqrt{\text{mean } \Delta Y^2}$ over 21 days |
| idio21 | resvol21 squared over rv21 squared |
| ou_b | today's fitted $b$ |

## Models and the measure

* Split by row date and episode start: train rows have $t + 10 \le$ 2014-12-31; validation episodes start 2015 to 2018 with rows up to 2018-12-31; test episodes start from 2019. The test split is read once, after the feature set and the model are fixed.
* Logistic regression (L2, standardized inputs), three nested sets:
  * (a) duration: $\log(t - s)$;
  * (b) plus OU internal: $S_{126}(t)$, $S_{21}(t)$;
  * (c) plus environment: $z$ and $|z|$ of groups A and B.
  A shallow gradient boosting model (depth 2) is a check on (c).
* Measures on validation: AUC and the log loss gain of (c) over (b).

## Null

The same pipeline on residuals with each sign flipped at random (independently per stock and day). This keeps the timing of large and small moves, and so the link with the raw features, but removes all reversion: an episode is then luck. The effect of the environment counts only as the gain of (c) over (b) in the real data minus the same gain in the null.

## Invariance

The same pipeline under PCA with $k = 6$, PCA with $k = 50$ and the market model (60 day beta on the CRSP value weighted return). Measures: overlap of the selected episodes between methods, and whether the same features carry the gain.

## Changes

None yet.
