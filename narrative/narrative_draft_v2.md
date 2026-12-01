# Narrative: draft v2 (for you to rewrite)

*Written by Claude, 2026-11-30, from `STOP_REPORT_2.md` §7. It keeps the structure of `01_research_direction/narrative.md` and does not replace it. Every claim is conditional on its scope and links to its evidence notebook in `notebooks/evidence/`. The story: every apparent success dissolved under a stricter test.*

## The arrow narrative (the spine)

0. Residualization. 1. Spread with an OU model. 2. Signals. 3. ML layer. 4. Statement about when OU works.

**What the evidence now says about the spine:**
* Step 0 has no right answer: the methods disagree per stock ([E3](../notebooks/evidence/E3_residualization.ipynb)).
* Detrending, a choice between steps 0 and 1, moves the per stock picture even more ([E4](../notebooks/evidence/E4_detrending.ipynb)).
* At step 1, the OU forecasts do not beat spreads without reversion ([E2](../notebooks/evidence/E2_ou_against_null.ipynb)). So steps 3 and 4 have nothing per stock to learn, within the size bound.

## 1. Title, question and answer

**An interpretable ML layer for stat arb: when can a local OU approximation be trusted?**

* **Answer, within this setup** (daily data, US large caps, PCA residuals, a linear OU fit): we found no moment, stock or group in which it can be trusted more than by luck. Each apparent success on the way dissolved under a stricter test.
* **Plain version:** stock prices partly move together. Remove that shared part, and what is left sometimes looks like it springs back. Per stock, that springing back did not forecast better than the same moves with random signs. What counts as "left over" also depends on choices without a right answer.

## 2. TL;DR

1. **Per stock (obstacle 2):** OU forecasts on real residuals did not beat spreads whose reversion was removed, at any window or horizon tried, and fell behind them at long windows. A constant OU share of about 0.4 to 0.6 in a fifth of stocks would have been detected; smaller or episodic effects would not. [E2](../notebooks/evidence/E2_ou_against_null.ipynb)
2. **The first layer (point 6):** no rule picked the number of factors, and defensible residualizations disagreed per stock, as much on the null as on real data. [E3](../notebooks/evidence/E3_residualization.ipynb)
3. **The second layer (point 5):** detrending was needed on the proof of concept's portfolio data (the equity premium), not on the CRSP residuals, and it moved the per stock picture more than the residualization did. [E4](../notebooks/evidence/E4_detrending.ipynb)
4. **Groups (point 3):** no stable clusters, and no group effect above the size bound of a pre-registered test. [E6](../notebooks/evidence/E6_heterogeneity.ipynb)

## 3. Hero figure

*Proposal:* `results/narrative/evidence/E2_hero_grid.png`: OU skill, real minus null, over windows and horizons, with planted OU drawn for comparison.

## 5. What I did, and what came out (point 4)

* **The CNN filter.** It predicted the in-window OU fit very well. But that label is an exact function of the window the network sees, it scores real windows like random walks, and a better in-window score went with *worse* OU skill afterwards, as it also does on spreads without reversion. [E1](../notebooks/evidence/E1_cnn_filter.ipynb)
* **The CNN trained on the right target** (30 November). Seeing days 1 to 106 of each window and predicting OU's skill on days 107 to 126, the CNN beat its baselines but did *better* on the sign flip null than on real data (rank correlation 0.36 against 0.22), with a trend filter and with a drift estimated before the window alike. About a third of its real result is trend strength (a strong in-window line, extended, predictably hurts OU); what remains is still below the null. [E1](../notebooks/evidence/E1_cnn_filter.ipynb), `narrative/cnn_oos/REPORT.md`
  * *Why the null is easier, the most probable explanation (a hypothesis, not tested):* the sign flip keeps volatility clustering and fat tails but removes drift and short-lag autocorrelation, so the days after a null window are cleaner noise and the target depends more on the window's shape. Testable with the drift preserving null and a block sign flip.
* **The operating conditions check.** Within this setup it added as much on the null as on real data; after detrending, an "episode" meant OU being less bad than usual. [E5](../notebooks/evidence/E5_operating_conditions.ipynb)

## 6. How I tried to fool myself

* The sign flip null, and nulls that keep the drift or the short term dependence.
* Power checks and positive controls, so that "no effect" has a size.
* Pre-registered designs for the heterogeneity tests and the regime model rerun.
* **What moved from safeguard to limitation:** "label on the detrended window, network on the raw window" is not a separation. [E1](../notebooks/evidence/E1_cnn_filter.ipynb)

## 7b. What reversion does exist: the most probable explanation

*A hypothesis from the literature, not a finding of this project.* Short-term reversal in US stock returns is well documented, and Nagel (2012, "Evaporating Liquidity", *Review of Financial Studies* 25(7)) explains its returns as compensation for providing liquidity: market makers and reversal traders absorb temporary order imbalances and are paid when prices bounce back, and that pay rises when volatility and the cost of liquidity are high. If that is what drives the reversion in residuals, it is a shared, market-level and time-varying phenomenon that lasts days, not a stable per stock property of a spread. That fits what this project found: per stock OU fits, the CNN and the regime model find nothing beyond the null, while the reversion that exists is short, small and shared. A quick market-level check in the repo (built by Claude earlier, not audited to the standard of the evidence notebooks; `notebooks/methods/`) is consistent with it: a reversal portfolio on the PCA residuals earned about 11% a year before costs in 2000 to 2007 and about 4% in 2013 to 2025; at 5 basis points per trade that is about +5% in 2000 to 2007 and about −3% from 2013 on (`results/reversal_summary.csv`). Declining over time, as Nagel reports for reversal profits in general.

## 8. Why I stopped

Each step that looked like progress did not survive a stricter comparison:
* the CNN's accuracy was a function of its input;
* the pairs layer's AUC was the hedge ratio's drift;
* the operating conditions gain appeared on the null too.

The remaining question, whether any per stock state is predictable, has no evidence above the size bound in this setup.

## 9. What would reopen it

Structural spreads (share classes, an ETF against its basket) at intraday frequency: step 0 is fixed by construction, and there are many observations per window (unchanged from narrative.md §9).

## 10. Earlier attempts

* **Cointegration:** it rarely held. [E7](../notebooks/evidence/E7_route.ipynb)
* **The pairs ML layer:** AUCs of 0.6 to 0.7 for the next day's spread direction, mostly the rolling hedge ratio's change; a one line rule matched it. [E7](../notebooks/evidence/E7_route.ipynb)
* **Regime models:** on 43 pairs chosen without look-ahead (screened on 2006 to 2014, tested 2017 to 2024), a 3 state HMM gave a better predictive density than Gaussian single regime models, but never better than a single regime model with heavy tailed errors; and it predicted where the spread goes no better than a random walk. What looked like regimes was heavy tails. The earlier "sharper CRPS" was a computing error. [E7](../notebooks/evidence/E7_route.ipynb)
* **The CNN filter:** as in §5. [E1](../notebooks/evidence/E1_cnn_filter.ipynb)

## 11. Limitations (what moved here from the claims)

* "Behaved the same as the null" holds only at short windows. At long windows real data is worse, from slow components that were not identified.
* No power for skill that shows only as persistence, or comes in episodes.
* "Detrending was almost always needed" holds for the proof of concept portfolios only.
* "One method shifts over time" was not shown to depend on stress.
* Smaller group effects and a hint of variation over time remain open.
* Daily data, large caps, linear OU; nonlinear reversion not tested.
* Why the CNN finds the null more predictable than real data was not tested (hypothesis in §5).
* The market-level reversal check (§7b) was not audited to the standard of the evidence notebooks; its ceiling estimate on shuffled data (0.67) exceeds the real one (0.25), which is unexplained.
