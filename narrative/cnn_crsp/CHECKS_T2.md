# Checks on the target 2 exploration

*Written by Claude on 1 December 2026, before any check was run. Instructions: Thies, 1 December 2026. Code: `check_t2.py`. Development data only (the exploration's 5 stock folds). Rows checked: the picked variant (`EXPLORE.md`, "The pick") and the best TCN row (largest TCN minus closure on real data). Results are added below each check after the run.*

**Retraining.** The exploration saved neither fold models nor per window predictions, so both rows are retrained once with the same folds, early stopping stocks and seeds, saving the predictions and the fold 0 models (private). GPU training is not bit for bit reproducible; the reproduced fold rank correlations are reported next to the exploration's.

## 1. Closure baseline, skip day 1

**Question:** is the edge a one day bounce?

**How.** The trained models are not changed; only the target and the closure baseline are recomputed. Two versions:
* **As asked:** from $|\tilde Y_M|$ to the mean of $|\tilde Y_{M+k}|$ over $k = 2, \dots, H$, with the baseline $\frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(1 - \tfrac{1}{H-1}\sum_{k=2}^{H}\hat\phi^{k}\right)$. The day 1 move is still inside every later level, so a bounce on day 1 is only diluted, not removed.
* **From day $M+1$:** $\left(|\tilde Y_{M+1}| - \tfrac{1}{H-1}\sum_{k=2}^{H}|\tilde Y_{M+k}|\right)/\sigma_{\text{pre}}$, with the baseline $\frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(\hat\phi - \tfrac{1}{H-1}\sum_{k=2}^{H}\hat\phi^{k}\right)$. This leaves the day 1 move out.

**What would mean what.**
* If real minus null (for the model and for the closure baseline) **stays about the same** in the "from day $M+1$" version, the edge is not a one day bounce.
* If it **falls to about 0** there, while it stays in the original target, the real data's extra closure is the day 1 move: a one day bounce (bid ask bounce or one day reversal), not a slow OU pull.
* If the **model minus closure** gap shrinks there but real minus null stays, the model's extra edge over the closure baseline sits in day 1.

## 2. Demean by date

**Question:** does the edge come from moves common to many stocks on the same date?

**How.** The target minus its mean over the windows with the same first scored day (or the same ISO week, if the median day has fewer than 5 windows; the grouping used is reported); groups of one window are dropped. Rank correlation of the model and of the closure baseline with the demeaned target, real and null.

**What would mean what.**
* If real minus null **stays about the same** after demeaning, the edge is within dates: some stocks close their gaps more than others on the same days.
* If it **falls to about 0**, the edge is a timing effect: on some dates most stocks' gaps close (for example after market wide shocks to the residuals), and the models rank dates, not stocks.
* The null has no common timing by construction (each stock's signs are flipped independently), so a drop only on real data points to common moves.

## 3. Attribution, real against null

**Question:** do the real and null models lean on the same part of the window, and do the CNN and TCN?

**How.** Integrated gradients (32 steps), baseline a flat window (the spread at its mean, no moves; market volatility ratio 1). Absolute attributions summed over channels, per lag from the last fit day, averaged over the held out windows of fold 0 (at most 4,000), as shares of the total. Reported: the share on the last day, the last 5 and the last 20 days, the share per channel, and the correlation of the lag profiles between real and null and between CNN and TCN.

**What would mean what.**
* **Real and null profiles alike** (high correlation, similar shares on the last days): the real model uses the same features as the null model (mainly the gap at the window's end), so its extra rank correlation on real data comes from the target behaving differently, not from the model finding a new pattern.
* **The real model leaning more on earlier lags** than the null model: it uses information about the window's path (a reversion pattern) that the null model has no use for.
* **CNN and TCN profiles alike:** both architectures find the same thing. Different profiles with the same scores would mean several routes to the same information.
