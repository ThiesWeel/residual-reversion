# Checks on the target 2 exploration

*Written on 1 December 2026, before any check was run. Instructions: Thies, 1 December 2026. Code: `check_t2.py`. Development data only (the exploration's 5 stock folds). Rows checked: the picked variant (`EXPLORE.md`, "The pick"). Results are added below each check after the run.*

**Scope change (Thies, 1 December 2026, before any check ran):** the TCN is not retrained for the checks. The exploration saved no TCN fold models or predictions, so the TCN gets none of the three checks; the attribution compares the CNN pick's real and null models only, and the CNN against TCN comparison in check 3 is not made.

**Retraining.** The exploration saved neither fold models nor per window predictions, so the CNN pick is retrained once with the same folds, early stopping stocks and seeds, saving the predictions and the fold 0 models (private). GPU training is not bit for bit reproducible; the reproduced fold rank correlations are reported next to the exploration's.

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

## Results (1 December 2026, after the run)

*Row: CNN, A&L screen ($\tau < 30$), the pick. Aggregates: `results/narrative/cnn_crsp/v2/checks/checks.json`, `fit_cnn_screen_al.json`. Notebook: `notebooks/cnn_crsp/cnn_tcn_procedure.ipynb`.*

**Reproduction.** The retrained fold rank correlations are within 0.01 of the exploration's (real 0.282 to 0.302 against 0.287 to 0.301; null 0.271 to 0.290 against 0.258 to 0.294). On the retrained folds: CNN real minus null +0.015 (+0.003 to +0.027), closure baseline real minus null +0.013 (+0.000 to +0.026), CNN minus closure +0.037 on real and +0.036 on the null. Mean over 5 folds, 90% interval from the fold spread.

| Version | CNN real minus null | Closure real minus null | CNN minus closure, real | CNN minus closure, null |
|---|---|---|---|---|
| original target | +0.015 (+0.003 to +0.027) | +0.013 (+0.000 to +0.026) | +0.037 | +0.036 |
| skip day 1, as asked | +0.015 (+0.003 to +0.027) | +0.013 (+0.001 to +0.026) | +0.038 | +0.036 |
| from day $M+1$ (day 1 move left out) | +0.009 ($-0.002$ to +0.019) | +0.009 ($-0.001$ to +0.019) | +0.037 | +0.037 |
| demeaned by date | +0.016 (+0.003 to +0.029) | +0.015 (+0.002 to +0.027) | +0.017 | +0.016 |

**1. Skip day 1.** As asked, nothing changes, as expected (the day 1 move stays inside the later levels). With the day 1 move left out, real minus null falls by about 40% for both the CNN and the closure baseline (+0.015 to +0.009) and its interval now includes 0. So part of the real data's extra closure happens on the first day, but not all of it: it is neither cleanly a one day bounce nor clearly free of one. The CNN's gap over the closure baseline is the same with and without day 1 (+0.037), and the same on the null: it does not sit in day 1.

**2. Demean by date** (by the first scored day, median 9 windows per day). Real minus null is unchanged for both (CNN +0.016, closure +0.015): the real data's extra closure is within dates, not a common timing effect. But the CNN's gap over the closure baseline halves, on real and null alike (+0.037 to +0.017; +0.036 to +0.016): about half of what the CNN adds over the closure baseline is ranking dates, and it does so equally on the null. The likely route (not tested) is the market volatility channel, which is the real market series in both samples.

**3. Attribution** (integrated gradients, 32 steps, flat window baseline with a market ratio of 1; fold 0, 4,000 held out windows). The real and null models lean on the same part of the window: the lag profiles correlate 0.96; the last day carries 15% (real) and 9% (null) of the attribution, the last 5 days 42% and 38%, the last 20 days 57% and 54%. By channel: spread level 58% against 51%, daily moves 34% against 43%, market volatility 8% against 6%. So the real model reads the same features as the null model, with slightly more weight on the level at the window's end. The TCN was skipped (its fold models were not saved; not retrained, on Thies's instruction).
