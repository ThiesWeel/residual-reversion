"""Build the CNN and TCN notebook (notebooks/02_cnn_tcn.ipynb).

The text lives here, not in the notebook: edit CELLS, then rebuild and execute. Every number in the text is a [[key]]
placeholder filled from show.numbers(), which reads the aggregate results (results/narrative/cnn_crsp/v2/): fold level
and test period summaries, no per stock rows, no identifiers. The example window is synthetic.
tests/test_presentations.py checks that the notebook's text equals its template filled with the current numbers.
  python narrative/cnn_crsp/make_cnn_tcn_presentation.py --force
  cd notebooks && python -m nbconvert --to notebook --execute --inplace 02_cnn_tcn.ipynb
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import show  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "notebooks" / "02_cnn_tcn.ipynb"
PLACEHOLDER = re.compile(r"\[\[([A-Za-z0-9_]+)\]\]")


def render(t, N):
    return PLACEHOLDER.sub(lambda m: N[m.group(1)], t)


CELLS = [
    ("md", r"""# Ranking which residual spreads close: OU against two networks

The Methods notebook shows that OU barely forecasts residual spreads: its forecasts do no better on real data than on sign-flipped data. Here we test a narrower use of OU, ranking which stretched spreads close over the next [[H]] days, and whether a convolutional network (CNN) or a temporal convolutional network (TCN) ranks them better.

**Findings.**
* **OU ranks closure, a little.** On the test period, OU's own prediction of the closure (the closure baseline) has a rank correlation of [[clo_real]] with the realised closure on real spreads and [[clo_null]] on their sign flips. The difference, [[clo]] ([[ci]] interval [[clo_lo]] to [[clo_hi]]), is the reversion we find. On the development data it is [[clo_dev]].
* **The CNN adds nothing specific to real data.** On the test period it beats the closure baseline by [[mc_real]] on real spreads but by [[mc_null]] on the null, and it fails the decision rule fixed before the run.
* **About half of the CNN's edge over OU ranks dates rather than stocks**, on real and null alike.
* **The TCN agrees.** In [[tcn_null_ge]] of its [[n_tcn]] setups its edge over the closure baseline is at least as large on the null as on real data, and none passes the pick rule.

1. Data and windows
2. The target and the closure baseline
3. The null
4. Two architectures
5. The search on the development data
6. One run on the test period
7. Where the CNN's edge comes from
8. What follows"""),
    ("code", r"""RESULTS = "results/narrative/cnn_crsp/v2"   # aggregate results only
PICK = ("cnn", "screen_al")                 # recorded in EXPLORE.md before the test run
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "narrative" / "cnn_crsp"))
import numpy as np, pandas as pd
import show
STATE, TEST, CHK = show.setup(RESULTS)"""),
    ("md", r"""## 1. Data and windows

The search uses [[dev_windows]] development windows before the filters; the test period holds [[test_windows]] windows of [[test_stocks]] stocks after them.

* **Spreads:** residuals from the two-stage rolling PCA of Methods with $k = 18$, cumulated within each stretch of consecutive days in the universe into a spread $Y_t$.
* **Windows:** [[N_win]] days, one every 20 days. The first $M = [[M]]$ days are fit days and the next $H = [[H]]$ are scored. $\sigma_{\text{pre}}$ is the standard deviation of the stock's daily residual over the 252 days before the window.
* **Filters, on the fit days only:** a jump filter drops a window if any fit-day move exceeds $8\,\sigma_{\text{pre}}$, and a screen keeps windows whose fitted half life is 1 to 10 days (other screens in section 5). No detrending.
* **Split by stock**, 80/10/10 with seed 42. Development data: the training and validation stocks, windows ending by 2018. Test period: the test stocks, windows scored from 2019."""),
    ("code", "show.window_counts()"),
    ("md", r"""The split by stock keeps the test stocks out of every earlier look at the data, and the test period was opened once (`DESIGN.md`). Windows are taken every 20 days to keep the run time down.

## 2. The target and the closure baseline

OU's prediction of the closure uses two numbers from the window, so a network can only add something if the window holds more.

With $\tilde Y_t$ the spread minus its mean over the fit days and $M$ the last fit day, the target is how much of the gap closes on average over the next $H$ days, in units of the stock's normal daily volatility:

$$y = \frac{|\tilde Y_M| - \tfrac{1}{H}\sum_{k=1}^{H} |\tilde Y_{M+k}|}{\sigma_{\text{pre}}}.$$

Positive means the spread came back. Under OU around the fit-day mean the spread is Markov: given the final gap $\tilde Y_M$, the earlier days carry no information about where it goes, and its expected path is $\mathbb E[\tilde Y_{M+k}] = \phi^{k}\tilde Y_M$. The closure baseline puts the fitted $\hat\phi$ into this path:

$$\hat y_{\text{closure}} = \frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(1 - \frac{1}{H}\sum_{k=1}^{H}\hat\phi^{k}\right).$$

It uses exactly the final gap and $\hat\phi$. A network adds something only if the window carries information beyond this first-order autoregression; that is the question this notebook tests. One synthetic OU window, with both quantities computed:"""),
    ("code", r"""rng = np.random.default_rng(3)
N, H = 126, 10
M = N - H
phi, Y = 0.85, np.zeros(N)
for t in range(1, N):
    Y[t] = phi * Y[t - 1] + rng.standard_normal()
    if t == M - 1:
        Y[t] = 3.2 / np.sqrt(1 - phi ** 2)          # a wide gap on the last fit day
Yt = Y - Y[:M].mean()                                # demeaned on the fit days
phi_hat = np.sum(Yt[:M - 1] * Yt[1:M]) / np.sum(Yt[:M - 1] ** 2)
gap, ahead = abs(Yt[M - 1]), np.abs(Yt[M:])
y = gap - ahead.mean()                               # the target (sigma_pre = 1 here)
y_closure = gap * (1 - np.mean(phi_hat ** np.arange(1, H + 1)))
print(f"phi hat {phi_hat:.2f}   target {y:.2f}   closure baseline {y_closure:.2f}")
show.target_figure(Yt, M, H, phi_hat)"""),
    ("md", r"""This target replaced a first one, a probabilistic forecast score (CRPS), which failed its positive control on synthetic data because it mixes reversion with the fit of the variance (`DESIGN.md`).

## 3. The null

Most gaps widen over the next [[H]] days on real data and on the null alike, so the target's level says little; we measure reversion as real minus null.

Every daily residual move of every stretch gets an independent random sign, as in Methods, and everything (windows, filters, screen, inputs, split, training, baselines, evaluation) is rebuilt from the flipped series. A random walk drifts away from the fit-day mean, so under the null the target is negative on average by an amount that depends on the gap, and the closure baseline ranks it well even without reversion. On the test period:"""),
    ("code", "show.null_table()"),
    ("md", r"""Real spreads close slightly more often ([[y_pos_real]] of windows against [[y_pos_null]]), and the closure baseline ranks them better. The design fixed before any run that the null's own rank correlation need not be near 0 and that real minus null is the measure (`DESIGN.md`). For a network the same holds: an edge over the closure baseline counts only if it is larger on real data than on the null.

## 4. Two architectures

The two networks see the same inputs and are trained the same way; the CNN reads the window as a whole, the TCN in order of the days.

* **CNN:** four 1D convolutions (32, 64, 128 and 128 channels; kernels 4, 8, 16 and 8 with dilation 2; batch norm and ReLU), global average pooling over the days, and a head of 64, 32 and 1 units. It is the CNN of our earlier proof of concept, changed only for the inputs.
* **TCN:** a 1x1 input convolution to 96 channels, five residual blocks with dilations 1, 2, 4, 8 and 16 (each two causal convolutions of kernel 3 with batch norm and ReLU), read out at the last fit day, and the same head. Its receptive field, $1 + 2(3-1)(1+2+4+8+16) = 125$ days, covers the fit days.
* **Inputs:** the demeaned spread and its daily moves, both divided by $\sigma_{\text{pre}}$, and the market-wide residual volatility relative to its level before the window.
* **Training:** Huber loss on the target, clipped to its training 1st to 99th percentiles and scaled by its training standard deviation; Adam with cosine decay; early stopping on the validation loss with patience 3, at most 30 epochs."""),
    ("code", r"""import cnn2lib, explore_t2
count = lambda net: sum(p.numel() for p in net.parameters())
nets = {"CNN": cnn2lib.make_cnn(3, 0), "TCN": explore_t2.make_tcn(3, 0)}   # 3 inputs, no scalars
pd.Series({name: count(net) for name, net in nets.items()}, name="parameters")"""),
    ("md", r"""The two have about the same number of parameters. We added the TCN during the search, with the same training settings as the CNN (`EXPLORE.md`).

## 5. The search on the development data

The networks beat the closure baseline by about as much on the null as on real data: apart from one screen where both edges are negative, the edge is never more than [[edge_gap_max]] larger on real data. [[n_qualify]] of [[n_rows]] rows pass the pick rule, the best by [[pick_lo]].

Each setup changes one thing from the base. We use 5-fold cross validation grouped by stock (seed 0): train on 4 folds with early stopping on a tenth of their stocks, evaluate on the held-out fold, with real and null on the same stocks and folds. Numbers are means over the folds; intervals are [[ci]], mean $\pm t_{0.95,4}\,s/\sqrt 5$. "Minus closure" is the network's rank correlation with the target minus the closure baseline's on the same windows."""),
    ("code", "show.exploration_forest()"),
    ("code", "show.exploration_table()"),
    ("md", r"""**The pick rule**, fixed before the remaining rows ran: a row qualifies if its edge over the closure baseline is larger on real data than on the null (fold means) and its real minus null interval lies above 0. Of the qualifying rows, the one with the largest edge on real data runs once on the test period."""),
    ("code", r"""rows = []
for arch in ("cnn", "tcn"):
    for variant, r in STATE[arch].items():
        s = r["summary"]
        real, null = s["cnn_minus_closure_real"]["mean"], s["cnn_minus_closure_null"]["mean"]
        low = s["cnn_real_minus_null"]["lo90"]
        rows.append({"model": arch.upper(), "variant": show.LAB[variant],
                     "minus closure, real": round(real, 3), "larger on real": real > null,
                     "lower bound": round(low, 4), "above 0": low > 0})
Q = pd.DataFrame(rows)
Q[Q["larger on real"] & Q["above 0"]].sort_values("minus closure, real", ascending=False)"""),
    ("md", r"""The pick, recorded in `EXPLORE.md` before the test run, is the CNN with Avellaneda and Lee's screen ($\tau < 30$ days): edge over the closure baseline [[pick_mc_real]] on real data against [[pick_mc_null]] on the null. It qualifies by a hair, with a real minus null lower bound of [[pick_lo]]; the TCN with the same screen misses by as little ([[tcn_al_lo]]). What the networks add over OU on the development data exists on sign flips too, so it is not reversion.

The TCN with $H = 5$ was dropped before running, for time, because the CNN with $H = 5$ was the weakest row; "Screen: none" was skipped when the run was resumed after a stop (`EXPLORE.md`).

## 6. One run on the test period

The pick fails the last condition of the decision rule, so it does not count, and its edge over OU is larger on the null than on real data.

The pick was trained on the training stocks (windows ending by 2014), stopped early on the validation stocks (2015 to 2018) and scored once on the test stocks from 2019. Intervals are [[ci]], from 2,000 bootstrap resamples of the test months, with real and null drawn on the same months. Condition 3 uses the rank correlation given trend strength: the ranks of the prediction and of the target are each regressed on two measures of the window's trend, and the residuals are correlated."""),
    ("code", "show.test_figure()"),
    ("code", "show.test_conditions()"),
    ("md", r"""The CNN's real minus null, [[rmn]], becomes [[rmn_trend]] ([[rmn_trend_lo]] to [[rmn_trend_hi]]) once trend strength is held fixed. Its edge over the closure baseline is [[mc_real]] on real data and [[mc_null]] on the null; the closure baseline alone separates real from null by [[clo]]. The four conditions were fixed in `DESIGN.md` before any training on CRSP.

The closure baseline's real minus null is [[clo]] on the test period and [[clo_dev]] on the development data. The two samples differ in both years and stocks (the test period's [[test_stocks]] stocks are in no development fold), so the larger value is not established as an effect of the years from 2019. A robustness check in Methods separates years from stocks.

## 7. Where the CNN's edge comes from

About half of the CNN's edge over the closure baseline ranks dates rather than stocks, on real and null alike, and the real and null models read the same days of the window.

Three checks on the development data, with their interpretations fixed before they ran (`CHECKS_T2.md`). We retrained the CNN pick once on the search's folds and seeds to save its predictions. The TCN got no checks: the search saved none of its fold models, and we chose not to retrain it."""),
    ("code", "show.checks_figure()"),
    ("code", "show.checks_table()"),
    ("code", "show.attribution_figure()"),
    ("md", r"""1. **Day 1 left out.** Scored from day $M+1$ instead of $M$, real minus null falls from [[ck_cnn_orig]] to [[ck_cnn_day1]] for the CNN and from [[ck_clo_orig]] to [[ck_clo_day1]] for the closure baseline, and both intervals include 0. Part of the extra closure on real data happens on the first day, but not all of it. The CNN's edge over the closure baseline does not sit in day 1: [[ck_mc_orig]] with it, [[ck_mc_day1]] without. Measuring from day $M$ to days $M+2$ to $M+H$ instead changes nothing, because the day 1 move stays inside the later levels.
2. **Demeaned by date.** With the mean target of all windows with the same first scored day subtracted (median [[ck_per_date]] windows per day), the closure baseline's real minus null is [[ck_clo_dm]], against [[ck_clo_orig]] before: the extra closure on real data is within dates, not common timing. Methods tests the same question on the test period with a sign flip shared by all stocks on each date. The CNN's edge over the closure baseline halves, on real and null alike ([[ck_mc_orig]] to [[ck_mc_dm]] on real data, [[ck_mc_orig_null]] to [[ck_mc_dm_null]] on the null): about half of what the CNN adds ranks dates, which it does as well on the null.
3. **Attribution.** Integrated gradients give the real and null models the same profile over the days (correlation [[ig_corr]]; the last 5 fit days carry [[ig_last5_real]] and [[ig_last5_null]] of the attribution), with slightly more weight on the spread level at the window's end in the real model.

## 8. What follows

OU's ranking of closure is the only signal here that separates real data from the null. The pick rule let one row through by [[pick_lo]], and on the test period that row's edge over OU was larger on the null than on real data, so the network result is a clear no, not a near miss."""),
]


def main():
    import nbformat as nbf
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} exists. Use --force to rebuild it from this script.")
    N = show.numbers()
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(render(s, N)) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
