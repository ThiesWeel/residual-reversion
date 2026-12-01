"""Write notebooks/00_project_overview.ipynb: the whole path of the project, in about ten minutes.

It reads only results/ and results/history/ (aggregate tables and figures), so it runs anywhere
without CRSP. Execute with:
    jupyter nbconvert --to notebook --execute --inplace notebooks/00_project_overview.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "00_project_overview.ipynb"

PARTS = [
    ("md", r"""
# Residual reversion: the whole path

This notebook tells how the project got to its question and why it stops where it does. The README has the results; this is the route, including the two earlier versions of the question that did not survive.

The thread through all of it: **when can a simple mean-reversion model be trusted on US equity spreads, and can machine learning tell in advance?** Each phase answered part of that and exposed a flaw in how the previous phase asked it.

| Phase | When | Question | What ended it |
|---|---|---|---|
| 0. Pairs and regimes | 2024 to early 2026 | Can a regime-switching OU model separate temporary chaos from real breaks in cointegrated pairs? | It lost to a simple random walk with GARCH out of sample |
| 1. CNN screen | spring 2026 | Can a CNN tell from a window whether a local OU fit is admissible? | Yes (AUC 0.987), but the screen is an in-window statistic that random walks also pass |
| 2. OU judge (v0) | October 2026 | Can a model tell in advance when OU will beat a random walk out of sample? | Partly, but mostly by spotting where OU overbets; the fitted reversion was largely estimator bias |
| 3. Residual reversion | November 2026 | Is there reversion beyond a null, is its strength predictable, and does that survive costs? | Real but small, predictable only at market level, and costs absorb it |

Everything below runs from the aggregate files in `results/`.
"""),
    ("code", r"""
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "residual_reversion").is_dir())
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
from residual_reversion.plotting import use_style, SERIES, INK2, MUTED, AXIS, zero_line
use_style()
RES, HIST = ROOT / "results", ROOT / "results" / "history"
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
"""),
    ("md", r"""
## Phase 0: pairs and regime models

The starting point was classic pairs trading. Pairs were screened with Engle-Granger tests, and the spread $u_t = \log a_t - \hat\alpha - \hat\beta \log b_t$ was modelled with an error-correction model and a Kalman state-space model. The thesis plan at that time was a three-state hidden Markov model: two OU regimes plus an "innovation outlier" regime, with EWMA based variances, meant to tell temporary chaos apart from true structural breaks.

It was evaluated honestly, with rolling out-of-sample folds (train 252 days, test 63 days), against simpler single-regime models. The figure shows the log score of the regime model minus a random walk with drift, GARCH variance and Student $t$ errors, fold by fold, on four example pairs. Red means the simple model won.
"""),
    ("code", r"""display(Image(HIST / "phase0_fold_lift.png", width=900))"""),
    ("md", r"""
**What it showed.** The richer model lost on average in every pair shown (mean lift $-0.11$ to $-0.16$), with rare large losses. More structure in the spread model did not buy out-of-sample accuracy. Pairs from a database of about 140 tickers were also too narrow a base for anything general.

**What changed.** Instead of hand-picked pairs, use factor residuals of many stocks, and instead of a richer spread model, ask *when* a simple OU model can be trusted.
"""),
    ("md", r"""
## Phase 1: a CNN screen for OU admissibility

The accepted thesis proposal had three stages: **detect** when a residual spread is locally OU admissible, **update** the OU parameters, and **stop** when the approximation breaks down. Phase 1 built the detect stage.

For each 126-day window of a factor residual index, a local OU fit (an AR(1) on the detrended window) was compared with a random walk, one step ahead, inside the window. The label was the relative improvement in mean absolute error,

$$\Delta\mathrm{MAE}_{\mathrm{rel}} = \frac{\mathrm{MAE}_{RW} - \mathrm{MAE}_{OU}}{\mathrm{MAE}_{RW}},$$

and a 1D CNN saw the Z-scored window. On held-out series and post-2020 windows it reached AUC 0.987, against 0.917 for a logistic regression on OU summary statistics.

The label was in-window by design: the screen was meant to pick the windows worth fitting OU on. Two properties of it matter for what came next. First, every step of the label is unchanged when the window is shifted or rescaled, so the label is a fixed function of the Z-scored window the CNN sees: the CNN learns to reproduce a closed-form statistic. Second, a pure random walk passes it most of the time, because a short-window AR(1) estimate is biased towards reversion. The simulation below shows both.
"""),
    ("code", r"""
rng = np.random.default_rng(0)
W = 126


def in_window_label(Y):
    # the phase 1 label: detrend, demean, AR(1) slope, one-step MAE of OU vs random walk
    n = len(Y)
    A = np.column_stack([np.ones(n), np.arange(n) - (n - 1) / 2])
    X = Y - A @ np.linalg.lstsq(A, Y, rcond=None)[0]
    X = X - X.mean()
    y0, y1 = X[:-1], X[1:]
    phi = np.clip((y0 * y1).sum() / (y0 ** 2).sum(), 0.01, 0.999)
    rw = np.abs(y1 - y0).mean()
    return (rw - np.abs(y1 - y0 - (phi - 1) * y0).mean()) / rw


def ou(half_life):
    b, x = 0.5 ** (1 / half_life), np.zeros(W)
    for t in range(1, W):
        x[t] = b * x[t - 1] + rng.standard_normal()
    return x


Y = np.cumsum(rng.standard_normal(W))
print(f"label of a window {in_window_label(Y):.6f}, of 3.7 * window + 12 {in_window_label(3.7 * Y + 12):.6f}")

draws = {"random walk": [in_window_label(np.cumsum(rng.standard_normal(W))) for _ in range(3000)],
         "OU, half life 10 days": [in_window_label(ou(10)) for _ in range(3000)]}
fig, ax = plt.subplots(figsize=(7, 3.4))
bins = np.linspace(-0.04, 0.12, 50)
for color, (name, v) in zip(SERIES, draws.items()):
    ax.hist(v, bins=bins, color=color, alpha=0.55, label=f"{name}: {np.mean(np.array(v) > 0):.0%} pass")
ax.axvline(0, color=AXIS, lw=1)
ax.set_xlabel("in-window label (OU better than random walk when above 0)")
ax.set_ylabel("windows")
ax.set_title("A pure random walk passes the in-window screen most of the time")
ax.legend()
fig.tight_layout()
"""),
    ("md", r"""
**What it showed.** The screen works as a function approximator, but a screen is only useful if passing it says something about what happens *next*. That is not something an in-window label can answer.

**What changed.** The target had to live in the future: does OU beat the random walk over the days *after* the window?
"""),
    ("md", r"""
## Phase 2: an out-of-sample judge for OU (v0)

The v0 study used a balanced panel of 95 large US stocks with full daily history from 2006 to 2024, residuals from a rolling PCA with $k = 6$ factors (the eigenvalues above the random-matrix noise edge), and an OU model refitted every day on the last $W$ days. The target was out of sample: the summed one-step log score of OU minus that of a random walk over the next $h$ days,

$$J_t = \sum_{j=1}^{h} \Big[ \log p_{OU}(Y_{t+j} \mid Y_{t+j-1}) - \log p_{RW}(Y_{t+j} \mid Y_{t+j-1}) \Big],$$

with a time split (train to 2014, validation 2015 to 2018, test 2019 to 2024). Judges ranged from rules (last period's $J$, the phase 1 in-window label, the phase 1 CNN itself) to linear models and LightGBM. The figure shows test AUC for "OU wins" ($J > 0$) in the four window and horizon settings.
"""),
    ("code", r"""
v0 = pd.read_csv(HIST / "v0_judges.csv").query("split == 'test'")
cnn = pd.read_csv(HIST / "v0_cnn_screen.csv").query("subset == 'unseen_data'")
rows = {"phase 1 in-window label": v0.query("model == 'in_window_admissibility'"),
        "in-window delta BIC": v0.query("model == 'delta_bic'"),
        "last period's J": v0.query("model == 'persistence'"),
        "linear judge": v0.query("model == 'linear' and task == 'clf' and features == 'main'"),
        "LightGBM judge": v0.query("model == 'lgbm' and task == 'clf' and features == 'main'")}
tab = pd.DataFrame({name: d.set_index(["W", "h"]).auc for name, d in rows.items()})
tab.insert(1, "phase 1 CNN screen", cnn.set_index(["W", "h"])["auc_cnn_for_J>0"])
configs = [(60, 5), (60, 20), (126, 5), (126, 20)]
fig, ax = plt.subplots(figsize=(7, 4.3))
y = np.arange(len(tab.columns))[::-1]
for j, (cfg, color) in enumerate(zip(configs, SERIES)):
    ax.plot(tab.loc[cfg].values, y + (j - 1.5) * 0.12, "o", color=color, ms=7, label=f"W = {cfg[0]}, h = {cfg[1]}")
ax.axvline(0.5, color=AXIS, lw=1)
ax.set_yticks(y, tab.columns)
ax.set_xlabel("test AUC for OU beating the random walk (0.5 is chance)")
ax.set_title("In-window evidence is at chance; judges reach about 0.6")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=4)
fig.tight_layout()
display(tab.T.round(3))
"""),
    ("md", r"""
**What it showed.**

* Out of sample OU loses to the random walk on average in every setting. It wins slightly more often than not, by small margins, and its losses are large.
* The phase 1 screen, both the in-window label and the trained CNN, is at chance for what happens next, on data the CNN was trained on and on data it never saw. At $W = 60$, $h = 20$ the windows that look most mean reverting do worst afterwards. This is the small-sample bias of the AR(1) slope again: most "fast reversion" windows are random walks that happened to look reverting.
* The LightGBM judge reaches AUC about 0.6, but its two most important features, $\hat b$ and the s-score, are exactly the ingredients of how far OU's forecast departs from the random walk. It mostly learned *where OU overbets*. Within a fixed bet size the direction was predictable only modestly.
* A visual check settled it: on real residuals the fitted half life was only slightly shorter than what the same estimator finds on a pure random walk. The local OU fits were mostly reading their own bias.

**What changed.** Stop asking when a local OU fit can be trusted, and ask first whether residual reversion exists at all, pooled over many stocks, against a null that includes everything the pipeline creates by itself. And use a universe without survivors only.
"""),
    ("md", r"""
## Phase 3: residual reversion on a point-in-time universe

The current repository. Full CRSP daily data, a daily point-in-time universe (the top 25% of common stocks by market cap at the previous close, delisted stocks included), a two-stage rolling PCA that handles stocks entering and leaving, $k = 18$ factors from the noise edge, and four questions in order.

**1. Is there reversion beyond the null?** Variance ratios of residual returns, minus those of the same pipeline run on date-shuffled returns. Reversion is real, builds for 5 to 20 days and then stops. The balanced survivor panel, like the v0 panel, seems to keep reverting for months: that slow reversion is mostly survivorship.
"""),
    ("code", r"""display(Image(RES / "vr_excess.png", width=650))"""),
    ("md", r"""
**2. Can it be traded?** A within-group 5-day reversal portfolio on the residuals has a gross Sharpe ratio of 1.71 over 2000 to 2022, but it turns its capital over about 130 times a year. The break-even cost per trade (gross return over turnover) shows the trend independently of any cost assumption:
"""),
    ("code", r"""
be = pd.read_csv(RES / "breakeven.csv")
be = be[(be.grouping == "one group") & (be.signal == "PCA residual k=18") & be.stop_win]
display(be.set_index("period")[["gross_ann_return", "turnover_per_year", "breakeven_bp"]])
display(Image(RES / "reversal_cumulative.png", width=650))
"""),
    ("md", r"""
**3. Is its strength predictable, and how far can a model get?** The monthly label is the average daily reversal score, fixed in advance. Before fitting anything, its ceiling $R^2_{\max} = 1 - \overline{\mathrm{Var}(\text{noise})} / \mathrm{Var}(L)$ is measured from the label's own sampling noise. It is 0.25 at market level, 0.06 for clusters, and not distinguishable from zero for single stocks. Ridge regression reaches 0.054 on the 2019 to 2025 test months, LightGBM 0.039, and a temporal convolutional network adds nothing over ridge.

A placebo checks that the small real $R^2$ is not leakage: the same models refitted on month-shuffled labels sit at or below zero.
"""),
    ("code", r"""
display(Image(RES / "ceiling_vs_achieved.png", width=650))
display(pd.read_csv(RES / "placebo.csv").set_index(["level", "model"]))
"""),
    ("md", r"""
**4. Can a smarter switch rescue it?** A Kalman model treats reversal strength as a latent AR(1) state with known monthly noise. It finds a slow component (signal share 0.22, half life about 3 months), but training on the smoothed state predicts worse than training on the raw label, every lower-turnover variant is net zero or negative from 2015, and a gate that switches the strategy off in weak months is on in 99 to 100% of months.
"""),
    ("code", r"""display(Image(RES / "reliability_state.png", width=650))"""),
    ("md", r"""
## Why the project stops here

The checks were ordered so that each had to pass before the next was worth doing. Reversion beyond the null exists but is small. Its strength is predictable only at market level, with a ceiling of 0.25, of which models reach about a fifth. The predictable part does not survive costs: the break-even cost per trade fell from 8.5 bp to under 3 bp. More model capacity cannot change any of these, so I stopped rather than tune. The thesis route had already closed for administrative reasons, and I chose an industry internship over continuing.

**What would reopen it:** smaller caps, where reversal is classically stronger, with a realistic cost and impact model; a residualization layer (EWMA, RMT-cleaned, Average-Oracle) that gives a clearly higher ceiling; or the CRSP history before 1999, which would tighten every interval.

## What carried over between phases

1. **Benchmark the simple model first.** Phase 0's regime model and phase 2's OU fits both lost to a random walk; a ladder of baselines found that before any complex model was trusted.
2. **Put the target in the future.** An in-window label measures how well a model copies a statistic, not whether it predicts.
3. **Know the estimator's bias.** Short-window AR(1) fits find reversion in random walks; a pipeline null finds it in short series; a survivor panel finds it in survivorship.
4. **Measure the ceiling before the model.** It decided the scope of the ML step in phase 3 before any model was fitted.
5. **Check whether it survives costs.** A statistically real effect can still be worthless after costs.
"""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = [nbf.v4.new_markdown_cell(t.strip("\n")) if k == "md" else nbf.v4.new_code_cell(t.strip("\n"))
                   for k, t in PARTS]
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
