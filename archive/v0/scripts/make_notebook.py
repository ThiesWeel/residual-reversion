"""Write notebooks/ou_fit_check.ipynb, a lean visual check of what OU fits do. Execute with nbconvert."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Does fitting OU to PCA residuals even make sense?

A prototype check, before any ML. We take PCA residuals of US stocks, fit an Ornstein-Uhlenbeck model on a rolling window, and look at what the fit says and what happens next. Three ways of fitting OU are compared on the same windows. The random draws use a fixed seed so we discuss the same pictures; change `SEED` to browse.

An earlier, much larger analysis (ML judges on top of this pipeline) is kept in `notebooks/archive/`. It is not a result yet: it assumed the method below is sound, and that is what this notebook checks.
""")

code(r"""
import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ou_judge.config import CFG
from ou_judge.dataset import build_residuals
from ou_judge.plotting import use_style
from ou_judge.variants import Context, fit, valid_range, VARIANTS, LABELS, sample_performance, summarize
from ou_judge.viz import plot_fit, shared_legend, fits_over_time, plot_timeline
from ou_judge.analysis import b_hat_under_random_walk, half_life_under_random_walk

use_style()
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
SEED = 42
H = 20  # forecast horizon in trading days

ctx = Context.from_residuals(build_residuals(CFG), CFG)
rng = np.random.default_rng(SEED)
i = int(rng.integers(len(ctx.tickers)))
t = int(rng.choice(valid_range(ctx, i, max(CFG.windows), H)))
print(f"{len(ctx.tickers)} stocks; random draw: {ctx.tickers[i]} on {ctx.dates[t].date()}")
""")

md(r"""
## The pieces

**Residuals.** Rolling PCA on the 252-day correlation matrix of excess returns, $k = 6$ factors (the number of eigenvalues above the random-matrix noise edge), exact log residual, cumulated into a residual index $Y$.

**Three OU fits** on the last $W$ days, all as an AR(1) $X_{s+1} = a + b X_s + \varepsilon$, with half-life $\log 2 / (-\log b)$:

* **plain**: fit directly on $Y$.
* **Avellaneda-Lee**: regress the stock's excess returns on the factor returns over the $W$-day window itself (with intercept), cumulate those residuals from zero, fit on that.
* **detrended**: remove a straight line from $Y$ over the window, fit on the deviation; the forecast adds the extrapolated line back.

**What "good" means.** Freeze the fit at day $t$ and forecast each of the next $h$ days one step ahead, against a random walk (RW) that predicts "tomorrow = today". $J$ is the summed log-score difference, OU minus RW; $J > 0$ means OU forecast better. Plain and detrended are scored on $Y$; Avellaneda-Lee on its own residual series, so its RW benchmark is a different one.

## One random window

Grey: the window the model is fitted on. Black: what happened next. Dashed: OU's long-run mean, with its 2 sd stationary band. Thick coloured line and cone: OU's forecast from $t$. Dotted: the RW's 2 sd cone. Bottom: how the score builds up day by day.
""")

code(r"""
def show_window(i, t, W, h=H):
    fig, axes = plt.subplots(2, 3, figsize=(15, 6), sharex="col", gridspec_kw={"height_ratios": [3, 1]})
    rows = []
    for k, v in enumerate(VARIANTS):
        f = fit(ctx, i, t, W, h, v)
        plot_fit(f, axes[0, k], axes[1, k])
        rows.append({"variant": LABELS[v], "b": f.b, "half-life (days)": f.half_life,
                     "sigma_eq": f.sigma_eq, "J per day": f.J / h})
    shared_legend(fig, axes[0, 0])
    fig.suptitle(f"{ctx.tickers[i]}, fitted on {W} days up to {ctx.dates[t].date()}, forecast {h} days",
                 x=0.01, ha="left", fontweight="bold")
    plt.tight_layout(); plt.show()
    return pd.DataFrame(rows).set_index("variant")

show_window(i, t, 60)
""")

code(r"""
show_window(i, t, 126)
""")

md(r"""
## The same stock over time

Every day a new fit on the last 60 days. Middle: the fitted half-life. Bottom: a rolling average of $J$ per day; above zero means OU beat the random walk in that period.
""")

code(r"""
tl = fits_over_time(ctx, i, 60, H)
plot_timeline(ctx, i, tl, 60, H); plt.show()
""")

md(r"""
## Six more random windows (plain fit, W = 60)
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
legend_ax = None
for ax in axes.flat:
    i2 = int(rng.integers(len(ctx.tickers)))
    t2 = int(rng.choice(valid_range(ctx, i2, 126, H)))
    f = fit(ctx, i2, t2, 60, H, "plain")
    plot_fit(f, ax, title=False)
    legend_ax = legend_ax or (ax if f.valid else None)
    hl = f"{f.half_life:.0f}d" if f.valid else "none (b >= 1)"
    ax.set_title(f"{ctx.tickers[i2]} {ctx.dates[t2].date()} | half-life {hl} | J/day {f.J / H:+.3f}", fontsize=9)
shared_legend(fig, legend_ax or axes[0, 0])
plt.tight_layout(); plt.show()
""")

md(r"""
## All three fits on 2,000 random (stock, day) draws

Same draws for every variant. Two benchmarks come from simulating a **pure random walk** and passing it through each variant's own construction and estimator:

* the median half-life a random walk would get ("RW half-life"),
* the share of real windows whose $\hat b$ is lower than 95% of random-walk windows, i.e. that reject "this is a random walk" at the 5% level. Under a pure random walk this share is 5%.
""")

code(r"""
perf = sample_performance(ctx, 2000, CFG.windows, CFG.horizons, seed=SEED)
summary = summarize(perf)

inv = {v: k for k, v in LABELS.items()}
null_hl, null_q05 = {}, {}
for v in VARIANTS:
    for W in CFG.windows:
        b0 = b_hat_under_random_walk(W, variant=v)
        null_q05[(v, W)] = np.quantile(b0, 0.05)
        null_hl[(v, W)] = half_life_under_random_walk(W, v)
keys = [(inv[v], W) for v, W, h in summary.index]
summary["RW half-life (days)"] = [null_hl[k] for k in keys]
reject = perf.assign(rej=[b < null_q05[(v, W)] for v, W, b in zip(perf["variant"], perf["W"], perf["b"])])
summary["rejects RW at 5%"] = reject.groupby(["variant", "W", "h"])["rej"].mean().rename(index=LABELS, level=0)
summary[["median half-life (days)", "RW half-life (days)", "rejects RW at 5%",
         "P(OU wins)", "mean J/day", "median J/day", "no-OU share"]]
""")

md(r"""
## Selecting windows first

OU is meant as a *local* approximation, so the fair test is conditional: select windows where OU looks admissible, then check those out of sample. Two selectors, both based on the window's in-sample fit:

* **$\hat b$ rejects a random walk** at 5% (null simulated per variant, as above).
* **The proof-of-concept CNN** (`ou_judge/cnn.py`), score above its threshold 0.03. Its weights, preprocessing and ticker split were verified by reproducing its own test AUC (0.9871). On our PCA windows it still predicts its own in-window label with AUC 0.979, so it transfers.
""")

code(r"""
sel = reject[reject["valid"]].groupby(["variant", "W", "h", "rej"])["J_per_day"].agg(
    n="size", P_win=lambda s: (s > 0).mean(), mean_J="mean").unstack("rej")
sel.columns = [f"{a} ({'selected' if b else 'rest'})" for a, b in sel.columns]
sel.rename(index=LABELS, level=0)
""")

code(r"""
from ou_judge.config import OUT_DIR
cs = pd.read_csv(OUT_DIR / "cnn_selection.csv")
cs = cs[cs["subset"].isin(["cnn_train", "unseen_data"])]
cs["subset"] = cs["subset"].map({"cnn_train": "CNN training data", "unseen_data": "data after 2020-04 (never seen)"})
cs.set_index(["W", "h", "subset"])[["selected_share", "auc_cnn_for_J>0", "P_win_sel", "P_win_not", "mean_J_sel", "mean_J_not"]]
""")

md(r"""
Both selectors make things **worse**: the selected windows win less often and lose more than the rest, and the CNN's score is at chance (AUC about 0.5) for out-of-sample success, equally on data it was trained on and on data it never saw. Selecting on in-window fit picks windows where noise happened to look like reversion (most windows that pass are false positives, since 5% pass under a pure random walk), and those are also the windows where OU bets hardest. The CNN learned the in-window label well; the in-window label does not carry information about what happens next.

## How strong is the reversion really?

Short windows cannot answer this, so pool everything: the variance ratio of daily residual returns over $q$ days,

$$\mathrm{VR}(q) = \frac{\operatorname{Var}(r_t + \dots + r_{t+q-1})}{q \operatorname{Var}(r_t)},$$

averaged over stocks, 2007 to 2024. A random walk gives 1; mean reversion pushes it below 1. Returns are divided by their trailing 60-day volatility so calm and turbulent periods weigh equally (raw returns in the table below).

Two benchmarks: a block bootstrap over dates (uncertainty), and a **pipeline null**: shuffle the dates of the raw return panel, rebuild the residuals with the same pipeline, and recompute VR. This includes anything the residual construction creates by itself (subtracting a trailing mean and a past-estimated projection induces a little negative autocorrelation).

A two-component model reads the curve: residual level = random walk + OU (Bertram's two-factor spread). If a share $\pi$ of the daily variance comes from the OU part with daily coefficient $b$,

$$\mathrm{VR}(q) = (1 - \pi) + \pi\,\frac{1 - b^q}{q(1 - b)}.$$

A local OU fit implicitly assumes $\pi = 1$.
""")

code(r"""
from ou_judge.reversion import two_component_vr, ou_window_vr
vr = pd.read_csv(OUT_DIR / "reversion_vr.csv")
nul = pd.read_csv(OUT_DIR / "reversion_pipeline_null.csv")
fitp = pd.read_csv(OUT_DIR / "reversion_fit.csv").set_index("returns")
from ou_judge.plotting import SERIES, INK, INK2, MUTED, AXIS, label_end

v = vr[vr["returns"] == "vol-standardized"]
n = nul[nul["returns"] == "vol-standardized"].groupby("q")["VR"].quantile([0.025, 0.975]).unstack()
q = v["q"].values
qq = np.arange(1, 61)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
for ax in (a1, a2):
    ax.fill_between(n.index, n[0.025], n[0.975], facecolor="none", edgecolor=AXIS, hatch="///", lw=0, label="pipeline null (95%)")
    ax.fill_between(q, v["boot_lo"], v["boot_hi"], color=INK, alpha=0.12, lw=0)
    ax.plot(q, v["VR"], "o-", color=INK, ms=5, label="observed (95% bootstrap band)")
    f = fitp.loc["vol-standardized"]
    ax.plot(qq, two_component_vr(qq, f["pi"], f["b"]), color=SERIES[2], lw=2, ls="--",
            label=f"RW + OU fit: {f['pi']:.0%} reverting, half-life {f['half_life']:.0f}d")
    ax.axhline(1, color=MUTED, lw=1)
    ax.set_xlabel("horizon q (days)")
a1.set_ylabel("variance ratio VR(q)"); a1.set_title("Pooled variance ratio of residual returns")
a1.legend(fontsize=8, loc="lower left"); a1.set_ylim(0.84, 1.03)
for c, (W, hl) in zip(SERIES[:2], [(60, 8.1), (126, 16.4)]):
    a2.plot(qq, ou_window_vr(qq, hl), color=c, lw=2, label=f"what a typical W = {W} fit claims (pure OU, half-life {hl:.0f}d)")
a2.set_title("Compared with what the windowed OU fits claim"); a2.set_ylim(0, 1.05)
a2.legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.show()
fitp[["pi", "pi_lo", "pi_hi", "half_life", "hl_lo", "hl_hi"]]
""")

code(r"""
per = pd.read_csv(OUT_DIR / "reversion_periods.csv")
per[["period", "VR5", "VR5_lo", "VR5_hi", "VR20", "VR20_lo", "VR20_hi"]].set_index("period")
""")

md(r"""
**Reading it.**

* **There is real mean reversion**, well outside the pipeline null: $\mathrm{VR}(20) \approx 0.95$ and $\mathrm{VR}(60) \approx 0.88$ (vol-standardized; 0.88 and 0.79 raw, so turbulent periods revert more).
* **It lives at weeks to months, not days.** $\mathrm{VR}(5)$ is indistinguishable from 1.
* **It is a minority of the variation.** The RW + OU fit puts about 20% to 27% of daily residual variance in a mean-reverting component (half-life roughly 10 to 22 days, wide band); the rest behaves like a random walk.
* **This is where the local OU fits go wrong.** A pure OU fit treats the whole deviation from its mean as reverting ($\pi = 1$), so it expects most of a deviation to disappear within weeks (right panel), while in the data only about a quarter of the variation reverts. That is the overbetting seen in the forecasts, now measured directly.
* **It varies over time.** $\mathrm{VR}(20)$ is below 1 in every two-year period, clearly so in 2007 to 2008 and 2011 to 2020 (strongest in 2007 to 2008, 2011 to 2012 and 2019 to 2020), and not distinguishable from 1 in 2009 to 2010 and 2021 to 2024. Per-period RW + OU fits are not reliable (two years cannot separate $\pi$ from $b$), so only the VR values are shown.

## What we see

1. **The fitted mean reversion is mostly the estimator.** For every variant the fitted half-life on real residuals is only slightly shorter than what the same estimator finds on a pure random walk, and it roughly doubles when the window doubles; a real reversion speed would not depend on how long we look. Only 5% to 9% of windows reject "random walk" at the 5% level, against 5% by pure chance.
2. **Avellaneda-Lee and detrending look more mean reverting and forecast worse.** Cumulating in-window regression residuals (which sum to zero) and removing a fitted line both create apparent reversion by construction; their random-walk benchmarks are correspondingly shorter. Pulling harder towards a mean that is not real costs more out of sample.
3. **When OU wins, it wins small; when it loses, it loses big.** The individual windows show it: most of the time the realised path stays inside both cones and OU edges out the RW slightly, but a single jump against the forecast (BAC, early January 2021) wipes out many days of small gains, partly because OU's fitted variance is narrower than the RW's.
4. **The plain fit is the least bad**, and is close to a random walk with a weak pull.
5. **Selecting on in-window fit backfires**, for the $\hat b$ test and for the CNN alike.
6. **Mean reversion exists, but it is a minority component at weeks-to-months horizons**: roughly a quarter of the daily residual variance, half-life of two to four weeks, the rest a random walk. A pure OU model is the wrong local model for that: it attributes all variation to the reverting part.

## Questions this raises

* **The local model.** Should the local model be random walk plus OU (Bertram's two-factor spread, which is also a local-level plus OU state-space model a Kalman filter can track) instead of pure OU? Its forecast would only pull back the reverting part of a deviation.
* **The horizon.** The reversion sits at 10 to 60 days, so $h = 5$ is too short to see it; targets and fits should live at that scale.
* **"When".** The strength moves over time (strongest in 2007 to 2008, 2011 to 2012 and 2019 to 2020; absent in 2009 to 2010 and since 2021). A detect stage could target the future reversion strength itself (for example the variance ratio of the coming weeks), which needs no OU fit in the label.
* **Setting.** Is 25% reverting variance a property of these 95 large caps? A broader universe (WRDS) would show whether it is stronger elsewhere.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "ou_fit_check.ipynb"
nbf.write(nb, out)
print("wrote", out)
