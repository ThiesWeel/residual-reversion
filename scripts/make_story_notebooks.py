"""Write notebooks/story/*.ipynb: the project told as one argument, step by step.

The argument: the original plan was a chain (residualize, fit OU to the spread, read signals,
learn when OU works, say when OU works). Every step after the first takes the residualization as
given, and there is no residualization with a mathematical ground truth. So the steps after it
move whenever it moves, and the question has to change.

Each notebook runs on synthetic data from residual_reversion/synthetic.py (where the truth is
known) and on the aggregate tables in results/, so it runs anywhere, without CRSP. Execute with:
    jupyter nbconvert --to notebook --execute --inplace notebooks/story/*.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "story"

SETUP = r"""
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "residual_reversion").is_dir())
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from residual_reversion.plotting import use_style, SERIES, INK, INK2, MUTED, AXIS, GRID, label_end, zero_line
RES = ROOT / "results"
use_style()
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
"""


def notebook(name, parts):
    nb = nbf.v4.new_notebook()
    cells = []
    for kind, text in parts:
        text = text.strip("\n")
        cells.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    nb["cells"] = [cells[0], nbf.v4.new_code_cell(SETUP.strip()), *cells[1:]]
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT / name)


# ---------------------------------------------------------------------------------------------
notebook("00_the_original_idea.ipynb", [("md", r"""
# 0. The original idea: a chain from residuals to a statement about OU

The project started from one plan. Mean reversion, if it exists in equities, should live in the part of a stock's return that the market and other common factors do not explain. So:

| Step | What it does | Output |
|---|---|---|
| **0. Residualize** | Remove the common part of each stock's return | a residual return $\Delta Y_{i,t}$ |
| **1. Spread and OU fit** | Cumulate the residual into a spread $Y$ and fit an Ornstein-Uhlenbeck model to a rolling window | speed $b$, half life, equilibrium, s-score |
| **2. Signals and patterns** | Read the fitted model: is the window mean reverting, is the spread far from its equilibrium? | entry signals, features |
| **3. ML layer** | Learn from those features **when** the OU model works | a judge: trust OU now or not |
| **4. Statement** | Say when, and how well, OU describes residual spreads | the research result |

This notebook walks one stock through steps 0 to 2 on a synthetic market, where the true residual is known, so every step can be checked. The point to keep in mind: **steps 1 to 4 all take step 0 as given.** Notebook 1 asks whether step 0 has a right answer.
"""), ("md", r"""
## A synthetic market

300 stocks over 900 days. Returns are a market factor, 10 industry factors and 3 style factors, plus an idiosyncratic part. That idiosyncratic part is a random walk plus a planted OU component: 30% of its daily variance mean reverts, with daily AR coefficient $b = 0.8$ (a half life of about 3 days). Code: `residual_reversion/synthetic.py`.
"""), ("code", r"""
from residual_reversion.synthetic import simulate_market
from residual_reversion.residualizers import collect_residuals
from residual_reversion.dependence import window_ou

sm = simulate_market(T=900, N=300, n_industries=10, n_style=3, ou_share=0.3, b=0.8, idio_vol=0.01, seed=7)
L = 250
res = collect_residuals(sm.panel, window=L, ks=(14,), k_fast=14, fast_windows=(63,), ewma_half_life=60)
i = 0                                                    # the stock we follow
dates = sm.panel.ret.index
x = sm.panel.ret.values[:, i] - sm.panel.rf.values
dY = res["pca14"][:, i]                                  # step 0: PCA with the true number of factors (14)
"""), ("md", r"""
## Step 0: residualize

PCA on the last 250 days of all 300 stocks gives the common factors; the stock's residual on day $t$ is its return minus what those factors explain, $\Delta Y_t = \log(1 + r_t) - \log(1 + \hat r_t)$. Here PCA uses the true number of factors, 14, so the residual should track the planted idiosyncratic part closely.
"""), ("code", r"""
t0 = L
fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
ax = axes[0]
ax.plot(dates[t0:], np.cumsum(x[t0:]), color=MUTED, lw=1.2, label="the stock's excess return")
ax.plot(dates[t0:], np.cumsum(dY[t0:]), color=SERIES[0], lw=1.5, label="its residual")
ax.set_title("Step 0: most of a stock's movement is common, the residual is what is left")
ax.set_ylabel("cumulative log return"); ax.legend(loc="upper right")
ax = axes[1]
ax.plot(dates[t0:], np.cumsum(sm.idio.values[t0:, i]), color=SERIES[1], lw=1.5, label="true idiosyncratic part (known here)")
ax.plot(dates[t0:], np.cumsum(dY[t0:]), color=SERIES[0], lw=1.0, ls="--", label="estimated residual")
ax.set_title("On synthetic data the estimate can be checked against the truth")
ax.set_ylabel("cumulative"); ax.legend(loc="upper left")
plt.tight_layout(); plt.show()
ok = np.isfinite(dY)
print(f"correlation of the estimated with the true daily residual: {np.corrcoef(dY[ok], sm.idio.values[ok, i])[0, 1]:.3f}")
"""), ("md", r"""
**Reading it.** Day by day the estimate is close to the truth (correlation about 0.96). Cumulated into a spread, it still drifts away from the true one. The factor model's intercept $\alpha$, the stock's average excess return over the last 250 days, is removed every day, and the true idiosyncratic part has no such drift. Whether to remove a rolling $\alpha$ is itself a choice in step 0, and the spread of step 1 inherits it.

## Steps 1 and 2: fit OU to a rolling window, read a signal

On each day, the last $W = 60$ residuals are cumulated into a spread $Y_1 \dots Y_W$ and an AR(1), the discrete OU model, is fitted:

$$Y_j = a + b\,Y_{j-1} + \varepsilon_j, \qquad \text{half life} = \frac{\ln 2}{-\ln b}, \qquad s = \frac{Y_W - m}{\sigma_{eq}},\ m = \frac{a}{1-b},\ \sigma_{eq} = \frac{\operatorname{sd}(\varepsilon)}{\sqrt{1-b^2}}.$$

A window is **admissible** when $0 < b < 1$ and the mean-reversion time $-1/\ln b$ is below $W/2$ days, the rule of Avellaneda and Lee (2010). In an admissible window the s-score gives a signal: buy the spread below $-1.25$, sell it above $+1.25$. Code: `residual_reversion/dependence.py`, `window_ou`.
"""), ("code", r"""
W, h = 60, 5
rows = []
for t in range(L + W, len(dates) - h):
    o = window_ou(dY[t - W + 1:t + 1, None], dY[t + 1:t + 1 + h, None])
    rows.append({"date": dates[t], **{k: v[0] for k, v in o.items()}})
ou = pd.DataFrame(rows).set_index("date")

fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
ax = axes[0]
ax.plot(ou.index, ou.half_life.clip(upper=60), color=SERIES[0], lw=1.2)
ax.axhline(np.log(2) / -np.log(0.8), color=SERIES[1], lw=1, ls="--")
label_end(ax, ou.index[-1], np.log(2) / -np.log(0.8), "true OU half life", color=SERIES[1])
ax.set_title("Step 1: the fitted half life of the 60 day window, day by day")
ax.set_ylabel("half life (days, capped at 60)")
ax = axes[1]
ax.plot(ou.index, ou.s, color=INK2, lw=0.9)
for lvl in (-1.25, 1.25):
    ax.axhline(lvl, color=AXIS, lw=1, ls="--")
buy, sell = ou.signal == 1, ou.signal == -1
ax.scatter(ou.index[buy], ou.s[buy], color=SERIES[2], s=14, zorder=3, label="buy the spread")
ax.scatter(ou.index[sell], ou.s[sell], color=SERIES[3], s=14, zorder=3, label="sell the spread")
ax.set_title("Step 2: the s-score and the signals it gives in admissible windows")
ax.set_ylim(-5, 5); ax.set_ylabel("s-score (clipped at 5)"); ax.legend(loc="lower left", ncol=2)
plt.tight_layout(); plt.show()
print(f"admissible windows: {ou.admissible.mean():.0%}; signals on {np.mean(ou.signal != 0):.0%} of days")
"""), ("md", r"""
**Reading it.** Even with the true factors removed, the fitted half life jumps around far more than the true one (about 3 days), because a 60 day window holds little information about a single AR coefficient, and part of the residual is a random walk. The signals are what step 3 would learn from.

## Steps 3 and 4: what the ML layer was meant to learn

Each window has an outcome over the next $h = 5$ days: does the OU forecast $m + b^h (Y_W - m)$ beat the random walk forecast $Y_W$? The ML layer was meant to predict that outcome from the window's features, and step 4 would then say in which conditions OU works. The earlier version of this project (v0, in `archive/`) built exactly that, with LightGBM and CNN judges.
"""), ("code", r"""
def chain_outcomes(ou_share):
    # steps 0 to 2 on every stock of a market, with or without planted reversion; windows every 5 days
    m = simulate_market(T=900, N=300, n_industries=10, n_style=3, ou_share=ou_share, b=0.8, idio_vol=0.01, seed=7)
    D = collect_residuals(m.panel, window=L, ks=(14,), k_fast=14, fast_windows=(63,), ewma_half_life=60)["pca14"]
    adm, wins, pnl = [], [], []
    for t in range(L + W, len(D) - h, 5):
        blk = D[t - W + 1:t + 1 + h]
        o = window_ou(blk[:W], blk[W:])
        adm.append(o["admissible"].mean()); wins.append(np.mean(o["err_ou"] < o["err_rw"]))
        pnl += list(o["signal_pnl"][o["signal"] != 0])
    pnl = np.array(pnl)
    return {"admissible windows": np.mean(adm), "OU forecast beats random walk": np.mean(wins),
            "signals": len(pnl), "signal hit rate": np.mean(pnl > 0), "mean signal outcome (bp)": 1e4 * pnl.mean()}

display(pd.DataFrame({"30% of residual variance reverts": chain_outcomes(0.3),
                      "no reversion at all": chain_outcomes(0.0)}).T)
"""), ("md", r"""
**What the ML layer would have faced.** Over all 300 stocks:

* **The admissibility check barely separates the two markets.** Most windows of a pure random walk pass it too: an AR(1) slope fitted on 60 days is biased towards reversion, so random walks often look mean reverting.
* **The OU forecast loses to the random walk in both markets.** A noisy estimate of $b$ costs more than the reversion gains over 5 days.
* **Only the signal's average outcome tells them apart:** a hit rate a few points above 50% with real reversion, about 50% without.

So even with a perfect step 0, the information a judge could learn from is a small average effect over many windows, not a clear per-window verdict.

Every number in this chain, the half life, admissibility, the signal and whether OU wins, is computed from the residual of step 0. Here step 0 was perfect: the true factor count, on a market built from factors. **On real data there is no true factor count to use.** Notebook 1 shows that, and notebook 2 measures what it does to steps 1 to 4.
""")])


# ---------------------------------------------------------------------------------------------
notebook("01_no_ground_truth.ipynb", [("md", r"""
# 1. Step 0 has no ground truth

To residualize is to decide what is "common" in a stock's return. There are many defensible answers, and each one is an assumption:
"""), ("code", r"""
from residual_reversion.residualizers import METHODS
display(pd.DataFrame({"assumption about what is common": METHODS}))
"""), ("md", r"""
This notebook makes three points:

1. **Even when a true answer exists, the best estimate of it depends on the sample.** On synthetic data the truth is known, and still the method closest to it changes with the window length and the number of stocks.
2. **Random matrix theory counts what can be told apart from noise, not what exists.**
3. **On the real data, reasonable rules for the number of factors disagree by two orders of magnitude.**

## 1. On synthetic data: the truth is known, and the best method still depends on the sample

A market with 14 true factors (market, 10 industries, 3 styles). Each method's daily residual is compared with the true idiosyncratic return. Two settings: a long window with many stocks, and a short window with few stocks.
"""), ("code", r"""
from residual_reversion.synthetic import simulate_market
from residual_reversion.residualizers import collect_residuals

def closeness(N, L, seed=3):
    sm = simulate_market(T=L + 250, N=N, n_industries=10, n_style=3, idio_vol=0.01, seed=seed)
    fw = min(63, L // 2)
    res = collect_residuals(sm.panel, window=L, ks=(1, 2, 6, 14, 50), k_fast=14, fast_windows=(fw,), ewma_half_life=L / 4)
    u = sm.idio.values[L:]
    out = {}
    for name, e in res.items():
        e = e[L:]; ok = np.isfinite(e)
        out[name.replace(f"_L{fw}", "_fast")] = np.corrcoef(e[ok], u[ok])[0, 1]
    return pd.Series(out)

close = pd.DataFrame({"long window (250 days), 300 stocks": closeness(300, 250),
                      "short window (80 days), 60 stocks": closeness(60, 80)})
order = ["raw", "market", "market+FF12", "pca1", "pca2", "pca6", "pca14", "pca50", "pca_rmt", "pca14_fast", "pca14_ewma"]
close = close.reindex([o for o in order if o in close.index])
fig, ax = plt.subplots(figsize=(9, 3.8))
xs = np.arange(len(close))
for j, (col, color) in enumerate(zip(close.columns, SERIES)):
    ax.bar(xs + (j - 0.5) * 0.38, close[col], width=0.38, color=color, label=col)
ax.set_xticks(xs, close.index, rotation=35, ha="right")
ax.set_ylim(0, 1.0); ax.set_ylabel("correlation with the true residual")
ax.set_title("The true factor count (14) is best only when the sample is large")
ax.set_ylim(0, 1.15); ax.legend(loc="upper left", ncol=2)
plt.tight_layout(); plt.show()
display(close.T.round(3))
"""), ("md", r"""
**Reading it.** With a long window and many stocks, PCA with the true $k = 14$ is close to the best. With a short window and few stocks, fewer factors do as well or better: estimating 14 factors from 80 days adds more error than leaving weak factors in, and 50 factors are far worse. (market+FF12 does well here because the synthetic industries are exactly the industry labels; real industry codes only approximate the true groups.) The best residualization is a property of the truth **and** of the sample, even here, where the truth is a simple factor model.

## 2. Random matrix theory: what can be distinguished, not what exists

For $N$ series of $T$ observations of pure noise, the eigenvalues of the sample correlation matrix follow the Marchenko-Pastur law, with upper edge $\lambda_+ = (1 + \sqrt{N/T})^2$. Eigenvalues above the edge are signal. Code: `residual_reversion/residuals.py`, `mp_edge`.
"""), ("code", r"""
from residual_reversion.residuals import mp_edge
rng = np.random.default_rng(0)
N, T = 300, 250
def eig(X):
    Z = (X - X.mean(0)) / X.std(0)
    return np.sort(np.linalg.eigvalsh(Z.T @ Z / len(Z)))[::-1]
noise = eig(rng.standard_normal((T, N)))
sm = simulate_market(T=T, N=N, n_industries=10, n_style=3, idio_vol=0.01, seed=3)
real_like = eig(sm.panel.ret.values)
q = N / T
lo, hi = (1 - np.sqrt(q)) ** 2, mp_edge(N, T)
grid = np.linspace(lo, hi, 300)
dens = np.sqrt(np.maximum((hi - grid) * (grid - lo), 0)) / (2 * np.pi * q * grid)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
ax = axes[0]
ax.hist(noise, bins=50, density=True, color=AXIS)
ax.plot(grid, dens, color=SERIES[0], lw=2)
ax.axvline(hi, color=SERIES[1], ls="--", lw=1)
ax.annotate("noise edge", (hi, 2.5), xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8, color=INK2)
ax.set_title("Pure noise: eigenvalues follow Marchenko-Pastur"); ax.set_xlabel("eigenvalue")
ax = axes[1]
ax.scatter(np.arange(1, 31), real_like[:30], color=[SERIES[0] if v > hi else MUTED for v in real_like[:30]], s=18)
ax.axhline(hi, color=SERIES[1], ls="--", lw=1)
ax.annotate("noise edge", (30, hi), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=INK2)
ax.set_yscale("log"); ax.set_xlabel("eigenvalue rank")
ax.set_title(f"14 true factors: {np.sum(real_like > hi)} rise above the edge")
plt.tight_layout(); plt.show()
"""), ("md", r"""
**Reading it.** The edge separates what the sample can tell apart from noise. Weak true factors fall below it. Counting eigenvalues above the edge answers "how many directions can this sample resolve", which depends on $N$ and $T$, not "how many factors exist".

**The edge also assumes clean noise.** Marchenko-Pastur holds for independent, identically distributed noise. Stock returns have fat tails and volatility clustering, which widen the real noise bulk beyond the theoretical edge, so noise eigenvalues poke above it and are counted as factors. Other rules make other assumptions (`residual_reversion/factor_count.py`):

| Rule | Idea | Reference |
|---|---|---|
| Marchenko-Pastur (Laloux) | eigenvalues above the i.i.d. noise edge | Laloux, Cizeau, Bouchaud and Potters 1999 |
| largest eigengap | where the biggest drop between eigenvalues sits | |
| Ahn-Horenstein | largest ratio of consecutive eigenvalues | Ahn and Horenstein 2013 |
| Bai-Ng | penalized fit, $IC_{p2}$ | Bai and Ng 2002 |
| Onatski | estimates the edge of the noise bulk from the spacing of the eigenvalues themselves, so correlated and heteroskedastic noise is allowed | Onatski 2010 |

Five true factors, once with clean Gaussian noise and once with fat tailed (Student $t_3$) noise and a shared volatility path:
"""), ("code", r"""
from residual_reversion.factor_count import all_counts
def eig_t(X):
    Z = (X - X.mean(0)) / X.std(0)
    return np.sort(np.linalg.eigvalsh(Z @ Z.T / len(Z)))[::-1]
N, T = 600, 252
rows = {}
for seed in range(5):
    rng = np.random.default_rng(seed)
    B = 0.6 * rng.standard_normal((N, 5))
    clean = rng.standard_normal((T, 5)) @ B.T + rng.standard_normal((T, N))
    vol = np.exp(np.cumsum(rng.standard_normal(T) * 0.15))[:, None]
    rough = vol * (rng.standard_normal((T, 5)) @ B.T + rng.standard_t(3, (T, N)))
    rows[("clean noise", seed)] = all_counts(eig_t(clean), N, T)
    rows[("fat tails, volatility clustering", seed)] = all_counts(eig_t(rough), N, T)
counts = pd.DataFrame(rows).T
counts.columns = ["Marchenko-Pastur", "largest gap", "Ahn-Horenstein", "Bai-Ng", "Onatski"]
display(counts.groupby(level=0).agg(lambda s: f"{s.min()} to {s.max()}"))
"""), ("md", r"""
**Reading it.** With clean noise every rule finds the 5 factors. With fat tails and volatility clustering, Marchenko-Pastur counts far too many, and so does Bai-Ng in some draws; Onatski finds 5 every time. Onatski is not "the right rule" either: it is conservative and can miss weak factors. Each rule is right under its own assumptions about the noise, and the assumptions cannot be checked on real data.

## 3. On the real data: reasonable rules disagree

On CRSP (point-in-time top 25%, 2000 to 2025) the truth cannot be checked. What can be checked is whether reasonable rules for the number of factors agree. Source: `results/k_choice.csv` and `results/residualization_scores.csv`, from `scripts/run_choose_residualization.py`; `results/dependence_spectrum.csv`, from `scripts/run_residualization_dependence.py`.
"""), ("code", r"""
display(pd.read_csv(RES / "k_choice.csv")[["rule", "k", "note"]])
"""), ("code", r"""
sc = pd.read_csv(RES / "residualization_scores.csv")
pca = sc[sc.method.str.fullmatch(r"pca\d+")].assign(k=lambda d: d.method.str[3:].astype(int))
curve = pca.groupby(["horizon", "k"]).excess_corr2.mean().unstack("horizon")
ref = sc.groupby(["horizon", "method"]).excess_corr2.mean().unstack("horizon")

fig, ax = plt.subplots(figsize=(7, 3.8))
for color, col in zip(SERIES, ["daily", "5-day"]):
    ax.plot(curve.index, curve[col], color=color, marker="o", ms=3, label=f"PCA, {col} returns")
for name, ls in (("market", ":"), ("market+FF12", "--")):
    ax.axhline(ref.loc[name, "daily"], color=MUTED, ls=ls, lw=1)
    label_end(ax, 200, ref.loc[name, "daily"], name, color=MUTED)
ax.set_xscale("log"); ax.set_xlabel("number of PCA factors k")
ax.set_ylabel("excess squared correlation\nleft in the residuals")
ax.set_title("Out of sample, more factors always look better")
ax.legend(loc="upper right")
plt.tight_layout(); plt.show()
"""), ("md", r"""
Each day, the eigenvalues of the correlation matrix of the last 252 days give one count per rule. Monthly medians of those daily counts (each window is the trailing year, so a crisis shows up in the months after it starts):
"""), ("code", r"""
spec = pd.read_csv(RES / "dependence_spectrum.csv", parse_dates=["date"]).set_index("date")
rules = {"k_mp": "Marchenko-Pastur", "k_onatski": "Onatski", "k_bai_ng": "Bai-Ng", "k_gap": "largest gap",
         "k_ah": "Ahn-Horenstein"}
m = spec[list(rules)].resample("ME").median()
fig, ax = plt.subplots(figsize=(10, 4))
for color, (col, name) in zip(SERIES, rules.items()):
    ax.plot(m.index, m[col], color=color, lw=1.5, label=name)
for start, end in (("2008-09-01", "2009-12-31"), ("2020-02-15", "2020-12-31")):
    ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=GRID, alpha=0.6, lw=0)
ax.set_ylim(0, None); ax.set_ylabel("number of factors")
ax.set_title("Five rules for the number of factors, five answers")
ax.legend(loc="upper left", ncol=5, fontsize=8)
plt.tight_layout(); plt.show()
q = spec[list(rules)].describe(percentiles=[.1, .5, .9]).loc[["10%", "50%", "90%"]].rename(columns=rules)
display(q.T.rename(columns={"50%": "median"}).astype(int))
display(spec[list(rules)].groupby(spec.index.year).median().loc[[2006, 2007, 2008, 2009, 2010, 2019, 2020, 2021]]
        .rename(columns=rules).astype(int))
"""), ("md", r"""
**Reading it.**

* **Decorrelation has no turning point.** Each extra factor removes a little more co-movement out of sample, up to $k = 200$. A criterion that always prefers more cannot choose.
* **The spectral rules disagree, and not only by a little.** Their medians and ranges are in the table above; the largest gap and Ahn-Horenstein point to a handful of factors, Marchenko-Pastur to about 18.
* **Crises move most of them up.** When the window holds 2008 to 2009, Marchenko-Pastur rises from about 17 to 21, Onatski from 3 to 7 and Bai-Ng from 3 to 6. Whether that is more real structure or a wider noise bulk cannot be told apart on real data.
* **So $k = 18$ is a choice, not a measurement.** It was fixed before any reversion result (the noise edge: every direction distinguishable from noise is removed), which keeps it honest, but it does not make it true. Onatski's median count over 2000 to 2014 is 2, so PCA with Onatski's $k$ is the same method as PCA with $k = 2$ in notebook 2.

Step 0 has no ground truth. Notebook 2 measures what that does to steps 1 to 4.
""")])
# ---------------------------------------------------------------------------------------------
notebook("01b_counting_factors.ipynb", [("md", r"""
# 1b. Counting factors: a closer look at Marchenko-Pastur and Onatski

Notebook 1 showed that rules for the number of PCA factors $k$ disagree on the real data: Marchenko-Pastur says about 18, Onatski (2010) about 3. This notebook asks why, and what it means for the choice $k = 18$.

* **A.** On synthetic data with a known number of factors: when is each rule right?
* **B.** Onatski's own tuning constants: how much do they move its answer on the real data?
* **C.** Both rules over time on the real data, crises included.
* **D.** Does a $k$ that is re-chosen every day destabilize the OU fit?
* **E.** Downstream: how much does a wrong $k$ cost the OU fit, in either direction?

Code: `residual_reversion/factor_count.py`, `scripts/run_onatski_dynamic.py`.
"""), ("md", r"""
## A. When is each rule right?

Eight true factors, with strong or weak loadings, three kinds of noise, windows of 60, 126 and 252 days, and 300 or 1,000 stocks. Each cell is the median count over 8 simulated samples; the right answer is 8. The real data is closest to the bottom of each block (252 days, 1,000 stocks).
"""), ("code", r"""
import itertools
from residual_reversion.factor_count import all_counts, onatski_detail
def eig(X):
    Z = (X - X.mean(0)) / X.std(0)
    lam = np.sort(np.linalg.eigvalsh(Z @ Z.T / len(Z)))[::-1]
    return np.r_[lam, np.zeros(max(0, 45 - len(lam)))]
K = 8
rows = []
for T, N, strength, noise in itertools.product((60, 126, 252), (300, 1000), ("strong", "weak"),
                                               ("Gaussian", "fat tails and volatility clustering", "weak clusters in the noise")):
    s = 0.6 if strength == "strong" else 0.25
    for seed in range(8):
        rng = np.random.default_rng(seed)
        common = rng.standard_normal((T, K)) @ (s * rng.standard_normal((N, K))).T
        if noise == "Gaussian":
            X = common + rng.standard_normal((T, N))
        elif noise.startswith("fat"):
            X = np.exp(np.cumsum(rng.standard_normal(T) * 0.15))[:, None] * (common + rng.standard_t(3, (T, N)))
        else:
            g = rng.integers(0, 40, N)
            X = common + rng.standard_normal((T, N)) + 0.35 * rng.standard_normal((T, 40))[:, g]
        rows.append({"noise": noise, "factors": strength, "T": T, "N": N, **all_counts(eig(X), N, T)})
grid = pd.DataFrame(rows).groupby(["noise", "factors", "T", "N"])[["k_mp", "k_onatski", "k_bai_ng", "k_gap", "k_ah"]].median()
grid.columns = ["Marchenko-Pastur", "Onatski", "Bai-Ng", "largest gap", "Ahn-Horenstein"]
grid = grid.astype(int)
display(grid.style.map(lambda v: "background-color: #d7ead9" if v == K else ("background-color: #f6d5c8" if abs(v - K) > 3 else "")))
"""), ("md", r"""
**Reading it.** Green is right, orange is off by more than 3.

* **Gaussian noise:** every rule is right, except some with weak factors in short windows.
* **Fat tails and volatility clustering:** Marchenko-Pastur overcounts, and more so with more data: about 19 with strong factors and about 31 with weak ones, in the setting closest to the real data. Onatski is exactly right with strong factors and finds **none** of the weak ones. Bai-Ng is in between.
* **Weak clusters in the noise:** small correlated groups that are arguably neither factor nor noise. Most rules still find 8.

In the regime that resembles stock returns (fat tails, volatility clustering, factors of mixed strength) the two leading rules err in **opposite directions**: Marchenko-Pastur counts noise as factors, Onatski counts weak factors as noise. On CRSP they say 18 and 3. The truth may lie anywhere between, and nothing in the data says where.

## B. Onatski's own tuning

Onatski's threshold is $\delta = c\,|\hat\beta|$, with $\hat\beta$ the slope of eigenvalues $\lambda_j \dots \lambda_{j+n-1}$ on $(j-1)^{2/3}$, starting from $j = r_{max} + 1$. He chose $c = 2$ and $n = 5$ from simulations. Recomputed on the saved eigenvalues of every 5th day of the real data:
"""), ("code", r"""
spec = pd.read_csv(RES / "dependence_spectrum.csv", parse_dates=["date"]).set_index("date")
lam = spec[[f"lam{j}" for j in range(1, 41)]].values
rows = []
for c, n_pts, r_max in itertools.product((1.5, 2.0, 2.5), (5, 7), (10, 20, 30)):
    k = np.array([onatski_detail(l, r_max, c, n_pts)[0] for l in lam[::5]])
    rows.append({"c": c, "points": n_pts, "r_max": r_max, "median k": int(np.median(k)),
                 "10%": int(np.percentile(k, 10)), "90%": int(np.percentile(k, 90))})
display(pd.DataFrame(rows).pivot_table(index=["c", "points"], columns="r_max", values="median k"))
"""), ("md", r"""
**Reading it.** $r_{max}$ does not matter at all; $c$ moves the median between 2 and 4. Onatski's tuning is a small source of uncertainty compared with the gap between rules (3 against 18). The question "is $\delta$ right?" matters less than the question "which noise model is right?", and that one cannot be answered from the data.

## C. Over time, crises included
"""), ("code", r"""
det = [onatski_detail(l) for l in lam]
spec["k_onatski_check"], spec["delta"] = [d[0] for d in det], [d[1] for d in det]
m = spec[["k_mp", "k_onatski", "delta"]].resample("ME").median()
fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
for ax in axes:
    for start, end in (("2008-09-01", "2009-12-31"), ("2020-02-15", "2020-12-31")):
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=GRID, alpha=0.7, lw=0)
ax = axes[0]
ax.plot(m.index, m.k_mp, color=SERIES[0], lw=1.5, label="Marchenko-Pastur")
ax.plot(m.index, m.k_onatski, color=SERIES[1], lw=1.5, label="Onatski")
ax.set_ylim(0, None); ax.set_ylabel("number of factors"); ax.legend(loc="center right")
ax.set_title("Both counts rise when the window holds a crisis (shaded: 2008 to 2009, 2020)")
ax = axes[1]
ax.plot(m.index, m.delta, color=SERIES[1], lw=1.2)
ax.set_ylabel("Onatski threshold delta"); ax.set_yscale("log")
ax.set_title("Onatski's threshold adapts to each window")
plt.tight_layout(); plt.show()
display(spec[["k_mp", "k_onatski", "delta"]].groupby(spec.index.year).median().loc[[2005, 2007, 2008, 2009, 2010, 2017, 2019, 2020, 2021]].round(2))
"""), ("md", r"""
**Reading it.** Each day's window is the trailing year, so a crisis shows up in the windows that contain it. Both counts rise in 2008 to 2009 and in 2020, and Onatski's threshold moves with the window. Whether the extra eigenvalues are real crisis factors or a wider noise bulk is exactly what the two rules disagree about, so the crisis peaks cannot settle it either.

## D. Does a k that switches every day destabilize the OU fit?

The methods compared in notebook 2 keep one definition of "common" over an OU window; methods whose $k$ is re-chosen daily by a rule that jumps were left out. This checks what that protects against: PCA with Onatski's daily count ($k$ between 1 and 18, re-chosen every day) against PCA with $k = 2$ fixed (Onatski's median) and with $k = 18$. Source: `results/onatski_dynamic.csv`, from `scripts/run_onatski_dynamic.py`.
"""), ("code", r"""
dyn = pd.read_csv(RES / "onatski_dynamic.csv", parse_dates=["date"])
pair = dyn[(dyn.a == "pca2") & (dyn.b == "pca_onatski_dyn")].copy()
print(f"60 day OU windows in which k switched at least once: {np.mean(pair.switches > 0):.0%} "
      f"(median {pair.switches.median():.0f} switches, k range within a window up to {pair.k_max.max() - pair.k_min.min()})")
pair["bucket"] = pd.cut(pair.switches, [-1, 0, 2, 5, 10, 1000], labels=["0", "1 to 2", "3 to 5", "6 to 10", "more than 10"])
display(pair.groupby("bucket", observed=True)[["rank_corr_b", "signal_same", "signal_opposite"]].mean()
        .assign(windows=pair.groupby("bucket", observed=True).size()).round(3))
dm = pd.read_csv(RES / "onatski_dynamic_methods.csv")
display(dm.groupby("method")[["share_admissible", "ou_beats_rw", "signal_hit"]].mean().round(4))
"""), ("md", r"""
**Reading it.** Onatski's daily count switches inside two thirds of all 60 day windows. Switching does **not** make the OU fit worse on average: the share of admissible windows, the OU forecast and the signal hit rate are the same for the switching and the fixed versions. It makes the fit **different**: the share of signals the two versions share falls from about 69% in windows without a switch to about 57% in windows with more than 10. So a switching $k$ adds disagreement that comes from the rule's day to day noise, not from the market, which is why the comparison in notebook 2 keeps $k$ fixed. (Windows without a switch can still differ, when $k$ is fixed at a value other than 2.)

## E. What does a wrong k cost downstream?

On the synthetic market of notebook 0 (14 true factors), each choice of $k$ is scored by how well its 60 day OU fits rank the stocks by speed, compared with the fits on the true residual.
"""), ("code", r"""
from residual_reversion.synthetic import simulate_market
from residual_reversion.residualizers import collect_residuals
from residual_reversion.dependence import window_ou
def rank(v):
    return np.argsort(np.argsort(v)).astype(float)
sm = simulate_market(T=650, N=400, n_industries=10, n_style=3, ou_share=0.3, b=0.8, idio_vol=0.01, seed=11)
ks = (1, 2, 3, 6, 10, 14, 18, 30, 50)
res = collect_residuals(sm.panel, window=250, ks=ks, k_fast=14, fast_windows=(), al=(14, 60))
u, W = sm.idio.values, 60
score = {k: [] for k in ks}
for t in range(250 + W, 645, 10):
    bt = window_ou(u[t - W + 1:t + 1])["b"]
    for k in ks:
        e = res[f"pca{k}"][t - W + 1:t + 1]
        ok = np.isfinite(e).all(0)
        score[k].append(np.corrcoef(rank(bt[ok]), rank(window_ou(e[:, ok])["b"]))[0, 1])
sc = pd.Series({k: np.mean(v) for k, v in score.items()})
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(sc.index, sc.values, color=SERIES[0], marker="o")
ax.axvline(14, color=MUTED, ls="--", lw=1); ax.annotate("true k", (14, sc.min()), xytext=(4, 0), textcoords="offset points",
                                                       fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_xticks(ks, [str(k) for k in ks])
ax.set_xlabel("number of PCA factors removed"); ax.set_ylabel("rank correlation of OU speed\nwith the truth")
ax.set_title("Removing too few factors costs far more than removing too many")
plt.tight_layout(); plt.show()
display(sc.round(3).to_frame("rank correlation with truth").T)
"""), ("md", r"""
**Reading it.** The loss is asymmetric. Leaving common factors in the residual (too small a $k$) contaminates every spread with common moves, and the OU fits lose most of their link to the true reversion. Removing a few factors too many takes a little idiosyncratic variance out and costs much less.

## What this means for k = 18

* No rule is right in general. In the regime that resembles stock returns, Marchenko-Pastur and Onatski err in opposite directions, and on CRSP they say 18 and 3.
* Onatski's tuning is not the issue: its answer moves between 2 and 4. The issue is the noise model, which cannot be checked.
* A $k$ re-chosen every day mixes definitions of the residual inside an OU window (part D), which is why notebook 2 keeps $k$ fixed.
* When the rules disagree, the cost of erring is asymmetric (part E): too few factors hurts the OU fit far more than too many. That is a principled reason to prefer the higher count, and it is why $k = 18$, fixed before any reversion result, is a defensible choice. It is still a choice, not a measurement.
""")])


# ---------------------------------------------------------------------------------------------
notebook("02_everything_downstream_moves.ipynb", [("md", r"""
# 2. Steps 1 to 4 move with step 0

Notebook 1 showed that step 0, the residualization, has no ground truth. This notebook measures what that does to the rest of the chain: the spread and its OU fit (step 1), the signals a model would learn from (step 2), and the outcomes a statement would be built on (step 4).

The measurement: fifteen residualizations of the same stocks on the same days, all causal, each keeping one definition of "common" over an OU window. At every month end from 2001 to 2025, and for each stock in the point-in-time top 25% universe, each method's last 60 residuals give a spread, an OU fit, an admissibility flag and a signal, exactly as in notebook 0. Then the methods are compared stock by stock. Code: `residual_reversion/residualizers.py`, `residual_reversion/dependence.py`, `scripts/run_residualization_dependence.py`. Only aggregates over stocks are published.
"""), ("md", r"""
## On synthetic data first: one stock, one window, eight residualizations

The synthetic market of notebook 0 (14 true factors, 30% of residual variance reverting). One stock, one 60 day window, the spread under each method.
"""), ("code", r"""
from residual_reversion.synthetic import simulate_market
from residual_reversion.residualizers import collect_residuals
from residual_reversion.dependence import window_ou

L, W = 250, 60
sm = simulate_market(T=900, N=300, n_industries=10, n_style=3, ou_share=0.3, b=0.8, idio_vol=0.01, seed=7)
res = collect_residuals(sm.panel, window=L, ks=(1, 6, 14, 50), k_fast=14, fast_windows=(63,), ewma_half_life=63)
res["true residual"] = sm.idio.values
show = ["true residual", "raw", "market", "pca1", "pca6", "pca14", "pca50", "pca14_L63", "pca14_ewma"]
i, t = 3, 700
fig, axes = plt.subplots(3, 3, figsize=(10, 7), sharex=True)
for ax, name in zip(axes.ravel(), show):
    d = res[name][t - W + 1:t + 1, i]
    o = window_ou(d[:, None])
    Y = np.cumsum(d)
    ax.plot(np.arange(W), Y - Y.mean(), color=SERIES[1] if name == "true residual" else SERIES[0], lw=1.4)
    sig = {1: "buy", -1: "sell", 0: "no signal"}[int(o["signal"][0])]
    hl = o["half_life"][0]
    ax.set_title(f"{name}\nhalf life {hl:.1f} d, {sig}" if np.isfinite(hl) else f"{name}\nnot reverting, {sig}", fontsize=9)
    ax.tick_params(labelsize=8)
fig.suptitle("The same stock and window: the spread, its fitted half life and its signal depend on step 0",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
plt.tight_layout(); plt.show()
"""), ("md", r"""
Across all stocks: how well does each method rank the stocks by their fitted OU speed $b$, compared with the ranking from the true residual? A rank correlation of 1 would mean the method orders the stocks exactly as the truth does.
"""), ("code", r"""
def rank(v):
    return np.argsort(np.argsort(v)).astype(float)
names = [n for n in show if n != "true residual"]
corr = {n: [] for n in names}
for t in range(L + W, 895, 21):
    blocks = {n: res[n][t - W + 1:t + 1] for n in show}
    ok = np.all([np.isfinite(b).all(0) for b in blocks.values()], axis=0)
    bt = window_ou(blocks["true residual"][:, ok])["b"]
    for n in names:
        corr[n].append(np.corrcoef(rank(bt), rank(window_ou(blocks[n][:, ok])["b"]))[0, 1])
rc = pd.Series({n: np.mean(v) for n, v in corr.items()})
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(rc.index[::-1], rc.values[::-1], color=SERIES[0], height=0.6)
ax.set_xlim(0, 1); ax.set_xlabel("rank correlation of fitted b with the b of the true residual")
ax.set_title("Even on a clean factor market, step 1 depends on step 0")
plt.tight_layout(); plt.show()
display(rc.round(3).to_frame("rank correlation with truth"))
"""), ("md", r"""
**Reading it.** Even the method with the true factor count orders the stocks only loosely like the truth: a slope fitted on 60 days is noisy, and small differences between residuals reorder the stocks. Methods that leave common factors in (raw, market, one factor) or estimate them on a short window order them much less like the truth. On real data there is no truth column, only the methods, so the question becomes how much they disagree with each other.

## On the real data: how much do the methods agree?
"""), ("code", r"""
# grouped by family: baseline; market and sector models; PCA by number of factors; PCA by estimation window
ORDER = ["raw", "market", "market+FF12", "sector_beta", "pca1", "pca2", "pca6", "pca18", "pca_rmt", "pca50",
         "pca15_al", "pca18_L63", "pca18_L126", "pca18_L504", "pca18_ewma"]
from residual_reversion.residualizers import METHODS
display(pd.DataFrame({"what is removed": {m: METHODS[m] for m in ORDER}}))
pairs = pd.read_csv(RES / "dependence_pairs.csv", parse_dates=["date"])
p60 = pairs[pairs.W == 60]
def matrix(col):
    g = p60.groupby(["a", "b"])[col].mean()
    M = pd.DataFrame(np.nan, ORDER, ORDER)
    for (a, b), v in g.items():
        if a in ORDER and b in ORDER:
            M.loc[a, b] = M.loc[b, a] = v
    return M

A = matrix("rank_corr_b").to_numpy(copy=True)
np.fill_diagonal(A, 1.0)
fig, ax = plt.subplots(figsize=(9.5, 8))
im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(ORDER)), ORDER, rotation=45, ha="right"); ax.set_yticks(range(len(ORDER)), ORDER)
ax.grid(False)
for a in range(len(ORDER)):
    for b in range(len(ORDER)):
        v = A[a, b]
        ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else INK2)
fig.colorbar(im, ax=ax, shrink=0.8, label="rank correlation of fitted b")
ax.set_title("Which stocks revert fastest? The answer depends on step 0")
plt.tight_layout(); plt.show()
off = A[np.triu_indices(len(ORDER), 1)]
print(f"rank correlation of b over the {len(off)} method pairs: median {np.median(off):.2f}, range {off.min():.2f} to {off.max():.2f}")
"""), ("md", r"""
**Reading it.** Each cell is the rank correlation, across the stocks of one window, of the OU speed $b$ fitted under two methods, averaged over 297 month ends (2001 to 2025). PCA with 18 factors and with the daily noise-edge count are nearly the same method. Between families, and between ways of estimating the betas, agreement is far from 1. The two methods from Avellaneda and Lee (2010), the paper the s-score comes from, disagree most with the rest: their betas come from 60 day regressions. Two defensible residualizations often disagree about which stocks revert fastest. (PCA with Onatski's count is not shown: its count, 2, makes it identical to pca2.)

The signals are what a judge would learn from. For the main method (PCA, $k = 18$) and each alternative: of the stocks where at least one of the two gives a signal, how often do both give the same one?
"""), ("code", r"""
base = "pca18"
rows = []
for other in ORDER:
    if other == base or other not in ORDER:
        continue
    d = p60[((p60.a == base) & (p60.b == other)) | ((p60.a == other) & (p60.b == base))]
    rows.append({"method": other, "same signal": d.signal_same.mean(), "opposite signal": d.signal_opposite.mean()})
ag = pd.DataFrame(rows).set_index("method").sort_values("same signal")
ag["only one of the two signals"] = 1 - ag["same signal"] - ag["opposite signal"]
fig, ax = plt.subplots(figsize=(8.5, 4))
left = np.zeros(len(ag))
for col, color in (("same signal", SERIES[0]), ("only one of the two signals", AXIS), ("opposite signal", SERIES[1])):
    ax.barh(ag.index, ag[col], left=left, color=color, height=0.6, label=col, edgecolor="white", linewidth=1)
    left += ag[col].values
ax.set_xlim(0, 1); ax.set_xlabel(f"share of signals (stocks where {base} or the other method signals)")
ax.set_title(f"Signals of {base} against each alternative: mostly one sees a trade the other does not")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.show()
display(ag.round(3))
"""), ("md", r"""
**Reading it.** Signals almost never point in opposite directions. What changes is whether there is a signal at all: against all but one alternative, fewer than half of the signals are shared. A model in step 3 trained on one method's signals learns from a different set of trades than one trained on another's.

## What does not move: the aggregate statement

Averages over all stocks and months, per method: the share of windows that pass the OU check, the share where the OU forecast beats the random walk over the next 5 days, and the hit rate of the signals. The grey line is what the same chain gives on synthetic **pure random walks**, with no reversion at all.
"""), ("code", r"""
mt = pd.read_csv(RES / "dependence_methods.csv", parse_dates=["date"])
agg = mt[mt.W == 60].groupby("method")[["share_admissible", "ou_beats_rw", "signal_hit"]].mean().reindex(ORDER)

rw = simulate_market(T=900, N=300, n_industries=10, n_style=3, ou_share=0.0, idio_vol=0.01, seed=7)
D = rw.idio.values
ref = {"share_admissible": [], "ou_beats_rw": [], "signal_hit": []}
for t in range(W, len(D) - 5, 5):
    o = window_ou(D[t - W + 1:t + 1], D[t + 1:t + 6])
    ref["share_admissible"].append(o["admissible"].mean()); ref["ou_beats_rw"].append(np.mean(o["err_ou"] < o["err_rw"]))
    ref["signal_hit"] += list(o["signal_pnl"][o["signal"] != 0] > 0)
ref = {k: np.mean(v) for k, v in ref.items()}

titles = {"share_admissible": "windows that pass the OU check", "ou_beats_rw": "OU forecast beats the random walk",
          "signal_hit": "signals that make money (hit rate)"}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, (col, title) in zip(axes, titles.items()):
    ax.scatter(agg[col], agg.index, color=SERIES[0], s=30, zorder=3, label="real data, by method")
    ax.axvline(ref[col], color=MUTED, lw=1.5, label="pure random walk (synthetic)")
    ax.set_title(title, fontsize=10)
    lo, hi = min(agg[col].min(), ref[col]), max(agg[col].max(), ref[col])
    ax.set_xlim(lo - 0.03, hi + 0.03)
axes[0].invert_yaxis()
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.show()
display(agg.assign(**{f"random walk: {k}": v for k, v in ref.items()}).round(3))
"""), ("md", r"""
**Reading it.** Aggregated, the methods tell nearly the same story, and it is close to the story of a random walk: most windows pass the OU check, as they do on pure random walks; the OU forecast loses to the random walk in most windows under every method; signals are right about half the time. The statement in step 4 is robust to step 0, but mainly because, in aggregate, the window OU fit says little beyond what noise alone produces.

## The window choice changes even the aggregate

Pooled variance ratios $VR(q)$ of each method's residuals (no null subtracted; the same stocks and days for all methods). Below 1 means reversion.
"""), ("code", r"""
vr = pd.read_csv(RES / "dependence_vr.csv").pivot(index="method", columns="q", values="VR").reindex(ORDER)
fig, ax = plt.subplots(figsize=(8.5, 3.8))
short = ("pca18_L63", "pca18_ewma", "pca15_al", "sector_beta")
ax.barh(vr.index, 1 - vr[60], color=[SERIES[1] if m in short else SERIES[0] for m in vr.index], height=0.6)
ax.invert_yaxis(); ax.set_xlabel("1 - VR(60): reversion over 60 days")
ax.set_title("Methods with short-memory estimates (orange) show more reversion")
plt.tight_layout(); plt.show()
display(vr.round(3))
"""), ("md", r"""
**Reading it.** Changing the number of factors from 1 to 50, or the family (market, industry, PCA), moves $VR(60)$ by a few hundredths, and so do estimation windows of 126 to 504 days. Every method that estimates something on about 60 days (a 63 day PCA window, exponential weights, or Avellaneda-Lee's 60 day betas) moves it by more than 0.1. A short window re-estimates each stock's mean and loadings every few weeks, and that alone can make a random walk look mean reverting over horizons near the window length. Without a null for each method, this extra reversion cannot be told apart from an artifact of step 0 itself.

## What this means for the original plan

* **Per stock, steps 1 and 2 depend strongly on step 0.** Which stocks look fastest reverting, which windows pass the OU check and which signals fire all change between defensible residualizations, and there is no ground truth to choose between them (notebook 1). A judge in step 3 would learn a mapping of the residualization as much as of the market.
* **In aggregate, the chain is stable but close to uninformative.** Averaged over stocks, every method gives roughly what a random walk gives.
* **Some choices of step 0 can create reversion by themselves** (fast windows), so even the aggregate needs a null per method.

So the per-stock question "when does OU work for this spread?" cannot be answered independently of an arbitrary choice. What can be asked is one level up: **what has been the environment in which residual reversion worked, across the whole market, and is it still there?** That is where the project went next.
""")])


print("written to", OUT)
