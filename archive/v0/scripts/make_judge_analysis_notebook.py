"""Write notebooks/ou_judge_v0.ipynb from the cells below. Execute with nbconvert afterwards."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# When can a mean-reversion model be trusted?
### An out-of-sample judge for OU models on PCA residuals

Statistical arbitrage rests on one bet: a residual spread that has wandered away from its mean will come back. The Ornstein-Uhlenbeck (OU) process is the standard way to quantify that bet. It is also almost certainly misspecified for real residuals. This notebook does not try to fix the model. It asks a narrower and more useful question:

> **Given only what is known at day $t$, can we tell whether a plain OU model will forecast the next $h$ days better than a random walk?**

and, when we can, **where in the pipeline that information lives.**

**Main results** (test period 2019 to 2024, 95 US stocks):

1. Out of sample, OU loses to the random walk on average in every configuration. It wins slightly more often than it loses, by small margins, and its losses are large.
2. In-window evidence of mean reversion is misleading: the windows that look most mean reverting do worst afterwards. The downward small-sample bias of $\hat b$ explains it, and it is also why the earlier proof of concept's in-window label does not carry over out of sample.
3. The judgement splits into a **stake** (how far OU's forecast departs from the random walk) and a **direction**. The stake is close to analytic and very predictable. OU systematically overbets: the larger the stake, the more likely it is wrong. Within a fixed stake the direction is still predictable, but modestly (AUC about 0.55 to 0.60).
4. The information sits in the residual window itself (OU fit diagnostics and window shape). The PCA spectrum alone says nothing about which stock to trust, and raw volatility adds nothing, as the invariance argument in Section 4 predicts.

Every number below is produced by the `ou_judge` package (tested with `pytest`); this notebook only loads its outputs and explains the decisions.
""")

code(r"""
import sys, pickle
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ou_judge.config import CFG, OUT_DIR
from ou_judge.data import load_prices, load_rf, simple_returns
from ou_judge.dataset import build_residuals, load_table
from ou_judge.features import feature_groups
from ou_judge.analysis import (spectrum_by_month, edges, b_hat_under_random_walk,
                               stake, decile_table, by_stake)
from ou_judge.explain import shap_values, importance_table, group_importance, pdp
from ou_judge.plotting import use_style, SERIES, INK2, MUTED, AXIS, CRITICAL, label_end, zero_line

use_style()
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
CONFIGS = [(W, h) for W in CFG.windows for h in CFG.horizons]
CCOL = dict(zip(CONFIGS, SERIES))  # one colour per (W, h), used in every chart
""")

md(r"""
## 1. The setup, and why the target must live in the future

For each stock $i$ we build a residual log index $Y_{i,t}$ (Section 3). On each day $t$ we fit an OU model, sampled daily as an AR(1),

$$Y_{s+1} = a + b\,Y_s + \varepsilon_{s+1}, \qquad \kappa = -\log b,\quad \mu = \frac{a}{1-b},\quad \sigma_{eq} = \frac{\sigma}{\sqrt{1-b^2}},$$

on the last $W$ days, and compare it with a driftless random walk (RW) fitted to the same window.

The earlier proof of concept labelled a window "admissible" when the OU fit beat the RW **inside the same window**. That label is a deterministic function of the window, so a network fed the window can learn it perfectly without predicting anything; its AUC of 0.987 measured function approximation. Here the target is computed only from days **after** $t$. Whatever the judge learns is prediction.

This first version fixes the simplest consistent design: the OU model is refitted every day on a rolling window. Every quantity at $t$ is a function of a finite trailing window, so the judgement cannot depend on when the model was started (the consistency concern behind the restart test). Adaptive updating (EWMA, Kalman) is deliberately left for later.
""")

md(r"""
## 2. Data

* **Universe.** The 95 US stocks in the local database with full daily coverage from 2006 to 2024 (a balanced panel). Adjusted closes; the daily risk-free rate comes from Ken French's file (only the RF column, no factors).
* **Cleaning.** About 56 holiday rows appear as dates where almost every ticker is missing, and some tables store a price of 0 on those days. Zeros are treated as missing, rows where most tickers are missing are dropped, and isolated gaps are forward filled.
* **Known bias.** Every stock in the panel survived until 2024. Survivorship probably flatters mean reversion (firms that went bankrupt or were acquired are absent). A point-in-time CRSP universe removes this; the pipeline only needs a different loader.
""")

code(r"""
prices = load_prices(CFG)
returns = simple_returns(prices)
rf = load_rf(returns.index)
print(f"{prices.shape[1]} stocks, {len(returns):,} trading days, {returns.index[0].date()} to {returns.index[-1].date()}")
""")

md(r"""
## 3. Residualization: how many factors does this panel support?

Residuals come from a rolling PCA on the correlation matrix of excess returns over the trailing $L = 252$ days. The first design choice is the number of factors $k$. Avellaneda and Lee use 15, but they had about 1,000 stocks. With $N = 95$ stocks and $T = 252$ days, random matrix theory gives a sharp benchmark: if returns were pure noise, every eigenvalue of the sample correlation matrix would fall inside the Marchenko-Pastur bulk, which ends at

$$\lambda_+ = \left(1 + \sqrt{N/T}\right)^2 \approx 2.6.$$

Only eigenvalues above $\lambda_+$ can be told apart from noise. The market mode alone carries about 40% of the variance, so the noise in the remainder has variance about $1 - \lambda_1/N$ rather than 1, and the edge shrinks accordingly (the Laloux correction).
""")

code(r"""
spec = spectrum_by_month(returns, rf, CFG.pca_window)
N = returns.shape[1]
e = edges(N, CFG.pca_window, spec[1].median())
res = build_residuals(CFG)
k_rmt = res.market["k_rmt"].dropna()

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
ranks = spec.columns.values
med, lo, hi = spec.median(), spec.quantile(0.1), spec.quantile(0.9)
a1.vlines(ranks, lo, hi, color=SERIES[0], alpha=0.35, lw=3)
a1.plot(ranks, med, "o", color=SERIES[0], ms=6)
a1.axhline(e["mp"], color=MUTED, ls="--", lw=1.2); label_end(a1, 20, e["mp"], "MP edge", MUTED)
a1.axhline(e["laloux"], color=MUTED, ls=":", lw=1.2); label_end(a1, 20, e["laloux"], "Laloux edge", MUTED)
a1.axvline(CFG.k + 0.5, color=AXIS, lw=1); a1.axvline(15.5, color=AXIS, lw=1, ls="--")
a1.text(CFG.k + 0.7, 30, f"k = {CFG.k}", color=INK2, fontsize=9); a1.text(15.7, 30, "k = 15", color=INK2, fontsize=9)
a1.set_yscale("log"); a1.set_xlabel("eigenvalue rank"); a1.set_ylabel("eigenvalue (log scale)")
a1.set_title("Median eigenvalue by rank, 10 to 90% range over time")
a1.set_xlim(0.5, 22.5)

a2.plot(k_rmt.index, k_rmt.rolling(21).median(), color=SERIES[0], lw=1.6)
a2.axhline(CFG.k, color=AXIS, lw=1); label_end(a2, k_rmt.index[-1], CFG.k, f"k = {CFG.k}", INK2)
a2.set_title("Eigenvalues above the Laloux edge, per day"); a2.set_ylabel("signal count"); a2.set_ylim(3, 11)
plt.tight_layout(); plt.show()

print(f"median eigenvalue at rank 15: {med[15]:.2f}  (inside the noise bulk, which ends at {e['mp']:.2f})")
print(f"signal count above Laloux edge: median {k_rmt.median():.0f}, range {k_rmt.min():.0f} to {k_rmt.max():.0f}")
print(f"train period (to 2014) median: {k_rmt[:CFG.train_end].median():.0f}  -> fixed k = {CFG.k}")
""")

md(r"""
**Decision: a fixed $k = 6$.** The 15th eigenvalue sits deep inside the noise bulk, so $k = 15$ would remove eight or so random directions that are re-estimated every day, adding instability that has nothing to do with the stock. The signal count above the Laloux edge is remarkably stable (5 to 10, median 6 or 7). The fixed value is the median over the training period only, so the test period does not leak into the choice.

A variance-explained rule (a common alternative) was rejected for a specific reason: in 2008 to 2009 and 2020 the market mode jumps, the variance target is met with one or two factors, and sector structure stops being removed exactly during crises. The meaning of "residual" would then change with the regime. The time-varying signal count is kept as a feature and as a later variant.

**The residual.** With standardized window returns $Z$, eigenvectors $V_k$ and PC scores $F = Z V_k$, the regression of a stock's excess return on the $k$ scores has a closed form, because the scores are centred and orthogonal with $\operatorname{Var}(F_j) = \lambda_j$:

$$\beta_{ij} = s_i V_{ij}, \qquad \alpha_i = m_i, \qquad \hat r_{i,t} = r_{f,t} + m_i + s_i\,(V_k V_k^\top z_t)_i,$$

with $m_i, s_i$ the window mean and standard deviation. The exact log residual and the residual index are

$$\Delta Y_{i,t} = \log(1 + r_{i,t}) - \log(1 + \hat r_{i,t}), \qquad Y_{i,t} = \sum_{s \le t} \Delta Y_{i,s}.$$

The PCA at $t$ uses days $t-252$ to $t-1$ only. The test suite checks the closed form against an explicit regression and checks that truncating the data never changes earlier residuals.
""")

code(r"""
fig, ax = plt.subplots(figsize=(12, 3.6))
for c, tk in zip(SERIES[:3], ["KO", "COP", "JPM"]):
    y = res.Y[tk].dropna()
    ax.plot(y.index, y, color=c, lw=1.4)
    label_end(ax, y.index[-1], y.iloc[-1], tk)
zero_line(ax)
ax.set_title("Residual log index Y for three stocks"); ax.set_ylabel("cumulated residual log return")
plt.tight_layout(); plt.show()
""")

md(r"""
The residual indices are not visibly stationary over years, which is expected. The OU model is only ever claimed locally, over $W$ days, and the question is when that local claim holds up.

## 4. The judgement $J$

On day $t$, fit OU and RW on $Y_{t-W+1..t}$, freeze the parameters, and score the one-step-ahead predictive densities over the next $h$ days:

$$J_t = \sum_{j=1}^{h} \Big[ \log \mathcal N\big(Y_{t+j};\ a + b\,Y_{t+j-1},\ \hat\sigma^2_{OU}\big) - \log \mathcal N\big(Y_{t+j};\ Y_{t+j-1},\ \hat\sigma^2_{RW}\big) \Big].$$

$J_t > 0$ means OU beat the random walk out of sample. Three design decisions:

* **One-step scores summed over $h$ days**, rather than the density of $Y_{t+h}$ alone: lower variance, and it scores exactly what OU claims (a pull towards $\mu$ every day).
* **No OU, no judgement.** If $\hat b \notin (0, 1)$ no OU exists; the forecast falls back to the RW and $J = 0$. These windows (about 4%) are reported but excluded from training and evaluation (see Section 10 for why this matters).
* **Invariance.** Map the whole path to $cY + d$ with $c > 0$. Then $\hat b$ is unchanged, the intercept and $\hat\sigma$ transform along, and both predictive densities pick up the same Jacobian $-\log c$ per observation, which cancels in the difference. So $J$ depends only on the path normalized by the window's own mean and standard deviation. This is why features are Z-scored with the window length $W$: normalization removes exactly the information the target cannot see. Raw scale is kept aside as a separate group (G3) to test this claim.

Four configurations are run: $W \in \{60, 126\}$ days and $h \in \{5, 20\}$ days.
""")

code(r"""
tables = {c: load_table(*c) for c in CONFIGS}
rows = []
for (W, h), d in tables.items():
    v = d[d["J_invalid"] == 0]
    rows.append({"W": W, "h": h, "rows": len(d), "no-OU share": d["J_invalid"].mean(),
                 "P(J>0)": v["y_bin"].mean(), "mean J/day": v["J_per_day"].mean(),
                 "median J/day": v["J_per_day"].median(), "1% quantile": v["J_per_day"].quantile(0.01),
                 "corr(J, -log MSE ratio)": v["J"].rank().corr((-np.log(v["mse_ratio"])).rank())})
pd.DataFrame(rows).set_index(["W", "h"])
""")

code(r"""
d = tables[(60, 20)]; d = d[d["J_invalid"] == 0]
x = d["J_per_day"].clip(-1.5, 0.5)
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.hist(x, bins=120, color=SERIES[0], alpha=0.85, edgecolor="#fcfcfb", linewidth=0.3)
top = ax.get_ylim()[1]
for val, name, c, ha, yf in ((d["J_per_day"].mean(), "mean", CRITICAL, "right", 0.92),
                             (d["J_per_day"].median(), "median", INK2, "left", 0.80)):
    ax.axvline(val, color=c, lw=1.5)
    ax.text(val, top * yf, f" {name} {val:.3f} ", color=c, fontsize=9, ha=ha)
ax.set_title("Distribution of J per day (W = 60, h = 20), clipped at -1.5 for display")
ax.set_xlabel("J per day (nats)"); ax.set_ylabel("windows")
plt.tight_layout(); plt.show()

yr = pd.DataFrame({f"W={W},h={h}": t[t["J_invalid"] == 0].groupby(t["date"].dt.year)["y_bin"].mean()
                   for (W, h), t in tables.items()})
yr.T
""")

md(r"""
**Reading the target.**

* The mean is negative everywhere: **out of sample, OU loses to the random walk on average.** The median is about zero and OU wins slightly more often than not, but by small amounts; the mean is pulled down by a long left tail of large losses.
* The rank correlation with the point-forecast MSE ratio is 0.9 or more, so $J$ is not a variance-calibration artefact; it mostly measures whether the mean reversion was real.
* The win rate is flat across years, 2008 and 2020 included. Calendar time alone does not move the share of OU wins, so a judge cannot do well just by recognising the period it is in.

## 5. First finding: in-window evidence of mean reversion is misleading

The natural guess is that windows showing strong mean reversion (small $\hat b$, short half-life) are where OU should be trusted. The data say the opposite.
""")

code(r"""
rw_b = {W: b_hat_under_random_walk(W) for W in CFG.windows}
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, W in zip(axes, CFG.windows):
    lo, hi = np.quantile(rw_b[W], [0.05, 0.95])
    ax.axvspan(lo, hi, color=AXIS, alpha=0.35, lw=0)
    ax.text(lo, -0.5, " 90% range of b-hat\n under a pure random walk", color=INK2, fontsize=8, va="bottom")
    for h in CFG.horizons:
        t = tables[(W, h)]; t = t[t["J_invalid"] == 0]
        dt = decile_table(t, "b_hat")
        ax.plot(dt["x"], dt["mean_J"], "o-", color=CCOL[(W, h)], ms=5, label=f"W = {W}, h = {h}")
    zero_line(ax); ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Mean J per day by decile of b-hat, W = {W}"); ax.set_xlabel("median b-hat in decile")
axes[0].set_ylabel("mean J per day")
plt.tight_layout(); plt.show()
for W in CFG.windows:
    print(f"W={W}: OLS b-hat under a random walk has median {np.median(rw_b[W]):.3f} (bias about {1 - np.median(rw_b[W]):.3f}, i.e. {W * (1 - np.median(rw_b[W])):.1f}/W)")
""")

md(r"""
Out-of-sample $J$ rises monotonically with $\hat b$. The windows with the fastest in-window reversion lose the most afterwards.

**Why.** Under a pure random walk, the OLS slope with an intercept is biased down by roughly $4$ to $5$ divided by $W$ (the simulation gives $4.4/W$) (the Dickey-Fuller bias; Yu, 2012, for the OU version). For $W = 60$ a pure random walk produces a median $\hat b \approx 0.93$, and the grey band shows how often it looks much more mean reverting than that. Most "fast reversion" windows are random walks that happened to look mean reverting. OU then pulls hard towards a stale mean and pays for it out of sample.

**Consequence for the proof of concept.** The in-window admissibility label (OU beats RW inside the window) is, on its own, close to useless out of sample and points the wrong way at $W = 60$, $h = 20$ (Section 7).

## 6. Features: what the judge is allowed to see

All features at $t$ use data up to $t$ only (checked by a test that perturbs the future). Groups:

| Group | Content | Role |
|---|---|---|
| **G1** OU fit | $\hat b$, half-life$/W$, unit-root $t$-stat, AR residual autocorrelation, sample std$/\sigma_{eq}$, trend slope and its absolute $t$-stat, hit rate, zero crossings, in-window $\Delta$MAE and $\Delta$BIC | what the fit itself says |
| **G2** morphology | Z-score and OU s-score at $t$; skewness, kurtosis, largest standardized move, volatility clustering; variance ratios $q \in \{2,5,10\}$; drift of the last $k \in \{10,20\}$ days relative to the window (mean, volatility, AR slope, slope) | the shape of the window in units of $W$ |
| **G3** raw scale | log residual vol, log total vol, idiosyncratic share | ablation only; breaks the invariance |
| **G4** residualization | explained variance, $\lambda_1$ share, signal count, out-of-sample innovation ratio, projector drift and largest principal angle (1 day and $W$ days), the stock's factor $R^2$ and loading drift | the PCA layer's state |
| **G5** history | last fully observed $J$, standardized one-step innovation, its EWMA and CUSUM, recent fit deterioration | forecast errors so far |

G1 and G2 are invariant to affine maps of the window (tested), like the target. The G2 drift features compare the last few days with the calibration window: a weak, consistency-safe version of the "relative" judge (has the environment moved away from the one OU was fitted on?).
""")

code(r"""
G = feature_groups(CFG)
pd.Series({g: len(v) for g, v in G.items()}, name="features per group").to_frame().T
""")

md(r"""
## 7. Judges and how they are evaluated

* **Split by time.** Train up to 2014, validation 2015 to 2018 (early stopping only), test 2019 to 2024. A row whose target window $t+1..t+h$ crosses a boundary is embargoed. With PCA residuals the series share factors, so a split by series would not make them independent; time is the split that carries the claim.
* **Ladder.** Rule baselines (last period's $J$; the in-window $\Delta$MAE label of the old proof of concept; in-window $\Delta$BIC), then linear models, then LightGBM, on G1, G2, G4 and G5.
* **Tasks.** `clf`: does OU win ($J > 0$)? `tail`: large loss ($J$ per day below its training 10% quantile)? `huber`: regression on $J$ per day with a robust loss. `l2`: squared-error regression, kept as a reference because it is dominated by the left tail.
* **Metrics.** AUC for $J > 0$, AUC for the large-loss event, and the mean daily cross-sectional rank correlation (IC) between score and realised $J$. All scores are oriented so that higher means better for OU.
* **Dependence.** Neighbouring days share most of their window and target, so naive standard errors are far too small. Daily IC uses Newey-West $t$-statistics with lag $W$; model comparisons use a moving-block bootstrap over dates with block length $W$.
""")

code(r"""
R = pd.read_csv(OUT_DIR / "results_v0.csv")
test = R[R["split"] == "test"]
ladder = [("persistence", "-", "last period's J"), ("in_window_admissibility", "-", "in-window label (PoC)"),
          ("delta_bic", "-", "in-window BIC"), ("linear", "clf", "linear, clf"), ("lgbm", "clf", "LightGBM, clf"),
          ("lgbm", "huber", "LightGBM, huber"), ("lgbm", "tail", "LightGBM, tail")]
rows = []
for m, task, name in ladder:
    sub = test[(test["model"] == m) & (test["task"] == task) & test["features"].isin(["main", "J_last", "rel_dmae", "delta_bic"])]
    for _, r in sub.iterrows():
        rows.append({"judge": name, "W,h": f"{r.W},{r.h}", "AUC (J>0)": r.auc, "AUC (large loss)": r.auc_tail, "daily IC": r.ic_daily})
L = pd.DataFrame(rows)
L.pivot(index="judge", columns="W,h", values="AUC (J>0)").loc[[n for _, _, n in ladder]]
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
order = [n for _, _, n in ladder]
for ax, metric in zip(axes, ["AUC (J>0)", "AUC (large loss)"]):
    P = L.pivot(index="judge", columns="W,h", values=metric).loc[order]
    y = np.arange(len(order))
    for j, cfg_ in enumerate(CONFIGS):
        col = f"{cfg_[0]},{cfg_[1]}"
        ax.plot(P[col], y + (j - 1.5) * 0.12, "o", color=CCOL[cfg_], ms=6, label=f"W = {cfg_[0]}, h = {cfg_[1]}")
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_yticks(y, order); ax.invert_yaxis(); ax.set_title(metric); ax.set_xlabel("test AUC")
axes[0].legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.show()
L.pivot(index="judge", columns="W,h", values="AUC (large loss)").loc[order]
""")

code(r"""
S = pd.read_csv(OUT_DIR / "significance_v0.csv")
boot = S[S["test"].str.startswith("boot")][["W", "h", "test", "model", "diff", "ci_lo", "ci_hi"]]
ic = S[S["test"] == "daily_ic"][["W", "h", "model", "value", "nw_t_lag_W"]].rename(columns={"value": "mean daily IC"})
display(ic.pivot(index="model", columns=["W", "h"], values="nw_t_lag_W").round(1))
boot.set_index(["W", "h", "test", "model"])
""")

md(r"""
**Reading the ladder.**

* The old in-window label scores AUC 0.45 to 0.52 out of sample, below chance where it is most confident ($W = 60$, $h = 20$): Section 5's bias in action. In-window $\Delta$BIC behaves the same way.
* Last period's $J$ carries some information at $h = 5$ but reverses sign at $W = 60$, $h = 20$.
* LightGBM beats the linear model by 1 to 3 AUC points and last period's $J$ by 5 to 15 points. The block-bootstrap intervals exclude zero for every comparison except one (the tail task at $W = 60$, $h = 20$, where linear and LightGBM tie).
* The daily IC of the LightGBM classifier is significant with Newey-West $t$-statistics far above conventional thresholds even at lag $W$.
* The large-loss AUC of about 0.8 looks impressive. Section 8 shows what most of it is.

## 8. Stake and direction: what the judge actually predicts

The tail model ranks large **gains** almost as well as large losses, which is suspicious. There is an exact reason. OU's one-step forecast departs from the RW forecast by $(1 - \hat b)\,|Y_t - \hat\mu|$. In units of $\hat\sigma$, using $s = (Y_t - \hat\mu)/\sigma_{eq}$ and $\sigma_{eq} = \hat\sigma/\sqrt{1 - \hat b^2}$:

$$d_t = \frac{(1 - \hat b)\,|Y_t - \hat\mu|}{\hat\sigma} = |s_t|\,\sqrt{\frac{1 - \hat b}{1 + \hat b}}.$$

$d_t$ is the **stake**: how hard OU bets against the random walk. When the stake is small, OU and RW forecast nearly the same thing and $|J|$ is small whoever wins. When it is large, $J$ is large in either direction. So a judge can look good on "large loss" simply by recognising large stakes.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
tabs = {}
stake_corr = {}
for (W, h) in CONFIGS:
    c = CCOL[(W, h)]
    d = tables[(W, h)]; d = d[(d["J_invalid"] == 0) & (d["split"] == "test")].reset_index(drop=True)
    p = pd.read_parquet(OUT_DIR / f"preds_W{W}_h{h}.parquet")
    t = by_stake(d, p, ["lgbm_clf", "linear_clf"]); tabs[(W, h)] = t
    stake_corr[f"W={W}, h={h}"] = pd.Series(stake(d).values).rank().corr(p["J_per_day"].abs().rank())
    axes[0].plot(t["quantile"], t["P_win"], "o-", color=c, ms=5); label_end(axes[0], 5, t["P_win"].iloc[-1], f"W={W}, h={h}")
    axes[1].plot(t["quantile"], t["auc_lgbm_clf"], "o-", color=c, ms=5, label=f"W={W}, h={h}")
axes[0].axhline(0.5, color=AXIS, lw=1); axes[1].axhline(0.5, color=AXIS, lw=1)
axes[0].set_title("OU win rate by stake quintile"); axes[0].set_xlabel("stake quintile (1 = smallest bet)")
axes[1].set_title("Judge AUC for the sign of J, within stake quintile"); axes[1].set_xlabel("stake quintile")
axes[0].set_xlim(0.8, 6.2); axes[1].set_xlim(0.8, 5.2); axes[1].legend(fontsize=8, loc="lower left")
for ax in axes: ax.set_xticks(range(1, 6))
plt.tight_layout(); plt.show()
print("rank correlation between the stake d and |J|:", {k: round(v, 3) for k, v in stake_corr.items()})
pd.concat(tabs, names=["W", "h"]).droplevel(-1).reset_index().set_index(["W", "h", "quantile"])
""")

md(r"""
**Three facts.**

1. **The stake is almost analytic.** $d_t$ alone correlates 0.4 to 0.6 (rank) with $|J|$. Much of the large-loss AUC is stake recognition.
2. **OU systematically overbets.** The win rate falls steadily with the stake: 53% to 63% for the smallest bets, 31% to 47% for the largest, where mean $J$ is strongly negative. This is the bias of Section 5 seen from another side: a downward-biased $\hat b$ produces departures from the random walk that are too large.
3. **Direction is predictable beyond the stake, modestly.** Within every stake quintile LightGBM ranks the sign of $J$ with AUC about 0.55 to 0.60, and better than the linear model.

The second fact points directly at the update stage: the obvious next experiment is to shrink OU's departure from the random walk (for example a bias-corrected $\hat b$), and to ask whether the judge's direction signal survives.

## 9. Where is the information?

Ablations retrain LightGBM with groups removed or alone (test AUC).
""")

code(r"""
ab = test[(test["model"] == "lgbm") & test["task"].isin(["clf", "tail"]) & (test["features"] != "main") |
          (test["model"] == "lgbm") & test["task"].isin(["clf", "tail"]) & (test["features"] == "main")]
order_f = ["main", "drop_G1", "drop_G2", "drop_G4", "drop_G5", "only_G1", "only_G2", "only_G4", "only_G5", "main_plus_G3"]
clf_tab = ab[ab["task"] == "clf"].pivot_table(index="features", columns=["W", "h"], values="auc").loc[order_f]
tail_tab = ab[ab["task"] == "tail"].pivot_table(index="features", columns=["W", "h"], values="auc_tail").loc[order_f]
display(clf_tab.style.format("{:.3f}").set_caption("AUC for J > 0"))
tail_tab.style.format("{:.3f}").set_caption("AUC for a large loss")
""")

code(r"""
W, h = 60, 20
bundle = pickle.load(open(OUT_DIR / "models" / f"lgbm_clf_W{W}_h{h}.pkl", "rb"))
model, feats = bundle["model"], bundle["features"]
d = tables[(W, h)]; d = d[(d["J_invalid"] == 0) & (d["split"] == "test")]
X = d[feats].sample(20000, random_state=0)
sh = shap_values(model, X)
imp = importance_table(sh, CFG).head(15)
gi = group_importance(sh, CFG)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 2]})
gcol = {g: SERIES[i] for i, g in enumerate(["G1", "G2", "G4", "G5"])}
a1.barh(gi.index, gi.values, color=[gcol[g] for g in gi.index], height=0.6)
a1.invert_yaxis(); a1.set_title("Joint contribution per group"); a1.set_xlabel("mean |sum of SHAP| (log-odds)")
a2.barh(imp.index, imp["mean_abs_shap"], color=[gcol[g] for g in imp["group"]], height=0.6)
a2.invert_yaxis(); a2.set_title(f"Top 15 features (LightGBM clf, W = {W}, h = {h})"); a2.set_xlabel("mean |SHAP| (log-odds)")
for i, (f, r) in enumerate(imp.iterrows()):
    a2.text(r["mean_abs_shap"], i, f"  {r['group']}", va="center", fontsize=8, color=INK2)
plt.tight_layout(); plt.show()
""")

code(r"""
top = imp.index[:4]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
Xs = X.sample(5000, random_state=1)
for ax, f in zip(axes, top):
    p = pdp(model, Xs, f)
    ax.plot(p[f], p["pd"], color=gcol[imp.loc[f, "group"]])
    ax.set_title(f, fontsize=10); ax.set_xlabel("feature value")
axes[0].set_ylabel("P(OU beats RW)")
plt.suptitle("Partial dependence of the four most important features", x=0.01, ha="left", fontsize=11, fontweight="bold")
plt.tight_layout(); plt.show()
""")

md(r"""
**What the information landscape looks like in this first version.**

* **The residual window carries the signal.** G1 (OU fit) and G2 (morphology) each reach most of the full model's AUC on their own and overlap heavily; dropping either costs one or two points.
* **The PCA state alone is useless for ranking stocks** (AUC about 0.50). Most of its features are the same for every stock on a given day, so they could at best say *when* OU is less reliable, not *which* OU to trust; adding them to the window features changes nothing measurable here.
* **The two most important features, $\hat b$ and the s-score, are exactly the two ingredients of the stake** $d = |s|\sqrt{(1-\hat b)/(1+\hat b)}$. The partial dependence on the s-score is a symmetric hump: its sign is irrelevant, only its size matters. The judge has largely rediscovered Section 8's overbetting on its own.
* **PCA features do get used** (projector drift, explained variance and the $\lambda_1$ share appear in the top 15 by SHAP), but removing the whole group costs nothing measurable. The model leans on them for market-wide timing when they are available, and the same information is recoverable from the window when they are not.
* **History (G5) is informative on its own but redundant** given the window.
* **Raw scale (G3) adds nothing**, as the invariance argument predicts: once the target is affine invariant, the window's shape in its own units carries the information.

## 10. Mistakes caught along the way

Listed because they shaped the design, and because each one inflated a result.

1. **Holiday rows and zero prices** in the source tables broke the first eigendecomposition. Fixed in the loader.
2. **Windows with no OU.** Where $\hat b \ge 1$, $J = 0$ by construction and the window counted as "OU did not win". The classifier could read that off $\hat b$ directly, which added about 3 AUC points. These windows are now excluded; their share is reported.
3. **Squared-error regression** on $J$ chased the left tail and learned almost nothing at $h = 5$; feature ablations based on it were uninformative. Ablations now use the classifiers, and regression uses a Huber loss.
4. **The large-loss AUC of 0.8** was first read as "the information is about failure". The upper-tail check showed it is mostly stake recognition (Section 8).

## 11. Limitations and next steps

* **Data.** 95 surviving large caps from a handful of industries; survivorship bias; no transaction costs (the target is forecast quality, not trading profit). Next: a point-in-time CRSP universe.
* **One residualization layer.** Rolling PCA with fixed $k = 6$. Next: the time-varying signal count, EWMA and RMT-cleaned layers. Layers with exponential memory need the restart test, because consistency no longer holds by construction.
* **Update stage.** Section 8 says OU overbets. Next: shrink the departure from the random walk (bias-corrected $\hat b$, or a learned shrinkage), then re-ask whether direction information remains.
* **Paradigm B.** A frozen OU fit monitored for drift away from its calibration window, compared with this rolling refit.
* **Model capacity.** A deep sequence model on the raw Z-scored window, as a ceiling for what the hand-built features miss.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "archive" / "judge_analysis_v0.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
