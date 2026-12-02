"""Write notebooks/methods/0*.ipynb, one notebook per method of the November 2026 plan.

Each notebook states the question, explains the method with its maths, shows it on a small
simulated example where that helps, and then shows the result on the data from outputs/crsp/.
They only read results, so they run in seconds. Execute with:
    jupyter nbconvert --to notebook --execute --inplace notebooks/methods/*.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "methods"

SETUP = r"""
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "residual_reversion").is_dir())
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from residual_reversion.config import OUT_DIR
from residual_reversion.plotting import use_style, SERIES, INK2, MUTED, AXIS, label_end, zero_line
use_style()
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
"""


def notebook(name, parts):
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_code_cell(SETUP.strip())]
    for kind, text in parts:
        text = text.strip("\n")
        cells.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    nb["cells"] = [cells[1], cells[0], *cells[2:]] if parts[0][0] == "md" else cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT / name)


# ---------------------------------------------------------------------------------------------
notebook("01_universe.ipynb", [("md", r"""
# 1. The stock universe: who is in the sample on each day

**Question.** Which stocks should a study of mean reversion use? The earlier work used 95 stocks that existed over the whole of 2006 to 2024. That sample is chosen with knowledge of the future: a stock is only in it because it survived. Stocks that collapsed and delisted are missing, and so are their worst returns.

**Method.** Each day, the universe is the top 25% of US common stocks (NYSE, Amex, NASDAQ) by market cap **at the previous close**, the rule of Cartea, Cucuringu and Jin (2023). Being in the universe on day $t$ is decided from day $t-1$ only, so the return of day $t$ is earned after the decision. A stock that later delists stays in the data up to its delisting, and its last return is the CRSP delisting return. Code: `residual_reversion/universe.py`.
"""), ("code", r"""
from residual_reversion.universe import load_panel, FF12_NAMES
panel = load_panel()
n = panel.eligible.sum(axis=1).iloc[1:]
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(n.index, n.values, color=SERIES[0], lw=1.2)
ax.set_title("Stocks in the universe each day")
ax.set_ylabel("stocks"); ax.set_ylim(0, None)
plt.show()
print(f"{panel.ret.shape[1]:,} different stocks enter the universe at some point between 1999 and 2025")
"""), ("md", r"""
The count falls from about 1,650 in 2000 to about 1,000 after 2010 because the number of listed US companies roughly halved over that period, and the rule keeps a fixed share of them.

## Who leaves, and how

A stock leaves the universe either because it shrinks out of the top 25% (it stays in the data, just not in the universe) or because it delists. The second group is exactly what a survivor sample drops.
"""), ("code", r"""
elig = panel.eligible.values
ret = panel.ret.values
last_day = np.array([np.flatnonzero(np.isfinite(ret[:, j]))[-1] for j in range(ret.shape[1])])
was_member = elig.any(axis=0)
delisted = (last_day < len(ret) - 1) & was_member
years = panel.ret.index[last_day[delisted]].year
per_year = pd.Series(years).value_counts().sort_index()
fig, ax = plt.subplots(figsize=(9, 2.8))
ax.bar(per_year.index, per_year.values, color=SERIES[0], width=0.7)
ax.set_title("Former universe members that delisted, per year"); ax.set_ylabel("stocks")
plt.show()
final = ret[last_day[delisted], np.flatnonzero(delisted)]
print(f"{delisted.sum():,} of {was_member.sum():,} universe members delisted before 2026.")
print(f"Their final-day return: median {np.median(final):.1%}, 5% quantile {np.quantile(final, 0.05):.1%}")
"""), ("md", r"""
The median final return is about zero, as most delistings are mergers and acquisitions. One in twenty loses more than 46% on its last day: the bankruptcies and forced delistings that a survivor sample never sees.

## How much does survivorship matter for reversion?

A survivor sample conditions on the path: a stock that fell a lot is only kept if it recovered. Recovery after a fall looks like mean reversion. The simulation below shows the size of this effect in a world with **no** reversion at all: random walk prices, of which only those that never lost 70% of their value are kept.
"""), ("code", r"""
from residual_reversion.reversion import variance_ratios
rng = np.random.default_rng(0)
r = rng.standard_normal((1500, 4000)) * 0.03
alive = np.cumsum(np.log1p(r), axis=0).min(axis=0) > np.log(0.3)
qs = [1, 2, 5, 10, 20, 40, 60, 120]
vr_all, vr_surv = variance_ratios(r, qs), variance_ratios(r[:, alive], qs)
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.plot(qs, vr_all, color=SERIES[0], marker="o", ms=4); label_end(ax, qs[-1], vr_all[-1], "all paths")
ax.plot(qs, vr_surv, color=SERIES[1], marker="o", ms=4); label_end(ax, qs[-1], vr_surv[-1], "survivors only")
ax.set_xscale("log"); ax.set_xlabel("horizon q (days)"); ax.set_ylabel("VR(q)")
ax.set_title("Random walks: keeping only survivors lowers the variance ratio")
ax.legend(["all paths", "survivors only"], loc="lower left")
plt.show()
i60 = qs.index(60)
print(f"{alive.mean():.0%} of paths survive. VR(60): all {vr_all[i60]:.3f}, survivors {vr_surv[i60]:.3f}")
"""), ("md", r"""
The variance ratio (notebook 3) is below 1 for both groups because each stock's own mean is estimated from the same data, a known small sample bias. Keeping only survivors pushes it down a little further. That extra drop is apparent reversion created by the sample, not by prices. Notebook 3 measures the same comparison on the real data.

**Limits.** The 25% rule changes membership often, so a stock can be in and out of the universe within a year. The rolling estimates in notebook 2 therefore use each stock's full return history, also from days it was outside the universe; only its membership on the day itself decides whether it is used.
""")])

# ---------------------------------------------------------------------------------------------
notebook("02_residualization.ipynb", [("md", r"""
# 2. Residualization: what is taken out before we look for reversion

**Question.** Mean reversion in a single stock's price is weak, because most of its movement is shared with the market and with similar stocks. Studies of statistical arbitrage therefore look at **residual returns**: what remains after removing the common part. The choice of what to remove decides what "reversion" means, so it is a design choice to be made carefully and without looking at the reversion itself.

## The candidates

On each day $t$, every method is fitted on the previous 252 days and applied to day $t$ only. With excess return $x_{i,t} = r_{i,t} - r_{f,t}$:

| method | residual |
|---|---|
| market | $x_{i,t} - \hat\alpha_i - \hat\beta_i\, m_t$, with $m_t$ the CRSP value weighted market |
| market + FF12 | market residual minus the average market residual of the other stocks in the same Fama-French industry |
| market + RMT clusters | the same, with correlation clusters instead of industries (below) |
| PCA($k$) | $x_{i,t} - \hat\alpha_i - s_i\,(P_k z_t)_i$, removing the top $k$ principal components of the correlation matrix |

For PCA, $z_t$ is the vector of standardized excess returns, $s_i$ the stock's volatility over the window, and $P_k = V_k V_k^\top$ the projection on the top $k$ eigenvectors. The residual used later is the exact log residual
$$\Delta Y_{i,t} = \log(1+r_{i,t}) - \log(1+\hat r_{i,t}), \qquad \hat r_{i,t} = r_{f,t} + \hat\alpha_i + s_i (P_k z_t)_i .$$

**Changing universe (two stages).** PCA needs complete data. Stocks in the universe with a full 252 day history (the core, about 990 stocks) give the eigenvectors and the factor returns $F = Z V_k$. Any other universe stock with at least 126 days of history gets its loadings from its own regression on $F$ over the days it has. Code: `residual_reversion/factor_residuals.py`.

## How many factors? Random matrix theory

If returns were pure independent noise, the eigenvalues of a $T \times N$ sample correlation matrix would fill the Marchenko-Pastur band, with upper edge
$$\lambda_+ = \left(1 + \sqrt{N/T}\right)^2 .$$
Eigenvalues above the edge are structure; the count above it is a classical choice of $k$. The example below simulates 5 factors plus noise with the dimensions of our data.
"""), ("code", r"""
from residual_reversion.factor_residuals import fit_window
from residual_reversion.residuals import mp_edge
rng = np.random.default_rng(1)
T, N, k_true = 252, 990, 5
B = rng.standard_normal((N, k_true)) * np.array([1.0, 0.5, 0.4, 0.3, 0.25])
X = rng.standard_normal((T, k_true)) @ B.T + rng.standard_normal((T, N))
fit = fit_window(X, np.arange(N), 10)
q = N / T
sigma2 = 1 - fit.lam[:k_true].sum() / N          # noise share of the standardized variance
lo, hi = sigma2 * (1 - np.sqrt(q)) ** 2, sigma2 * (1 + np.sqrt(q)) ** 2
lam = fit.lam[fit.lam > 1e-8]
fig, ax = plt.subplots(figsize=(8, 3))
ax.hist(lam[lam < 1.5 * hi], bins=60, density=True, color=SERIES[0], alpha=0.6)
grid = np.linspace(lo, hi, 400)
ax.plot(grid, np.sqrt((hi - grid) * (grid - lo)) / (2 * np.pi * grid * q * sigma2), color=INK2, lw=1.5)
ax.axvline(hi, color=SERIES[1], lw=1.5); label_end(ax, hi, ax.get_ylim()[1] * 0.8, "noise edge", dx=4)
ax.set_title("Simulated nonzero eigenvalues (bars) and the Marchenko-Pastur density (line)")
ax.set_xlabel("eigenvalue")
plt.show()
print(f"top eigenvalues: {np.round(fit.lam[:7], 1)}; edge {hi:.2f}; above the edge: {int((fit.lam > hi).sum())} (true factors: 5)")
"""), ("md", r"""
With $N > T$ the matrix has at most 251 nonzero eigenvalues; the rest are zero and are left out of the plot. After standardizing, the noise carries only a share $\sigma^2 < 1$ of each stock's variance (the factors take the rest), which shrinks the band to $\sigma^2(1 \pm \sqrt{N/T})^2$. The code uses Laloux's correction $\sigma^2 = 1 - \lambda_1/N$, which removes only the market's share; it leaves the edge a little too high and the count on the real data slightly conservative.

The 5 planted factors stand far above the edge (29 and up), but a few pure noise eigenvalues also land just above it: at finite size the largest noise eigenvalue fluctuates around the edge (Tracy-Widom), so a raw count overstates the number of factors. On the real data some of the 18 are likely of this kind, which is one more reason the gaps after eigenvalues 2 to 4 below are the better guide to what is stable.

## The real spectrum
"""), ("code", r"""
spec = pd.read_parquet(OUT_DIR / "spectrum_monthly.parquet")
L = spec[[f"l{i}" for i in range(1, 61)]].values
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
ax = axes[0]
ax.plot(spec.index, spec.k_rmt, color=SERIES[0], lw=1.2)
ax.set_title("Eigenvalues above the noise edge, monthly"); ax.set_ylim(0, None)
ax = axes[1]
gap = np.median((L[:, :-1] - L[:, 1:]) / L[:, 1:], axis=0)[:40]
ax.bar(np.arange(1, 41), gap, color=SERIES[0], width=0.7)
ax.set_yscale("log"); ax.set_xlabel("k"); ax.set_title("Median relative gap after eigenvalue k")
plt.show()
print(f"noise edge count: median {spec.k_rmt.median():.0f}, 10% to 90% range {spec.k_rmt.quantile(0.1):.0f} to {spec.k_rmt.quantile(0.9):.0f}")
"""), ("md", r"""
The first eigenvalue (the market) is far above the rest. Clear gaps follow eigenvalues 2 to 4; after that the spectrum decays smoothly into the noise band, with about 18 eigenvalues above the edge in every period.

**Why the gaps matter (Davis-Kahan).** The residual depends only on the space spanned by the first $k$ eigenvectors, not on the eigenvectors one by one. That space is estimated stably only when there is a clear gap between eigenvalues $k$ and $k+1$. With a smooth spectrum, small changes in the data swap directions in and out, and the residual moves from day to day for reasons that have nothing to do with the stocks.

## Choosing k out of sample

The planned criterion avoided reversion entirely: which method leaves residuals that are **least correlated with each other on later days**? For blocks of 63 days, it scores the mean squared off diagonal correlation of the residuals, minus its pure noise value $1/(n-1)$, and the share of each stock's variance left in the residual.
"""), ("code", r"""
s = pd.read_csv(OUT_DIR / "residualization_scores.csv", parse_dates=["date"])
means = s.groupby(["horizon", "method"])[["excess_corr2", "resid_share"]].mean()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, h in zip(axes, ["daily", "5-day"]):
    m = means.loc[h]
    pca = m[m.index.str.startswith("pca")].copy()
    pca.index = pca.index.str[3:].astype(int); pca = pca.sort_index()
    ax.plot(pca.index, pca.excess_corr2, color=SERIES[0], marker="o", ms=4)
    for j, name in enumerate(["market", "market+FF12", "market+RMT"]):
        ax.axhline(m.loc[name, "excess_corr2"], color=SERIES[j + 1], lw=1.2, ls="--")
        label_end(ax, pca.index[-1], m.loc[name, "excess_corr2"], name)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("k (PCA factors)")
    ax.set_title(f"Excess residual correlation, {h} returns")
axes[0].set_ylabel("mean squared correlation beyond noise")
plt.show()
display(pd.read_csv(OUT_DIR / "k_choice.csv"))
"""), ("md", r"""
Two findings:

1. **Industries and correlation clusters remove much less than PCA.** FF12 industries leave about as much shared movement as 2 to 3 PCA factors, the RMT clusters about as much as 5. Clusters force every stock in a group to load 1 on its group and 0 elsewhere, which is cheaper to estimate but misses stocks that sit between groups.
2. **The criterion never turns.** More factors keep lowering the out of sample correlation, up to $k = 200$. Removing estimated factors was expected to add estimation noise $(\beta - \hat\beta) f$ that would eventually outweigh the gain; at this sample size it does not. The criterion therefore cannot choose $k$.

**Decision.** $k = 18$, the median number of eigenvalues above the noise edge, which is stable over 25 years. It keeps every direction that can be told apart from noise in the window, and it was fixed before any reversion result on this universe. $k = 6$ and $k = 50$ are carried along as sensitivity checks. The cost of a higher $k$ is that it removes more variance (the residual share falls from 0.66 at $k = 6$ to 0.60 at $k = 50$), and with it possibly some of the reversion we want to study.
""")])

# ---------------------------------------------------------------------------------------------
notebook("03_reversion_and_null.ipynb", [("md", r"""
# 3. Is there reversion in the residuals, and is it more than the pipeline creates?

## The variance ratio

For daily residual returns $r_t$ the variance ratio over $q$ days is
$$\mathrm{VR}(q) = \frac{\operatorname{Var}(r_t + \dots + r_{t+q-1})}{q \operatorname{Var}(r_t)} = 1 + 2 \sum_{j=1}^{q-1} \left(1 - \frac{j}{q}\right) \rho_j ,$$
with $\rho_j$ the autocorrelation at lag $j$. A random walk has $\mathrm{VR} = 1$ at every $q$; negative autocorrelations (reversion) pull it below 1. It needs no fitted model and no window choice, which is why it is the first check. Returns are divided by their trailing 60 day volatility first, so calm and turbulent periods count equally, and the VR is averaged over stocks. With gaps in the data, only $q$ day sums with all days present count (`variance_ratios_gaps`).

## A two component model

Let the residual price be a random walk plus an Ornstein-Uhlenbeck component with daily AR coefficient $b$, where the OU part contributes a share $\pi$ of the daily variance. Then
$$\mathrm{VR}(q) = (1 - \pi) + \pi\, \frac{1 - b^q}{q (1 - b)} .$$
$\pi$ measures how much of the daily movement reverts, $b$ how fast (half life $\log 2 / -\log b$). A plain OU fit assumes $\pi = 1$.
"""), ("code", r"""
from residual_reversion.reversion import two_component_vr, fit_two_component
qs = np.array([1, 2, 3, 5, 10, 15, 20, 30, 40, 60])
fig, ax = plt.subplots(figsize=(6.5, 3.2))
for j, (pi, b, name) in enumerate([(0.0, 0.9, "random walk"), (1.0, 0.9, "pure OU, half life 6.6 days"),
                                   (0.25, 0.95, "random walk + OU, pi = 0.25")]):
    v = two_component_vr(qs, pi, b)
    ax.plot(qs, v, color=SERIES[j], marker="o", ms=3); label_end(ax, qs[-1], v[-1], name)
ax.set_xscale("log"); ax.set_xlabel("q (days)"); ax.set_ylabel("VR(q)"); ax.set_title("What different processes do to the variance ratio")
plt.show()
"""), ("md", r"""
## The null: what does the pipeline do to data without reversion?

The residuals come out of a rolling estimation that uses the same data, and the VR itself is biased in small samples. So "VR below 1" is not yet evidence. The null shuffles the **dates** of the raw return panel within each calendar year, with the same shuffle for every stock, and reruns the entire pipeline. This keeps the cross sectional correlation and the universe's composition per year, and destroys the order of days, so any VR below 1 that remains was made by the pipeline.

## Result
"""), ("code", r"""
df = pd.read_csv(OUT_DIR / "reversion_replication.csv")
v = df[df.returns == "vol-standardized"]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for j, (panel_name, name) in enumerate([("daily", "daily universe"), ("balanced", "balanced 659 stocks"), ("survivors", "daily universe, survivors only")]):
    s = v[v.panel == panel_name].groupby("q").VR.mean()
    ax.plot(s.index, s.values, color=SERIES[j], marker="o", ms=4); label_end(ax, s.index[-1], s.values[-1], name)
for null, col in (("daily null", SERIES[0]), ("balanced null", SERIES[1])):
    s = v[v.panel == null].groupby("q").VR
    ax.fill_between(s.min().index, s.min().values, s.max().values, color=col, alpha=0.15, lw=0)
ax.set_xscale("log"); ax.set_xlabel("q (days)"); ax.set_ylabel("VR(q)")
ax.set_title("Residual variance ratios, 2007 to 2024 (bands: range over 8 shuffled-date runs)")
plt.show()
tab = v.groupby(["panel", "q"]).VR.mean().unstack("q")[[5, 20, 60]]
display(tab)
"""), ("md", r"""
Both nulls lie below 1, and the daily universe's null lies far below the balanced one. In the daily universe stocks enter and leave, so many residual series are short, and the small sample bias of the VR (each stock's own mean is estimated from the same data) is much larger. The raw VR curves can therefore not be compared across panels. What counts is the **excess over each panel's own null**, $\mathrm{VR}_{\text{null}}(q) - \mathrm{VR}(q)$, and the two component model is fitted to the null corrected curve $1 + \mathrm{VR}(q) - \mathrm{VR}_{\text{null}}(q)$.
"""), ("code", r"""
m = v.groupby(["panel", "q"]).VR.mean().unstack("panel")
pairs = {"daily universe": ("daily", "daily null"), "daily, survivors only": ("survivors", "daily null"),
         "daily, k = 6": ("daily k=6", "daily null"), "daily, k = 50": ("daily k=50", "daily null"),
         "balanced 659 stocks": ("balanced", "balanced null")}
fig, ax = plt.subplots(figsize=(8.5, 3.6))
rows = {}
for j, (name, (real, null)) in enumerate(pairs.items()):
    ex = m[null] - m[real]
    ax.plot(ex.index, ex.values, color=SERIES[j], marker="o", ms=3); label_end(ax, ex.index[-1], ex.values[-1], name)
    rows[name] = {"excess q=5": ex[5], "excess q=20": ex[20], "excess q=60": ex[60],
                  **fit_two_component(qs, (1 + m[real] - m[null]).reindex(qs).values)}
ax.set_xscale("log"); ax.set_xlabel("q (days)"); ax.set_ylabel("VR null minus VR")
ax.set_title("Reversion beyond what the pipeline creates")
plt.show()
display(pd.DataFrame(rows).T)
"""), ("md", r"""
**What this shows.**

* **The reversion is real.** In every panel and at every horizon the VR lies below the whole range of its null, also with $k = 6$ or $k = 50$.
* **In the honest universe it is short term.** In the daily universe the excess reaches about 0.03 by 5 to 20 days and then stops growing: about 3% of the daily residual variance reverts, within days.
* **The slower reversion was largely survivorship.** On the balanced panel the excess keeps growing to 0.066 at 60 days, with a half life of about 5 days. The earlier 95 stock finding (VR(60) about 0.88, half lives of 10 to 22 days) came from such a panel. Restricting the daily universe to survivors already moves it in that direction (0.042 at 60 days); the rest of the gap is composition, since the balanced panel holds only large stocks that existed for 19 years.
* **The choice of $k$ matters little at short horizons.** For 6, 18 and 50 factors the excess is nearly the same up to 10 days. Beyond that, $k = 50$ leaves about a quarter less: more factors also absorb part of the slower reverting movement.

## Why a portfolio can still earn at 5 days

The VR only sees each stock's correlation with its own past. A cross sectional reversal portfolio (notebook 4) earns, following Lo and MacKinlay (1990),
$$\mathbb{E}[\pi] = -\overline{\gamma_{\text{own}}} + \overline{\gamma_{\text{cross}}} - \operatorname{Var}(\mu_i) \quad \text{(schematically)},$$
minus the average own autocovariance, plus the cross autocovariances (stock $j$'s move today predicting stock $i$'s tomorrow), minus the dispersion of mean returns. An own series VR near 1 at short horizons therefore does not rule out a short horizon portfolio profit; lead lag effects between stocks can supply it.
""")])

# ---------------------------------------------------------------------------------------------
notebook("04_reversal_portfolio.ipynb", [("md", r"""
# 4. The reversal portfolio of Cartea, Cucuringu and Jin (2023), with costs

**The paper's method.** Every 3 days, within each group of stocks, compute each stock's 5 day return minus its group's average,
$$D_i = \sum_{s=t-4}^{t} \left(R_{i,s} - \bar R_{g,s}\right).$$
Buy the stocks below their group (losers), sell short those above it (winners), equally weighted, 1 dollar long and 1 dollar short per group. Rebalance after 3 days, or earlier if the book has gained 5% (stop win). The paper forms the groups by clustering correlation matrices and reports a Sharpe ratio of about 1.1, without trading costs. Its own industry benchmark (FF12) reaches 1.08.

**What we test.** (1) Can we reproduce the gross result? (2) Do clusters add anything over FF12 industries or over **one single group**, a benchmark the paper does not run? (3) What is left after costs of 5 basis points per dollar traded? (4) Does it help to compute the signal on the PCA residuals of notebook 2 instead of raw returns? Code: `residual_reversion/reversal.py`, `scripts/run_reversal_test.py`.

The groupings here: FF12 industries, RMT correlation clusters (notebook 2, refitted monthly) instead of the paper's five clustering algorithms, and one group. Our universe holds about 1,000 stocks a day against the paper's 600; the paper leaves some details open (how groups are combined, stop win mechanics), see the module docstring for our choices.
"""), ("code", r"""
s = pd.read_csv(OUT_DIR / "reversal_summary.csv")
s["signal"] = s.signal.str.replace(r"PCA residual k=\d+", "PCA residual", regex=True)
main = s[(s.period == "2000-2022") & s.stop_win]
display(main.pivot_table(index=["grouping", "signal"], columns="costs", values=["ann_return", "sharpe"]))
print("Paper, Table 1, no costs: FF12 10.13% a year, Sharpe 1.08; best clustering (SPONGE_sym) 12.05%, 1.11")
print(f"Turnover: {main.turnover_per_year.mean():.0f} times capital a year, so 5 bp per trade costs about {main.turnover_per_year.mean() * 5e-4:.1%} a year")
"""), ("code", r"""
d = pd.read_parquet(OUT_DIR / "reversal_daily.parquet")
runs = {"one group | raw | stop-win 5%": "one group, raw returns", "FF12 | raw | stop-win 5%": "FF12, raw returns",
        "one group | PCA residual k=18 | stop-win 5%": "one group, PCA residual signal"}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, col, title in zip(axes, ["gross", "net"], ["before costs", "after 5 bp per trade"]):
    for j, (run, name) in enumerate(runs.items()):
        c = d.loc[run, col].cumsum()
        ax.plot(c.index, c.values, color=SERIES[j], lw=1.2, label=name)
    zero_line(ax); ax.set_title(f"Cumulative return, {title}")
axes[0].set_ylabel("sum of daily returns")
axes[0].legend(loc="upper left")
plt.show()
display(s[s.stop_win & (s.costs == "0 bp")].pivot_table(index=["grouping", "signal"], columns="period", values="sharpe"))
"""), ("md", r"""
**What this shows.**

* **Reproduction.** The gross result is in the paper's range: FF12 on raw returns reaches a Sharpe of 0.94 and 7.5% a year against the paper's 1.08 and 10.1%, with a larger universe.
* **Clusters add nothing.** RMT clusters, FF12 industries and a single group give practically the same gross Sharpe once the signal is a residual. The profit is short term reversal, not something the clustering finds.
* **The residual signal is cleaner.** Measuring the 5 day move on PCA residuals instead of raw returns raises the gross Sharpe from about 0.7 to 1.7 for one group: it stops betting against stocks that moved with their factors.
* **Costs remove it.** The book turns over about 137 times its capital a year. At 5 basis points per dollar traded that costs about 7% a year, the whole gross return. Net Sharpe ratios are around zero.
* **It fades.** Gross Sharpe falls from about 2.7 (2000 to 2007) to about 0.7 (2020 to 2025) for the residual signal.

So the published Sharpe above 1 is a gross number for a strategy whose turnover consumes it. That does not make the reversal uninteresting: it is real, it is strongest in some periods, and **when** it is strong is the question of notebook 5.
""")])

# ---------------------------------------------------------------------------------------------
notebook("05_labels_and_ceiling.ipynb", [("md", r"""
# 5. Labels and the predictability ceiling

## A label that needs no fitted model

Earlier models were trained to predict whether an OU fit would beat a random walk. That label depends on the fit, and the fit's own biases leaked into it. The new labels are written down in `docs/label_definitions.md`, before any predictor was looked at. The primary one is **next month's reversal strength**: on each day $s$, within a group $A$, the cross sectional product of the standardized 5 day residual move and the next day's standardized residual,
$$\rho_{A,s} = -\frac{1}{|A|} \sum_{i \in A} z_A(D_{i,s-1})\, z_A(r_{i,s}), \qquad L_{A,t} = \frac{1}{H} \sum_{s \in \text{next month}} \rho_{A,s} .$$
$\rho$ is minus a cross sectional correlation: positive when stocks that ran ahead of their group fall back. It is computed at three levels: the whole universe (market), each RMT cluster, and each stock (keeping only stock $i$'s term).

## How much of a label can any model predict?

A monthly label averages about 21 noisy daily scores. Even if the true reversal strength were known exactly, the label would still differ from it by sampling noise. If $L = \mu + \varepsilon$ with true strength $\mu$ and noise $\varepsilon$, the best possible $R^2$ is
$$R^2_{\max} = \frac{\operatorname{Var}(\mu)}{\operatorname{Var}(L)} = 1 - \frac{\operatorname{Var}(\varepsilon)}{\operatorname{Var}(L)} .$$
The noise variance is estimated from the label's own daily spread, $\operatorname{Var}(\rho_s)/H$. The simulation checks this estimator: the true strength varies over 300 months, a label is built from noisy days, and the estimate is compared with the truth.
"""), ("code", r"""
rng = np.random.default_rng(2)
est, truth = [], []
for sd_mu in [0.0, 0.005, 0.01, 0.02]:
    mu = 0.01 + sd_mu * rng.standard_normal(300)
    rho = mu[:, None] + 0.08 * rng.standard_normal((300, 21))
    L = rho.mean(1)
    noise = rho.var(1, ddof=1).mean() / 21
    est.append(1 - noise / L.var()); truth.append(sd_mu ** 2 / (sd_mu ** 2 + 0.08 ** 2 / 21))
display(pd.DataFrame({"true R2_max": truth, "estimated R2_max": est}, index=["no variation", "small", "medium", "large"]))
"""), ("md", r"""
The estimate tracks the truth, including a value near zero when the true strength does not vary. A second estimate uses labels computed on residuals with dates shuffled within each year (no ordering, so pure noise); it treats any day to day clustering of reversal inside a month as signal, and comes out higher. The first estimate is the conservative one and decides. A level goes on to modelling only if its bootstrap interval lies above zero.

## Result
"""), ("code", r"""
c = pd.read_csv(OUT_DIR / "ceiling.csv")
display(c.set_index(["label", "level"])[["n", "mean", "sd", "R2_max", "R2_max_lo", "R2_max_hi", "R2_max_shuffle", "persist_1m", "persist_12m"]])
m = pd.read_parquet(OUT_DIR / "labels_market.parquet")
m["month"] = m.month.astype(str).pipe(pd.PeriodIndex, freq="M").to_timestamp()
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(m.month, m.label, width=25, color=np.where(m.label > 0, SERIES[0], SERIES[1]))
roll = m.set_index("month").label.rolling(12).mean()
ax.plot(roll.index, roll.values, color=INK2, lw=1.5); label_end(ax, roll.index[-1], roll.values[-1], "12-month mean")
zero_line(ax); ax.set_title("Market reversal strength, monthly label")
plt.show()
"""), ("md", r"""
* **Market level:** about a quarter of the month to month variation is real ($R^2_{\max} \approx 0.25$, interval 0.05 to 0.35). Reversal strength does change over time.
* **Cluster level:** real but small, about 6%.
* **Stock level:** the interval includes zero. A single stock's monthly reversal is mostly noise, so stock level prediction is ruled out before any model is trained.
* **Its own past barely helps:** the correlation with last month's label is 0.13 at market level and 0.06 at cluster level, so whatever drives the variation is mostly not "last month was strong".

## Secondary label: do clusters fall apart?

Clusters are formed from the stocks that moved together most in the past year, so their cohesion is expected to drop afterwards even if nothing changes, a winner's curse. Comparing with the same calculation on data with fully shuffled dates (a world where nothing can change) separates the two.
"""), ("code", r"""
coh = pd.read_parquet(OUT_DIR / "labels_cohesion.parquet")
row = c[c.label == "cohesion loss"].iloc[0]
print(f"cohesion change, real: mean {row['mean']:.3f}; fixed-structure null: mean {row['null_mean']:.3f}")
fig, ax = plt.subplots(figsize=(6.5, 3))
ax.hist(coh.delta, bins=60, color=SERIES[0], alpha=0.7, density=True)
ax.axvline(row["null_mean"], color=SERIES[1], lw=1.5); label_end(ax, row["null_mean"], ax.get_ylim()[1] * 0.85, "mechanical drop (null)")
ax.axvline(coh.delta.mean(), color=INK2, lw=1.5)
ax.set_xlabel("mean pairwise residual correlation: next 63 days minus formation year")
ax.set_title("Cluster cohesion after formation")
plt.show()
"""), ("md", r"""
On average clusters **lose less** cohesion than the mechanical null predicts: correlation structure in real markets is persistent, while in the shuffled world every formation window is a fresh draw. The "deterioration" a model would learn is therefore mostly the winner's curse plus market wide swings in correlation; this is why reversal strength, not cohesion, was made the primary label.
""")])

# ---------------------------------------------------------------------------------------------
notebook("06_prediction.ipynb", [("md", r"""
# 6. Predicting reversal strength: baselines first, then ML

Only the levels that passed the ceiling test are modelled: market and cluster. Predictors are known at the month end, the label covers the next month. Training months end in 2014, validation is 2015 to 2018 (used only to stop LightGBM and the TCN), the test is 2019 to 2025. Scores are out of sample $R^2$ against the training mean, with 12 month block bootstrap intervals, so a common bad year cannot pass as evidence.

| model | what it uses |
|---|---|
| training mean | nothing |
| persistence | last month's label (members' last labels for clusters), slope fitted on training |
| ridge | about ten month end state variables, linear |
| LightGBM | the same, nonlinear |
| TCN | the last 126 days of daily state (market level only, see below) |
"""), ("code", r"""
b = pd.read_csv(OUT_DIR / "baselines.csv")
display(b.pivot_table(index=["level", "model"], columns="split", values=["r2", "r2_lo", "r2_hi"]).round(4))
c = pd.read_csv(OUT_DIR / "ceiling.csv").query("label == 'reversal strength'").set_index("level")
print(f"Ceilings: market {c.loc['market', 'R2_max']:.2f}, cluster {c.loc['cluster', 'R2_max']:.2f}")
"""), ("code", r"""
p = pd.read_parquet(OUT_DIR / "baseline_preds.parquet").query("level == 'market'")
X = ["disp21", "mkt_vol21", "vix", "lab_mean12", "lab_last", "lam1_share", "k_rmt", "mkt_ret21"]
corr = pd.DataFrame({sp: p[p.split == sp][X].corrwith(p[p.split == sp].label) for sp in ("train", "test")})
fig, ax = plt.subplots(figsize=(6.5, 3.4))
y = np.arange(len(X))
ax.barh(y + 0.18, corr["train"], height=0.34, color=SERIES[0], label="train (to 2014)")
ax.barh(y - 0.18, corr["test"], height=0.34, color=SERIES[1], label="test (2019 on)")
ax.set_yticks(y, X); zero_line(ax, "x"); ax.invert_yaxis(); ax.legend(loc="lower right")
ax.set_title("Correlation of each predictor with next month's market reversal strength")
plt.show()
"""), ("md", r"""
**What predicts reversal strength.** Residual dispersion (`disp21`, how much residuals differed across stocks over the last month) and market volatility (`mkt_vol21`, `vix`) are the only predictors whose link holds in both training and test, at correlations of 0.2 to 0.4: **reversion is stronger after turbulent, dispersed months.** Last month's own label and the 12 month mean helped in training and stop helping after 2018.

## The TCN

A temporal convolutional network reads the last 126 days of nine daily channels (daily reversal score, market return and its size, dispersion, spectrum statistics, VIX) and predicts the next 21 days' mean reversal score. It is trained on overlapping daily targets to 2014 and evaluated on exactly the same month end points as the baselines. At cluster level no TCN is possible: clusters are refitted monthly, so a cluster has no history to read.
"""), ("code", r"""
t = pd.read_csv(OUT_DIR / "tcn.csv")
display(t)
e = pd.read_parquet(OUT_DIR / "tcn_preds.parquet")
e = e[e.split == "test"]
idx = e.index.astype(str).map(lambda m: pd.Period(m, "M").to_timestamp())
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(idx, e.label, width=25, color=MUTED, alpha=0.6)
for j, (col, name) in enumerate([("pred_ridge", "ridge"), ("pred_tcn", "TCN")]):
    ax.plot(idx, e[col], color=SERIES[j], lw=1.5, label=name)
ax.legend(loc="lower left", ncol=2)
zero_line(ax); ax.set_title("Test period: market reversal strength (bars) and predictions")
plt.show()
"""), ("md", r"""
## Where this leaves the project

* A simple linear model on two state variables (dispersion and volatility) explains about 5% of next month's market reversal strength out of sample, with an interval above zero. The ceiling is about 25%, so most of the predictable part is not yet captured.
* LightGBM and the TCN do not beat it. With about 170 training months at market level, that is expected: the binding constraint is the number of independent months, not model flexibility.
* At cluster level the gain is about 1.5% with LightGBM, small against a 6% ceiling.

Natural next steps: more informative state variables for the market level question (liquidity, volume, the cross sectional spread of returns at intraday or overnight horizons), a cost aware version of the portfolio that trades only when predicted reversal strength is high (turnover is the binding constraint of notebook 4), and pooling across markets or longer history (CRSP goes back to 1926) to get more independent months.
""")])
# ---------------------------------------------------------------------------------------------
notebook("07_reliability.ipynb", [("md", r"""
# 7. How reliable is reversion? A latent state, a smoothed target, and cost-aware trading

**Idea.** The monthly label of notebook 5 is about three quarters noise. Treat it as a noisy reading of a slowly changing true reversal strength $\mu_m$:
$$L_m = \mu_m + \varepsilon_m,\quad \varepsilon_m \sim N(0, r_m), \qquad \mu_m - \bar\mu = \phi\,(\mu_{m-1} - \bar\mu) + \eta_m,\quad \eta_m \sim N(0, q).$$
The noise variance $r_m$ is **known** month by month: the variance of that month's daily scores divided by their number (notebook 5). That pins down how much of the movement in $L$ is real. The Kalman **filter** gives $\mu_m$ from data up to month $m$ (causal, a predictor); the **smoother** uses later months as well and gives a cleaner but non-causal estimate $S_m$, allowed only as a training target. $S_m / \mathrm{sd}(S_m)$ reads as how reliably reversion was positive. Parameters are fitted on 2000 to 2014 only. Code: `residual_reversion/reliability.py`, `scripts/run_reliability.py`.

A first version ran the same model on the daily scores and was dropped: it explained the daily series by a fast AR(1) with no slow part, so its smoothed target was just the raw label.
"""), ("code", r"""
prm = pd.read_csv(OUT_DIR / "reliability_params.csv", index_col=0)
display(prm[["m", "phi", "half_life", "signal_share"]])
st = pd.read_parquet(OUT_DIR / "reliability_states.parquet").loc["market"]
t = st.index.to_timestamp()
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.bar(t, st.L, width=25, color=MUTED, alpha=0.5, label="monthly label L")
ax.fill_between(t, st.S - 2 * st.S_sd, st.S + 2 * st.S_sd, color=SERIES[0], alpha=0.2, lw=0)
ax.plot(t, st.S, color=SERIES[0], lw=1.8, label="smoothed strength S, with 2 sd band")
zero_line(ax); ax.legend(loc="upper right"); ax.set_title("Market reversal strength: raw label and latent state")
plt.show()
print(f"months with S credibly above zero: {(st.S - 2 * st.S_sd > 0).mean():.0%}; credibly below zero: {(st.S + 2 * st.S_sd < 0).mean():.0%}")
display(st.assign(z=st.S / st.S_sd).groupby(st.index.year)[["S", "z"]].mean().T)
"""), ("md", r"""
**Reading it.** At market level about 22% of the label's variance is the slow state (half life about 3 months), in line with the ceiling of notebook 5. Reversion was never credibly negative, and credibly positive in about 40% of months. Its reliability $S/\mathrm{sd}$ fell from about 3 in 2000 to 2006 to about 1 to 1.5 after 2010. The state moves with residual dispersion (correlation 0.58): reversion is most reliable when residuals are widely spread across stocks.

## Does the smoothed target help a model?

Same predictors as notebook 6 plus the filter's one month forecast; each model is trained once on the raw label $L$ and once on the smoothed $S$, and **always scored on the raw next month label**, the realized outcome. Scoring on $S$ would look better by construction, because $S$ is smoother.
"""), ("code", r"""
r = pd.read_csv(OUT_DIR / "reliability_models.csv")
display(r.pivot_table(index=["level", "model"], columns="split", values=["r2_on_raw_label", "lo", "hi"]).round(4))
"""), ("md", r"""
* **No.** Trained on $S$, ridge and LightGBM do **worse** on the realized outcome than trained on $L$ (market test $R^2$ 0.037 and 0.023 against 0.053 and 0.072). Part of $S$ is a fitted model's smoothing of the past, and the models learn that instead of what drives next month.
* **The state's own forecast predicts nothing out of sample.** The persistence the model finds on 2000 to 2014 does not carry over: after 2018, a strong month says little about the next.
* **Industries:** nothing beyond noise; their own states are short lived or close to constant.
* The best market model remains a small one on dispersion and volatility ($R^2$ about 5 to 7%).

## Can reliability make the strategy pay?

The one group PCA residual book of notebook 4 loses money after costs since 2015. Two levers: trade less (hold longer, only large deviations), and trade only in months when reversion is predicted to be strong enough to beat costs. The variant is chosen on 2000 to 2014 by net Sharpe; the gate uses a map from label to gross return and the average cost, both from training months.
"""), ("code", r"""
v = pd.read_csv(OUT_DIR / "reliability_turnover_variants.csv")
display(v.pivot_table(index=["hold", "p"], columns="period", values=["turnover_per_year", "gross_sharpe", "net_sharpe", "net_ann_return"]).round(3))
display(pd.read_csv(OUT_DIR / "reliability_trading.csv").pivot_table(index=["gate"], columns="period", values=["months_on", "sharpe_net"]).round(3))
"""), ("md", r"""
* **Trading less is not enough.** Every variant has a positive net Sharpe on 2000 to 2014 and a negative or zero one from 2015. The variant chosen on training (hold 10 days, trade only deviations beyond 2%) earns about -1.4% a year net after 2015. The gross edge after 2015 is simply smaller than the cost of capturing it.
* **The gate never switches off.** The predicted monthly gross return stays above the cost hurdle in nearly every month, because the predictable part of reversal strength (5 to 7% of its variance) moves the expected return far less than the gap to costs.

**Conclusion.** The reliability state is a useful description: it shows **when** reversion was reliable (early 2000s, crises, months of high dispersion) and that it has weakened. As a trading signal at this level of predictability it does not overcome costs in a large cap universe with daily rebalancing.
""")])
print("written to", OUT)
