"""Builds notebooks/private/cnn_crsp_windows.ipynb around one question: which spread windows would a desk consider
for an OU trade, and among those, how should the trend be handled? No CNN, no training. Written by Claude,
1 December 2026, on Thies's instructions of that day (the first version, of 30 November, is make_windows_notebook_v1.py).

Per stock CRSP spreads, so the notebook goes to notebooks/private/ (gitignored); PNG and CSV copies of its figures
and tables in notebooks/private/cnn_crsp_windows_files/. Computations: windows_screen.py (and windows_inspect.py's
fits, tested against cnn_oos's). One process.

  python narrative/cnn_crsp/make_windows_notebook.py
  python narrative/cnn_crsp/make_windows_notebook.py --check SCRATCH_DIR   # synthetic stand in, no CRSP
"""
import argparse
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "notebooks" / "private"

HEAD = """# Which spread windows would a desk consider for an OU trade, and among those, how should the trend be handled?

*Built by `narrative/cnn_crsp/make_windows_notebook.py` (Claude, 1 December 2026). No CNN, no training: only the window fit and the target formula. Per stock CRSP residual spreads, so this notebook stays in `notebooks/private/` (CRSP licence).*

**Data.** The primary residuals: point in time universe (top 25% by market cap at the previous close), two stage rolling PCA with $k = 18$. The spread $Y_{i,t} = \\sum_{s \\le t} \\Delta Y_{i,s}$ restarts at 0 in each stretch of consecutive days with a residual.

**Test period closed.** Every train and validation stock of the split (`DESIGN.md`: PERMNOs sorted, shuffled with seed 42, 80/10/10) and no test stock; every window ends on or before 2018-12-31.

**Windows.** 126 days, one every 10 days from each stretch's first day. For a horizon $H$ the fit uses days 1 to $126 - H$ and the target is scored on the last $H$ days ($H = 5$: fit 1 to 121, score 122 to 126; $H = 10$: fit 1 to 116, score 117 to 126).

**Target.** The CRPS skill of the one step OU forecast over the random walk on the scored days, $1 - \\sum \\text{CRPS}_{OU} / \\sum \\text{CRPS}_{RW}$, Gaussian with the sds of the fit days' one step errors (as `cnn_oos`); above 0 means OU beat the random walk. Also the share of windows with MAE gain above 0.

**Filters applied first, to every window, real and null alike.**
1. **Jump filter (8 $\\sigma_{\\text{pre}}$).** $\\sigma_{\\text{pre}}$ is the sd of the stock's daily residual over the up to 252 days before the window (same stretch; at least 126, otherwise the window is dropped). The window is dropped if any daily move on its **fit days** exceeds $8\\,\\sigma_{\\text{pre}}$. Only the fit days are checked, because a desk would not know the scored days; checking them would also remove the scored days' large errors from the target.
2. **756 days of history in the stretch**, which V3's drift needs. It is applied to every option, so None, V1 and V3 are always compared on the same windows; the final table also gives the counts None and V1 would have without it.

The windows left are the **base set**.

**Null.** The sign flip null: every daily residual gets an independent random sign, seeded per stock and stretch (`cnnlib.transform`); the spreads, windows, filters, fits and targets are rebuilt from it. Real and null are shown side by side throughout. Real minus null differences have 90% intervals from 1,000 bootstrap draws of stocks (real and null drawn with the same stocks)."""

SETUP = """import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(r"{root}")
sys.path[:0] = [str(ROOT), str(ROOT / "narrative"), str(ROOT / "narrative" / "cnn_crsp")]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import figstyle as fs, windows_inspect as wi, windows_screen as ws
fs.style()
FIGS = Path(r"{figs}"); FIGS.mkdir(parents=True, exist_ok=True)
def save(fig, name):
    fig.savefig(FIGS / f"{{name}}.png", dpi=110)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
data = {loader}
stocks = sorted(set(data["picks"]) | set(data["sample"]) | {{data["drift"], data["calm"]}})
df = ws.all_rows(data, stocks)
cnt = ws.counts(df); cnt.to_csv(FIGS / "counts.csv", index=False)
cnt"""

S1_MD = """## 1. The screens

On the fit days, under the None fit (demeaned spread; section 3 also uses each option's own fit): $\\hat\\phi = \\sum y_{k-1} y_k / \\sum y_{k-1}^2$ (clipped to $[0.01, 0.999]$, as `cnn_oos`), the mean reversion time $\\tau = -1/\\ln\\hat\\phi$ in trading days, and the half life $\\tau \\ln 2$.

| Screen | Rule | In $\\hat\\phi$ | Source |
|---|---|---|---|
| no screen | every window | | |
| half life at least 1 day | $\\tau \\ln 2 \\ge 1$ | $\\hat\\phi \\ge 0.5$ | the lower bound, applied to every screen below too: drops fits that are pure day to day noise reversal |
| A&L | $\\tau < 30$ days, i.e. $\\kappa > 252/30 = 8.4$ per year; half life under about 21 days | $0.5 \\le \\hat\\phi < e^{-1/30} = 0.9672$ | Avellaneda and Lee (2010), *Statistical arbitrage in the US equities market*, Quantitative Finance 10(7), section 4: "We selected stocks with mean-reversion times less than 1/2 period ($\\kappa > 252/30 = 8.4$)." Appendix: "Fast mean-reversion (compared to the 60-day estimation window) requires that $\\kappa > 252/30$, which corresponds to mean-reversion times of the order of 1.5 months at most. In this case, $0 < b < 0.9672$ ... If $b$ is too close to 1, the mean-reversion time is too long and the model is rejected for the stock under consideration." |
| half life under 10 days | $\\tau \\ln 2 < 10$ ($\\tau < 14.4$) | $0.5 \\le \\hat\\phi < 0.933$ | a stricter step between A&L and 5 days |
| half life under 5 days | $\\tau \\ln 2 < 5$ ($\\tau < 7.2$) | $0.5 \\le \\hat\\phi < 0.871$ | about A&L's median stock in 2007: their Table 3 gives $\\tau$ median 7.5 days (25%: 4.9, 75%: 11) |

**Differences from A&L.** They fit an AR(1) with intercept to the cumulated residual over 60 days and screened stocks daily for trading; here $\\hat\\phi$ comes from the demeaned spread on 121 (or 116) fit days, and a window is screened once. A longer fit window makes $\\hat\\phi$ less noisy and, for the same reversion, closer to its true value, so the same threshold is somewhat stricter here.

Pass rates of the base set (None fit), real against null:"""

S1 = """pr = []
for (smp, H), g in df[df.base].groupby(["sample", "H"], observed=True):
    for sc, lab, _ in ws.SCREENS:
        pr.append({"H": H, "screen": lab, "sample": smp, "pass rate": ws.passes(g.phi_none.values, sc).mean()})
pr = pd.DataFrame(pr).pivot_table(index="screen", columns=["H", "sample"], values="pass rate", sort=False)
pr.round(4)"""

S2_MD = """## 2. What the windows look like

For each screen (None fit, $H = 5$, real), 8 windows drawn at random among the passing ones (seed 11). Each panel: the window rebased to 0, the fit days' mean (solid, dashed over the scored days), the scored days shaded, and on them the one step OU forecast (circles) and the random walk forecast (crosses) with their errors; the inset zooms on the last 10 days. Then 4 null windows per screen, drawn the same way, and a table of what the passing windows look like (real and null)."""

S2 = """rng = np.random.default_rng(11)
b5 = df[df.base & (df.H == 5)]
for sc, lab, _ in ws.SCREENS:
    g = b5[(b5["sample"] == "real") & ws.passes(b5.phi_none.values, sc)]
    pick = g.iloc[np.sort(rng.choice(len(g), min(8, len(g)), replace=False))]
    fig, axes = plt.subplots(2, 4, figsize=(17, 6.6))
    for ax, (_, r) in zip(axes.ravel(), pick.iterrows()):
        D = ws.window_detail(data, int(r.sid), int(r.s0), int(r.start), "real", 5)
        ws.draw(ax, D, "none", fs, title_head=f"{str(D['dates'][0])}: ", small=True)
    axes[0, 0].legend(fontsize=6, loc="upper left")
    fig.suptitle(f"Screen: {lab} (real, None fit, H = 5); 8 random passing windows", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); save(fig, f"2_grid_{sc}"); plt.show()"""

S2_NULL = """fig, axes = plt.subplots(len(ws.SCREENS), 4, figsize=(17, 3.2 * len(ws.SCREENS)))
for i, (sc, lab, _) in enumerate(ws.SCREENS):
    g = b5[(b5["sample"] == "sign_flip") & ws.passes(b5.phi_none.values, sc)]
    pick = g.iloc[np.sort(rng.choice(len(g), min(4, len(g)), replace=False))]
    for ax, (_, r) in zip(axes[i], pick.iterrows()):
        D = ws.window_detail(data, int(r.sid), int(r.s0), int(r.start), "sign_flip", 5)
        ws.draw(ax, D, "none", fs, title_head=f"{lab}, null: ", small=True)
fig.suptitle("Sign flip null: 4 random passing windows per screen (None fit, H = 5)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); save(fig, "2_grid_null"); plt.show()
desc = ws.describe(df); desc.to_csv(FIGS / "describe.csv", index=False)
desc.round(3)"""

S3_MD = """## 3. The trend question, inside each screen

Detrending options: **None** (demean on the fit days), **V1** (a least squares line on the fit days, extended over the scored days), **V3** (remove the mean daily drift of the 756 days before the window, then demean). $\\hat\\phi$ depends on the detrending, so two ways:

* **(a) Screened by the option's own fit:** each option screens with its own $\\hat\\phi$. Different options keep different windows.
* **(b) One common screen by the None fit**, then all three options on the same windows: this isolates the effect of the trend handling on the target.

Trend strength is $|t_b|$, the $t$ statistic of V1's line on the fit days; its share of the target's variance is the $R^2$ of the winsorized target (1st and 99th percentiles of the base set, real and null together, per option and $H$) on $|t_b|$ and $|t_b|^2$.

### 3 (a): how many windows pass per option, and how much the passing sets overlap"""

S3A = """ov = ws.overlap(df); ov.to_csv(FIGS / "overlap.csv", index=False)
ov.assign(screen=ov.screen.map(ws.SNAME)).round(3)"""

S3_TAB_MD = """### Every screen, option, mode and $H$: real and null

`pass_rate` is the share of the base set that passes; `crps_mean_w` the winsorized mean target, `crps_pos` its share above 0, `mae_pos` the share where OU beats the random walk on MAE, `r2_trend` the trend $R^2$. Then real minus null with 90% intervals."""

S3_TAB = """summ, diff = ws.summarize(df)
summ.to_csv(FIGS / "summary.csv", index=False); diff.to_csv(FIGS / "real_minus_null.csv", index=False)
summ.assign(screen=summ.screen.map(ws.SNAME)).round(4)"""

S3_DIFF = """diff.assign(screen=diff.screen.map(ws.SNAME)).round(4)"""

S3_DIST_MD = """### The target's distribution, (b) common screen

Rows screens, columns options; real (blue) against null (orange); winsorized for display. In each title the raw mean, the winsorized mean and the share above 0."""

S3_DIST = """for H in ws.HS:
    gH = df[df.base & (df.H == H)]
    fig, axes = plt.subplots(len(ws.SCREENS), 3, figsize=(15, 2.6 * len(ws.SCREENS)))
    for j, o in enumerate(ws.OPTS):
        lo, hi = np.nanpercentile(gH[f"crps_{o}"].values, [1, 99]); bins = np.linspace(lo, hi, 51)
        for i, (sc, lab, _) in enumerate(ws.SCREENS):
            ax = axes[i, j]; txt = []
            for smp, col in (("real", fs.REAL), ("sign_flip", fs.NULL)):
                g = gH[gH["sample"] == smp]
                v = g[f"crps_{o}"].values[ws.passes(g.phi_none.values, sc)].astype(float)
                ax.hist(np.clip(v, lo, hi), bins=bins, density=True, histtype="step", linewidth=1.4, color=col)
                txt.append(f"{'real' if smp == 'real' else 'null'}: n {len(v):,}, mean {v.mean():+.3f} (w {np.clip(v, lo, hi).mean():+.3f}), > 0 {np.mean(v > 0):.1%}")
            ax.axvline(0, color=fs.TEXT2, linewidth=0.8)
            ax.set_title(f"{lab} | {ws.ONAME[o]}\\n" + "\\n".join(txt), loc="left", fontsize=6.5)
            ax.tick_params(labelsize=6)
    fig.suptitle(f"CRPS skill, H = {H}, screened by the None fit: real (blue) against the sign flip null (orange)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); save(fig, f"3_target_H{H}"); plt.show()"""

S3_HEAT_MD = """### Real minus null: heatmaps

Rows screens, columns options; colour: real minus null (blue above 0, orange below, grey at 0); in each cell the difference, its 90% interval, and a marker: ▲ interval above 0, ▼ below 0, ○ includes 0. Top row: (a) own fit; bottom row: (b) None fit. First the winsorized mean CRPS skill, then the share above 0."""

S3_HEAT = """cmap = LinearSegmentedColormap.from_list("rn", [fs.NULL, "#f2f2f2", fs.REAL])
def heat(stat, title, name, fmt="{:+.4f}", scale=1.0):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    sub = diff[diff.stat == stat]; vmax = np.nanmax(np.abs(sub.real_minus_null.values)) * scale or 1
    for i, mode in enumerate(ws.MODES):
        for j, H in enumerate(ws.HS):
            ax = axes[i, j]; d = sub[(sub["mode"] == mode) & (sub.H == H)]
            Z = np.array([[d[(d.screen == sc) & (d.option == o)].real_minus_null.iloc[0] * scale for o in ws.OPTS] for sc, _, _ in ws.SCREENS])
            ax.imshow(Z, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
            for a, (sc, _, _) in enumerate(ws.SCREENS):
                for b, o in enumerate(ws.OPTS):
                    r = d[(d.screen == sc) & (d.option == o)].iloc[0]
                    mk = "▲" if r.lo90 > 0 else ("▼" if r.hi90 < 0 else "○")
                    ax.text(b, a, f"{mk} {fmt.format(r.real_minus_null * scale)}\\n({fmt.format(r.lo90 * scale)}, {fmt.format(r.hi90 * scale)})",
                            ha="center", va="center", fontsize=7.5, color=fs.TEXT)
            ax.set_xticks(range(3), [ws.ONAME[o] for o in ws.OPTS], fontsize=8)
            ax.set_yticks(range(len(ws.SCREENS)), [lab for _, lab, _ in ws.SCREENS], fontsize=8); ax.grid(False)
            ax.set_title(f"H = {H}, {ws.MNAME[mode]}", loc="left", fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11); fig.tight_layout(); save(fig, name); plt.show()
heat("crps_mean_w", "Real minus null: mean CRPS skill (winsorized)", "3_heat_mean")
heat("crps_pos", "Real minus null: share of windows with CRPS skill above 0 (percentage points)", "3_heat_share", fmt="{:+.1f}", scale=100)"""

S3_R2 = """fig, axes = plt.subplots(2, 2, figsize=(14, 9))
cm = LinearSegmentedColormap.from_list("seq", ["#f2f2f2", fs.FOURTH])
s = summ[summ["sample"] == "real"]; vmax = s.r2_trend.max()
for i, mode in enumerate(ws.MODES):
    for j, H in enumerate(ws.HS):
        ax = axes[i, j]; d = s[(s["mode"] == mode) & (s.H == H)]
        Z = np.array([[d[(d.screen == sc) & (d.option == o)].r2_trend.iloc[0] for o in ws.OPTS] for sc, _, _ in ws.SCREENS])
        Zn = np.array([[summ[(summ["sample"] == "sign_flip") & (summ["mode"] == mode) & (summ.H == H) & (summ.screen == sc) & (summ.option == o)].r2_trend.iloc[0]
                        for o in ws.OPTS] for sc, _, _ in ws.SCREENS])
        ax.imshow(Z, cmap=cm, vmin=0, vmax=vmax, aspect="auto")
        for a in range(Z.shape[0]):
            for b in range(3):
                ax.text(b, a, f"real {Z[a, b]:.1%}\\nnull {Zn[a, b]:.1%}", ha="center", va="center", fontsize=8, color=fs.TEXT)
        ax.set_xticks(range(3), [ws.ONAME[o] for o in ws.OPTS], fontsize=8)
        ax.set_yticks(range(len(ws.SCREENS)), [lab for _, lab, _ in ws.SCREENS], fontsize=8); ax.grid(False)
        ax.set_title(f"H = {H}, {ws.MNAME[mode]}", loc="left", fontsize=9)
fig.suptitle("Share of the target's variance explained by trend strength |t_b| (R², colour: real)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); save(fig, "3_heat_r2"); plt.show()"""

S4_MD = """## 4. Example windows per detrending option

3 windows passing A&L's screen and 3 passing the 5 day screen (None fit, $H = 5$, real; drawn at random with seed 12; the A&L ones among those that do not also pass the 5 day screen, so the two sets differ). Each under None, V1 and V3, as in section 2; the panel title gives that option's own $\\hat\\phi$, half life and target."""

S4 = """rng = np.random.default_rng(12)
g = b5[b5["sample"] == "real"]
al = g[ws.passes(g.phi_none.values, "al") & ~ws.passes(g.phi_none.values, "hl5")]
h5 = g[ws.passes(g.phi_none.values, "hl5")]
rows = [("A&L", r) for _, r in al.iloc[np.sort(rng.choice(len(al), 3, replace=False))].iterrows()] + \\
       [("half life < 5 d", r) for _, r in h5.iloc[np.sort(rng.choice(len(h5), 3, replace=False))].iterrows()]
fig, axes = plt.subplots(len(rows), 3, figsize=(16, 3.5 * len(rows)))
for i, (lab, r) in enumerate(rows):
    D = ws.window_detail(data, int(r.sid), int(r.s0), int(r.start), "real", 5)
    for j, o in enumerate(ws.OPTS):
        ws.draw(axes[i, j], D, o, fs, title_head=f"{ws.ONAME[o]}: ")
    axes[i, 0].set_ylabel(f"{lab}\\n{str(D['dates'][0])} to {str(D['dates'][-1])}\\n|t_b| {r.tabs:.1f}", fontsize=8)
axes[0, 0].legend(fontsize=6, loc="upper left")
fig.tight_layout(); save(fig, "4_examples"); plt.show()"""

S5_MD = """## 5. What this says

{says}

### The candidate setups

One row per setup (screen × detrending × which fit screens; None's two modes are the same setup). $H = 5$ in full, $H = 10$ for the counts and the real minus null differences. "Without the 756 day history": how many windows None and V1 would keep at $H = 5$ if V3's history requirement were not applied (jump filter still applied).

**Stop here: nothing is trained; the choice is Thies's.**"""

S5 = """cand = ws.candidates(summ, diff, df); cand.to_csv(FIGS / "candidates.csv", index=False)
cand"""

TEXT = {
    "grids": """**What each screen lets through** (written by Claude after the run, from the grids and the table above; real, None fit, $H = 5$).

* **No screen** and **half life at least 1 day** are the same set (1 of 219,703 windows fails the floor): mostly slow, wandering or trending spreads with long excursions from the mean (median half life 16.8 days, median $|t_b|$ 9.0, 71% of windows with $|t_b| > 5$).
* **A&L** still lets through mostly trending windows (median half life 11.1 days, $|t_b|$ 6.1, 58% above 5).
* **Half life under 10 days:** fewer trends (7.1 days, $|t_b|$ 4.3, 43%).
* **Half life under 5 days:** choppy spreads that cross their mean often (4.1 days, $|t_b|$ 3.1, 27%).
* **No screen selects jump driven windows:** under every screen the median largest fit day move is 3.8 to 3.9 $\sigma_{\text{pre}}$, about 47% of windows have a move above 4 $\sigma_{\text{pre}}$, and the sd of the moves is about 0.9 $\sigma_{\text{pre}}$.
* **The null's passing windows look the same** by these measures (median $|t_b|$ 9.7, 6.1, 4.2, 2.9), but fewer of them pass: 54.5% against 60.0% for A&L, 3.6% against 4.6% for the 5 day screen.""",
    "says": """*Written by Claude after the run. $H = 5$ unless stated; "mean" is the winsorized mean CRPS skill; intervals 90%.*

* **Does the screen raise the target above the null?** The gap to the null widens as the screen tightens, but the target itself falls. Real minus null (None): $+0.0006$ ($+0.0001$, $+0.0010$) with no screen, $+0.0023$ ($+0.0015$, $+0.0030$) under A&L, $+0.0039$ ($+0.0024$, $+0.0054$) at half life under 10 days, $+0.0022$ ($-0.0022$, $+0.0067$) at under 5 days; at $H = 10$: $+0.0006$, $+0.0028$, $+0.0041$, $+0.0056$ ($+0.0016$, $+0.0096$). The real mean itself: $-0.021$, $-0.031$, $-0.044$, $-0.070$; the share above 0: 52.8%, 53.2%, 52.3%, 49.3%. In every screened set OU still loses to the random walk on average; the null loses more.
* **Within the screened windows, does any detrending option beat None?** Not in the target itself (common screen): V1 is about 0.03 lower at every screen ($-0.062$ against $-0.031$ under A&L, $-0.099$ against $-0.070$ at 5 days); V3 is within 0.003 of None. Against the null, V3 gains in the share above 0 (common screen: $+2.1$, $+2.3$, $+2.2$ points under A&L, 10 and 5 days, against None's $+1.2$, $+1.4$, $+0.7$) but not in the mean ($+0.0024$, $+0.0021$, $-0.0001$). Screened by its own fit, V3's mean gap is the largest: $+0.0029$, $+0.0035$, $+0.0076$ ($+0.0028$, $+0.0123$).
* **Does the line still mainly add trend strength noise?** Yes, though the share is small: V1's trend $R^2$ is 1.6% unscreened and 2.4% under A&L (common screen), against at most 0.8% for None and V3, which fall to 0.0% to 0.3% under the screens. The line also lowers $\hat\phi$, so by its own fit V1 passes far more windows (A&L 91% against None's 60%; 5 days 19% against 4.6%) and largely different ones (overlap with None, Jaccard: 0.64 under A&L, 0.24 at 5 days).
* **How much data each choice leaves** ($H = 5$, real): 402,647 windows of 2,378 stocks end by 2018; the jump filter drops 10.6% of those with a $\sigma_{\text{pre}}$; the 756 day history leaves the base set of 219,703 windows of 1,289 stocks. A&L keeps 131,777 (1,274 stocks), under 10 days 55,414 (1,215), under 5 days 10,092 (1,006); V3 screened by its own fit slightly fewer. None and V1 without the 756 day requirement: the table's last column.
* **Scale:** every real minus null difference is 0.006 or less in CRPS skill, against means of $-0.02$ to $-0.10$.""",
}


def build(check: bool = False, scratch: Path = None):
    if check:
        nb_path, figs, loader = scratch / "cnn_crsp_windows_check.ipynb", scratch / "check_files", "wi.fake_data(n=30)"
    else:
        nb_path, figs, loader = OUT / "cnn_crsp_windows.ipynb", OUT / "cnn_crsp_windows_files", "wi.load(n_sample=None)"
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [md(HEAD), code(SETUP.format(root=ROOT, figs=figs, loader=loader)),
             md(S1_MD), code(S1), md(S2_MD), code(S2), code(S2_NULL), md(TEXT["grids"]),
             md(S3_MD), code(S3A), md(S3_TAB_MD), code(S3_TAB), code(S3_DIFF), md(S3_DIST_MD), code(S3_DIST),
             md(S3_HEAT_MD), code(S3_HEAT), code(S3_R2), md(S4_MD), code(S4), md(S5_MD.format(says=TEXT["says"])), code(S5)]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    ExecutePreprocessor(timeout=5400, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})
    nbformat.write(nb, nb_path)
    print(nb_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", metavar="SCRATCH_DIR", help="synthetic stand in, written to this folder")
    a = ap.parse_args()
    build(check=bool(a.check), scratch=Path(a.check) if a.check else None)
