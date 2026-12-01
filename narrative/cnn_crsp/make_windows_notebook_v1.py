"""(v1, kept for the record; superseded by make_windows_notebook.py on 1 Dec 2026) Builds notebooks/private/cnn_crsp_windows_v1.ipynb: what the CRSP windows look like under each detrending option,
before any CNN training (no model). Written by Claude, 30 November 2026, on Thies's instructions of that day.

Per stock CRSP spreads, so the notebook goes to notebooks/private/ (gitignored), with PNG copies of its figures in
notebooks/private/cnn_crsp_windows_files/. The residual file is read once; only the 206 stocks used are kept.
The computations are in windows_inspect.py (tested against cnn_oos's fits in test_windows_inspect.py).

  python narrative/cnn_crsp/make_windows_notebook.py           # the real notebook (reads CRSP residuals)
  python narrative/cnn_crsp/make_windows_notebook.py --check   # synthetic stand in, to the scratch folder given
"""
import argparse
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "notebooks" / "private"

HEAD = """# The CRSP windows under each detrending option (private)

*Built by `narrative/cnn_crsp/make_windows_notebook.py` (Claude, 30 November 2026). Before any CNN training on CRSP: no model is trained or evaluated here. Per stock CRSP residual spreads, so this notebook stays in `notebooks/private/` (CRSP licence).*

**Data.** The primary residuals: point in time universe (top 25% by market cap at the previous close), two stage rolling PCA with $k = 18$ (`outputs/crsp/residuals_daily_k18.pkl`). The spread is $Y_{i,t} = \\sum_{s \\le t} \\Delta Y_{i,s}$; in the windows it restarts at 0 in each stretch of consecutive days with a residual (as `cnnlib`).

**Test period kept closed.** All stocks here are drawn from the split's train and validation stocks (`DESIGN.md`: PERMNOs sorted, shuffled with seed 42, 80/10/10), so no test stock is looked at; every window that enters a figure or an aggregate ends on or before 2018-12-31.

**Picks (fixed before looking).**
* 4 stocks at random (seed 0) among the train and validation stocks with at least 10 years (2,520 days) with a residual.
* 1 stock with a large drift: among the other stocks of that pool with at least 756 days with a residual up to 2014-12-31, the largest $|t|$ of the mean daily residual on those days, $|\\bar{\\Delta Y}| / s \\cdot \\sqrt{n}$.
* 1 calm stock: from the same candidates (without the drift stock), the smallest sd of the daily residual up to 2014-12-31.
* Aggregates: all windows of the 4 random stocks plus 200 more stocks drawn at random (seed 1) from the train and validation stocks with at least one window (the drift and calm stocks enter only if drawn)."""

SETUP = """import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(r"{root}")
sys.path[:0] = [str(ROOT), str(ROOT / "narrative"), str(ROOT / "narrative" / "cnn_crsp")]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import figstyle, windows_inspect as wi
figstyle.style()
REAL, NULL, THIRD, FOURTH, GREY = figstyle.REAL, figstyle.NULL, figstyle.THIRD, figstyle.FOURTH, figstyle.TEXT2
FIGS = Path(r"{figs}"); FIGS.mkdir(parents=True, exist_ok=True)
def save(fig, name):
    fig.savefig(FIGS / f"{{name}}.png", dpi=110)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
data = {loader}
info = data["info"]
shown = data["picks"] + [data["drift"], data["calm"]]
label = {{p: f"random pick {{i + 1}}" for i, p in enumerate(data["picks"])}}
label[data["drift"]], label[data["calm"]] = "large drift (pre-2015 rule)", "calm (pre-2015 rule)"
print(f"{{info['stocks_total']:,}} stocks in the file, {{info['stocks_with_windows']:,}} with at least one window, "
      f"{{info['train_val_stocks']:,}} of them train or validation stocks, {{info['pool_10y']:,}} of those with 10 years.")
print("random picks:", data["picks"])
print(f"large drift: {{data['drift']}} (|t| {{info['drift_t']:.1f}}, mean {{info['drift_mean_bp']:+.1f}} bp/day, "
      f"sd {{info['drift_sd_bp']:.0f}} bp; {{info['pre_candidates']:,}} candidates)")
print(f"calm: {{data['calm']}} (sd {{info['calm_sd_bp']:.0f}} bp/day up to 2014)")"""

SPREADS_MD = """## 1. The spreads

The full residual spread of each shown stock (the 4 random picks, then the drift and the calm stock), shaded where the stock has a residual (in the universe and fitted); the dotted line marks 2018-12-31, after which nothing below is used. **What to look for:** the level (where the spread sits and whether it keeps coming back there), drift (a steady slope over years, which an OU around a fixed level cannot have), and jumps (single day moves, often news, that shift the level for good)."""

SPREADS = """dts = data["dates"].astype("datetime64[ns]")
fig, axes = plt.subplots(len(shown), 1, figsize=(12, 2.3 * len(shown)), sharex=True)
for ax, p in zip(axes, shown):
    x = data["series"][p]; fin = np.isfinite(x)
    Y = np.where(fin, np.cumsum(np.where(fin, x, 0.0)), np.nan)
    e = np.diff(np.r_[0, fin.astype(int), 0])
    for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)):
        ax.axvspan(dts[a], dts[b - 1], color=REAL, alpha=0.08, linewidth=0)
    ax.plot(dts, Y, color=REAL, linewidth=1)
    ax.axvline(np.datetime64("2018-12-31"), color=GREY, linestyle=":", linewidth=1)
    ax.set_title(f"permno {p}, {label[p]}: {fin.sum():,} days with a residual", loc="left", fontsize=9)
    ax.set_ylabel("Y (log)")
fig.suptitle("Residual spreads (shaded: in the universe with a residual)", x=0.01, ha="left")
fig.tight_layout(); save(fig, "1_spreads"); plt.show()"""

CUT_MD = """## 2. How windows are cut

On the first random pick's longest stretch: 126 day windows start every 5 days (each band is one window; 27 consecutive windows shown). One window is highlighted. Below it, the same window split for $H = 5$ (fit on days 1 to 121, scored on days 122 to 126) and for $H = 10$ (fit on days 1 to 116, scored on days 117 to 126)."""

CUT = """p = data["picks"][0]; x = data["series"][p]
s0, L = max(wi.cl.stretches(np.isfinite(x)), key=lambda z: z[1])
X = np.cumsum(x[s0:s0 + L]); d = data["dates"][s0:s0 + L]
ok_end = np.flatnonzero(d <= wi.LAST_DAY)[-1]
a = 5 * (min(L // 2, ok_end - 126 - 135) // 5)
starts = a + np.arange(0, 135, 5); hl = starts[10]; dn = d.astype("datetime64[ns]")
fig = plt.figure(figsize=(12, 9.5)); gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.0, 1.2])
ax0 = fig.add_subplot(gs[0, :]); ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
seg = slice(starts[0], starts[-1] + 126)
ax0.plot(dn[seg], X[seg], color=REAL, linewidth=1.2)
ax0.axvspan(dn[hl], dn[hl + 125], color=FOURTH, alpha=0.12, linewidth=0)
ax0.set_title(f"permno {p}: the spread, the highlighted window shaded", loc="left", fontsize=9); ax0.set_ylabel("Y (log)")
for i, s in enumerate(starts):
    ax1.plot([dn[s], dn[s + 125]], [i, i], color=FOURTH if s == hl else GREY, linewidth=3.5 if s == hl else 1.2, solid_capstyle="round")
ax1.invert_yaxis(); ax1.set_ylabel("window, every 5 days"); ax1.grid(False)
k = np.arange(1, 127); w = X[hl:hl + 126]
for j, H in enumerate((5, 10)):
    ax = fig.add_subplot(gs[2, j]); M = 126 - H
    ax.axvspan(M + 0.5, 126.5, color=NULL, alpha=0.12, linewidth=0)
    ax.plot(k[:M], w[:M], color=REAL, linewidth=1.2, label=f"fit days 1 to {M}")
    ax.plot(k[M - 1:], w[M - 1:], color=NULL, linewidth=1.8, label=f"scored days {M + 1} to 126")
    ax.set_title(f"H = {H}", loc="left", fontsize=9); ax.set_xlabel("day in the window"); ax.legend(fontsize=7)
fig.tight_layout(); save(fig, "2_cutting"); plt.show()"""

AGG_COMPUTE_MD = """## 3. Every window of the used stocks, under every option

Computed once here and used by the next sections: for the 206 stocks (4 random, drift, calm, 200 sampled), real and sign flip null (one random sign per daily residual, seeded per stock and stretch as `cnnlib.transform`), $H = 5$ and $H = 10$, each window's $\\hat\\phi$, MAE gain and CRPS skill under None, V1 and V3, V1's trend $|t_b|$, and V2's filter. No model."""

AGG_COMPUTE = """win = wi.all_windows(data, sorted(set(shown) | set(data["sample"])))
agg_stocks = set(data["picks"]) | set(data["sample"])
A = win[win.sid.isin(agg_stocks)]
print(f"{len(win):,} rows; aggregates over {A.sid.nunique()} stocks and "
      f"{len(A[(A['sample'] == 'real') & (A.H == 5)]):,} windows per sample and horizon")"""

OPT_MD = """## 4. The detrending options on the same windows

Six windows of the shown stocks ($H = 5$, real; each has the 756 days of history V3 needs): the two calmest and the two most volatile (sd of the daily moves on the fit days) and the two with the strongest drift ($|t_b|$ of V1's line), each pair from two different stocks. One row per window, one panel per option:

* **None:** demean on the fit days.
* **V1:** a least squares line on the fit days, extended over the scored days.
* **V2:** V1, plus whether the window passes the trend filter (`cnn_oos.v2_pass`: $|b| \\cdot 252 \\le \\min(0.20,\\ 2 |\\mu_{\\text{pre}}| \\cdot 252)$ with $\\mu_{\\text{pre}}$ the mean daily move since the stretch's first day, and the two halves of the fit days with slopes of one sign, the larger at most 3 times the smaller). A failed window is greyed: V2 drops it.
* **V3:** remove the mean daily drift of the 756 days before the window, then demean on the fit days.

Each panel: the window (rebased to 0 on day 1), the fitted level or line (dashed over the scored days), the scored days shaded, and on them the one step OU forecast $\\text{base}_k + \\hat\\phi\\, (Y_{k-1} - \\text{base}_{k-1})$ (circles) and the random walk forecast $Y_{k-1} + (\\text{base}_k - \\text{base}_{k-1})$ (crosses; for V1 to V3 a random walk with the option's drift, as in `cnn_oos`), each with its error as a vertical line; the inset zooms on the last 10 days (its y range fits the spread and the forecasts, so a distant fitted level may lie outside it). Title: $\\hat\\phi$, the half life $\\ln 2 / (-\\ln \\hat\\phi)$, and the targets for $H = 5$ (CRPS skill and MAE gain; above 0 means OU beat the random walk)."""

OPT = """ex = wi.pick_examples(win, shown)
rows = [(kind, i, key) for kind in ("calm", "volatile", "drift") for i, key in enumerate(ex[kind])]
fig, axes = plt.subplots(len(rows), 4, figsize=(19, 3.7 * len(rows)))
axes = np.atleast_2d(axes)
H, M = 5, 121; k = np.arange(1, 127); ks = np.arange(M, 126)
for r, (kind, i, (sid, s0, start)) in enumerate(rows):
    D = wi.detail(data, int(sid), int(s0), int(start), H=H)
    W0 = D["W"][0]; W = D["W"] - W0
    for c, o in enumerate(wi.OPTIONS):
        ax = axes[r, c]; f = D["fits"][wi.src(o)]
        base = f["base"][0] - W0; Y = f["Y"][0]; phi = f["phi"][0]
        ou = base[ks] + phi * Y[ks - 1]; rw = W[ks - 1] + base[ks] - base[ks - 1]
        for a_ in (ax, ax.inset_axes([0.60, 0.04, 0.38, 0.40])):
            a_.axvspan(M + 0.5, 126.5, color=NULL, alpha=0.10, linewidth=0)
            a_.plot(k, W, color=REAL, linewidth=1, label="window")
            a_.plot(k[:M], base[:M], color=FOURTH, linewidth=1.3, label="fitted level or line")
            a_.plot(k[M - 1:], base[M - 1:], color=FOURTH, linewidth=1.3, linestyle="--")
            a_.plot(k[ks], ou, "o", color=THIRD, markersize=4, label="OU forecast")
            a_.plot(k[ks], rw, "x", color=NULL, markersize=5, label="random walk forecast")
            for kk, u, v, y in zip(k[ks], ou, rw, W[ks]):
                a_.plot([kk - 0.15] * 2, [u, y], color=THIRD, linewidth=1)
                a_.plot([kk + 0.15] * 2, [v, y], color=NULL, linewidth=1)
        ins = ax.child_axes[-1]; z = slice(M - 6, 126)
        vals = np.r_[W[z], ou, rw]; pad = 0.15 * (vals.max() - vals.min() + 1e-9)
        ins.set_xlim(M - 5.5, 126.5); ins.set_ylim(vals.min() - pad, vals.max() + pad)
        ins.set_xticks([M - 4, M, 126]); ins.tick_params(labelsize=6); ins.grid(False)
        t = (f"{wi.NAMES[o]}\\nphi {phi:.3f}, half life {wi.half_life(phi):.1f} d; "
             f"CRPS skill {f['crps'][0]:+.3f}, MAE gain {f['mae'][0]:+.3f}")
        if o == "v2":
            cap = min(wi.oos.V2_CAP, wi.oos.V2_MULT * abs(D["mu_pre"]) * 252)
            t += f"\\nfilter: {'pass' if D['v2_pass'] else 'FAIL'} (|b| {abs(D['fits']['v1']['slope'][0]) * 252:.2f}/yr, cap {cap:.2f}/yr)"
            if not D["v2_pass"]:
                ax.set_facecolor("#efefef")
        ax.set_title(t, loc="left", fontsize=7.5)
        if c == 0:
            ax.set_ylabel(f"{kind} {i + 1}: permno {sid}\\n{str(D['dates'][0])} to {str(D['dates'][-1])}", fontsize=8)
axes[0, 0].legend(fontsize=6, loc="upper left")
fig.tight_layout(); save(fig, "4_options"); plt.show()"""

INPUTS_MD = """## 5. The inputs the CNN would see

For the calmest and the most volatile window above (fit days 1 to 121, $H = 5$). Rows share their y axis, so the two windows can be compared directly.

* **Old, shape only** (run 1): the fit days z-scored by their own mean and sd, $z_k = (Y_k - \\bar Y)/s_Y$, with $\\Delta z_k$ and $\\Delta z_k^2$ (0 on day 1, as `cnn_oos/train.channels`).
* **Volatility aware:** $(Y_k - \\bar Y)/\\sigma_{\\text{pre}}$ and $\\Delta Y_k / \\sigma_{\\text{pre}}$, with $\\sigma_{\\text{pre}}$ the sd of the stock's daily residual over the 252 days before the window (same stretch), and the market wide residual volatility ratio $v_k / \\bar v_{\\text{pre}}$, where $v_k$ is the root mean square of all stocks' residuals over the 20 days up to day $k$ and $\\bar v_{\\text{pre}}$ its mean over the 252 days before the window."""

INPUTS = """pair = [("calm", ex["calm"][0]), ("volatile", ex["volatile"][0])]
names = ["old: z", "old: Δz", "old: Δz²", "new: (Y − Ȳ)/σ_pre", "new: ΔY/σ_pre", "new: market residual vol ratio"]
fig, axes = plt.subplots(6, 2, figsize=(13, 13), sharex=True, sharey="row")
M = 121; kk = np.arange(1, M + 1); summ = []
for c, (kind, (sid, s0, start)) in enumerate(pair):
    D = wi.detail(data, int(sid), int(s0), int(start), H=5)
    V = D["W"][:M]
    z = (V - V.mean()) / V.std(); dz = np.r_[0, np.diff(z)]
    yb = (V - V.mean()) / D["sig_pre"]; dy = np.r_[0, np.diff(V)] / D["sig_pre"]
    vr = D["mvol"][:M] / D["mvol_pre"]
    for r, (y, nm) in enumerate(zip([z, dz, dz ** 2, yb, dy, vr], names)):
        ax = axes[r, c]
        ax.plot(kk, y, color=REAL if r < 3 else THIRD, linewidth=1)
        if c == 0: ax.set_ylabel(nm, fontsize=8)
        summ.append({"window": kind, "channel": nm, "min": y.min(), "max": y.max(), "sd": y.std()})
    axes[0, c].set_title(f"{kind}: permno {sid}, {str(D['dates'][0])} to {str(D['dates'][M - 1])}\\n"
                         f"sd of daily moves on the fit days {np.diff(V).std() * 1e4:.0f} bp, sigma_pre {D['sig_pre'] * 1e4:.0f} bp "
                         f"({D['sig_pre_days']} days)", loc="left", fontsize=8)
    axes[-1, c].set_xlabel("fit day")
fig.tight_layout(); save(fig, "5_inputs"); plt.show()
pd.DataFrame(summ).pivot(index="channel", columns="window", values=["min", "max", "sd"]).round(2)"""

AGG_MD = """## 6. Aggregates: real against the sign flip null

Over every window of the 204 aggregate stocks ending by 2018, for each option and $H$, no training: only the target formula. The target is the CRPS skill (Gaussian CRPS with the sds of the fit days' one step errors, as `cnn_oos`); it has long tails, so its mean is shown raw and winsorized at the 1st and 99th percentiles of real and null together. "OU beats RW" is the share of windows with MAE gain above 0. The share explained by trend strength is the $R^2$ of the winsorized target on $|t_b|$ and $|t_b|^2$ (V1's line on the same fit days). Real minus null differences have 90% intervals from 1,000 bootstrap draws of stocks (real and null drawn with the same stocks)."""

AGG_TABLE = """agg = wi.aggregate(A)
rmn = wi.real_minus_null(A)
agg.to_csv(FIGS / "aggregates.csv", index=False); rmn.to_csv(FIGS / "real_minus_null.csv", index=False)
show = agg[["H", "option", "sample", "windows_kept", "kept_share", "phi_median", "phi_at_cap", "crps_mean", "crps_mean_w",
            "crps_pos", "mae_pos", "r2_trend", "v2_pass_rate"]]
show.round(4)"""

RMN_TABLE = """rmn.round(4)"""

FIG_PHI = """bins = np.linspace(0, 1, 51)
fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True)
for r, H in enumerate(wi.HS):
    for c, o in enumerate(wi.OPTIONS):
        ax = axes[r, c]
        for smp, col in (("real", REAL), ("sign_flip", NULL)):
            g = A[(A.H == H) & (A["sample"] == smp)]
            v = g[f"{wi.src(o)}_phi"].values[wi.option_mask(g, o)]
            ax.hist(v, bins=bins, density=True, histtype="step", linewidth=1.6, color=col,
                    label=f"{'real' if smp == 'real' else 'sign flip null'} (median {np.median(v):.3f})")
        ax.set_title(f"{wi.NAMES[o]}, H = {H}", loc="left", fontsize=9); ax.legend(fontsize=7, loc="upper left")
        if r == 1: ax.set_xlabel("phi on the fit days (clipped to 0.01, 0.999)")
fig.suptitle("Distribution of phi: real against the sign flip null", x=0.01, ha="left")
fig.tight_layout(); save(fig, "6a_phi"); plt.show()"""

FIG_TARGET = """fig, axes = plt.subplots(2, 4, figsize=(16, 6.8))
for r, H in enumerate(wi.HS):
    for c, o in enumerate(wi.OPTIONS):
        ax = axes[r, c]; lo, hi = wi.winsor_bounds(A, H, o); bins = np.linspace(lo, hi, 61); txt = []
        for smp, col in (("real", REAL), ("sign_flip", NULL)):
            g = A[(A.H == H) & (A["sample"] == smp)]
            v = g[f"{wi.src(o)}_crps"].values[wi.option_mask(g, o)]
            ax.hist(np.clip(v, lo, hi), bins=bins, density=True, histtype="step", linewidth=1.6, color=col,
                    label="real" if smp == "real" else "sign flip null")
            txt.append(f"{'real' if smp == 'real' else 'null'}: mean {v.mean():+.3f} (wins. {np.clip(v, lo, hi).mean():+.3f}), > 0: {np.mean(v > 0):.1%}")
        ax.axvline(0, color=GREY, linewidth=0.8)
        ax.set_title(f"{wi.NAMES[o]}, H = {H}\\n" + "\\n".join(txt), loc="left", fontsize=7.5)
        if r == 0 and c == 0: ax.legend(fontsize=7)
        if r == 1: ax.set_xlabel("CRPS skill on the scored days (winsorized for display)")
fig.suptitle("Distribution of the target: real against the sign flip null", x=0.01, ha="left")
fig.tight_layout(); save(fig, "6b_target"); plt.show()"""

DOTS = """def dots(col, ylabel, title, name, ref=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, H in zip(axes, wi.HS):
        for j, (smp, colr) in enumerate((("real", REAL), ("sign_flip", NULL))):
            g = agg[(agg.H == H) & (agg["sample"] == smp)].set_index("option").loc[list(wi.OPTIONS)]
            x = np.arange(4) + (j - 0.5) * 0.18
            ax.plot(x, g[col], "o", color=colr, markersize=8, label="real" if smp == "real" else "sign flip null")
            for xi, v in zip(x, g[col]): ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(6, -3), fontsize=7, color=figstyle.TEXT)
        if ref is not None: ax.axhline(ref, color=GREY, linewidth=0.8)
        ax.set_xticks(range(4), [wi.NAMES[o] for o in wi.OPTIONS], fontsize=8); ax.set_title(f"H = {H}", loc="left", fontsize=9)
    axes[0].set_ylabel(ylabel); axes[0].legend(fontsize=7)
    fig.suptitle(title, x=0.01, ha="left"); fig.tight_layout(); save(fig, name); plt.show()

dots("mae_pos", "share of windows with MAE gain > 0", "How often OU beats the random walk on the scored days", "6c_ou_beats_rw", ref=0.5)"""

FIG_R2 = """dots("r2_trend", "R² of the target on |t_b|, |t_b|²", "Share of the target's variance explained by in-window trend strength", "6d_trend_r2")"""

FIG_V2 = """fig, ax = plt.subplots(figsize=(6.5, 3.6))
for j, (smp, colr) in enumerate((("real", REAL), ("sign_flip", NULL))):
    g = agg[(agg.option == "v2") & (agg["sample"] == smp)].set_index("H").loc[list(wi.HS)]
    x = np.arange(len(wi.HS)) + (j - 0.5) * 0.18
    ax.plot(x, g.v2_pass_rate, "o", color=colr, markersize=8, label="real" if smp == "real" else "sign flip null")
    for xi, v in zip(x, g.v2_pass_rate): ax.annotate(f"{v:.1%}", (xi, v), textcoords="offset points", xytext=(6, -3), fontsize=7)
ax.set_xticks(range(len(wi.HS)), [f"H = {h}" for h in wi.HS]); ax.set_ylabel("V2 pass rate\\n(windows with 252 days of history)")
ax.set_title("How many windows the V2 trend filter keeps", loc="left", fontsize=10); ax.legend(fontsize=7)
fig.tight_layout(); save(fig, "6e_v2_pass"); plt.show()"""

KEPT = """kept = agg.pivot_table(index=["option"], columns=["H", "sample"], values="windows_kept").loc[list(wi.OPTIONS)]
kept"""

CHOICE_MD = """## 7. What this says about the choice

{choice}"""

TEXT = {
    "inputs": """**What the two windows look like** (written by Claude after the run, from the figure above).

* **Old, shape only:** the calm and the volatile window look alike. Both $z$ series stay within about $\pm 2$ to $\pm 4$, and the volatile window differs only by one large jump (day 95). Its daily moves are about 30 times the calm window's (904 bp against 29 bp), and none of that is visible after z-scoring.
* **Volatility aware:** the volatile window looks clearly different. $(Y - \bar Y)/\sigma_{\text{pre}}$ spans about $-38$ to $+18$ against about $\pm 4$ for the calm one, and $\Delta Y/\sigma_{\text{pre}}$ reaches $-41$. The market wide volatility ratio sits near 1 in the calm window (2017) and rises to about 2.2 in the volatile one (autumn 2008).""",
    "choice": """*Written by Claude after the run; aggregates over 183 of the 204 stocks (21 have no window ending by 2018), 62,740 windows per sample and horizon.*

* **The target is below 0 on average under every option, real and null alike.** The mean CRPS skill (winsorized) is about $-0.02$ for None and V3 and about $-0.06$ for V1 and V2 at $H = 5$ ($-0.03$ and $-0.08$ at $H = 10$); about half the windows have a target above 0. Out of window, the one step OU forecast loses to the random walk on average.
* **Which option gives a target that differs from the null at all.** Only **V3**, on all three statistics and at both horizons, and only by a little: at $H = 5$ real minus null is $+0.0016$ in mean CRPS skill (90% interval $0.0006$ to $0.0026$), $+1.4$ points in the share above 0 ($0.8$ to $2.0$), and $+1.0$ point in the share where OU beats the random walk on MAE ($0.3$ to $1.6$); about the same at $H = 10$. **None** differs only in the share above 0 ($+1.1$ points at $H = 5$, $+1.0$ at $H = 10$), not in the mean or in MAE. **V1** does not differ on any statistic. **V2** keeps too few windows to tell (intervals of $\pm 2$ to $3$ points), and its MAE share is lower on real than on null.
* **Which one the trend strength dominates.** None does, in the sense of variance: $|t_b|$ and $|t_b|^2$ explain at most 3.7% of the target's variance under any option. The largest share is V1's (1.8% at $H = 5$, 3.7% at $H = 10$), as large on the null as on real, and V1's extended line is also what pulls its target down by about 0.035 relative to None. V3 and None: 0.7% to 1.6%.
* **How many windows each option keeps.** None and V1 all of them (62,740; 183 stocks). V3 63% (39,537; 99 stocks), the windows with 756 days of history in the same stretch, so long stretches are favoured. V2 3.7% on real and 4.4% on the null (2,298 and 2,774 windows): its drift cap is $\min(0.20,\ 2 |\mu_{\text{pre}}| \cdot 252)$, which is near 0 when a residual spread has no long run drift, so it fails all six example windows above.
* $\hat\phi$: medians 0.92 (V1) to 0.97 (V3), slightly lower on real than on the null under every option (for example 0.959 against 0.963 for None at $H = 5$).""",
}


def build(check: bool = False, scratch: Path = None):
    if check:
        nb_path, figs, loader = scratch / "cnn_crsp_windows_check.ipynb", scratch / "check_files", "wi.fake_data()"
    else:
        nb_path, figs, loader = OUT / "cnn_crsp_windows_v1.ipynb", OUT / "cnn_crsp_windows_v1_files", "wi.load()"
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [md(HEAD), code(SETUP.format(root=ROOT, figs=figs, loader=loader)),
             md(SPREADS_MD), code(SPREADS), md(CUT_MD), code(CUT), md(AGG_COMPUTE_MD), code(AGG_COMPUTE),
             md(OPT_MD), code(OPT), md(INPUTS_MD), code(INPUTS), md(TEXT["inputs"]),
             md(AGG_MD), code(AGG_TABLE), code(RMN_TABLE), code(FIG_PHI), code(FIG_TARGET), code(DOTS), code(FIG_R2),
             code(FIG_V2), md("Windows each option keeps (per option, horizon and sample):"), code(KEPT),
             md(CHOICE_MD.format(choice=TEXT["choice"]))]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})
    nbformat.write(nb, nb_path)
    print(nb_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", metavar="SCRATCH_DIR", help="synthetic stand in, written to this folder")
    a = ap.parse_args()
    build(check=bool(a.check), scratch=Path(a.check) if a.check else None)
