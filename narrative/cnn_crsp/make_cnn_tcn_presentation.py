"""Build the CNN and TCN presentation notebook (notebooks/cnn_crsp/cnn_tcn_procedure.ipynb).

Written 1 December 2026, in the style of narrative/route/make_hmm_presentation.py. The notebook reads only
aggregate results (results/narrative/cnn_crsp/v2/): fold level and test period summaries, no per stock rows, no
identifiers. Example windows are synthetic. The notebook is yours to edit; this script refuses to overwrite it unless
--force is given.
  python narrative/cnn_crsp/make_cnn_tcn_presentation.py [--force]
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "cnn_crsp" / "cnn_tcn_procedure.ipynb"
CELLS = []


def md(t):
    CELLS.append(nbf.v4.new_markdown_cell(t.strip()))


def code(t):
    CELLS.append(nbf.v4.new_code_cell(t.strip()))


md(r"""
# Can a neural network tell which residual spreads will close?

*A walk through of the CNN and TCN study on CRSP residual spreads with the closure target. Built on 1 December 2026 from `narrative/cnn_crsp/make_cnn_tcn_presentation.py`. Every number below is read from the stored aggregate results (`results/narrative/cnn_crsp/v2/`); nothing here is per stock. Design and results: `narrative/cnn_crsp/DESIGN.md` ("Target 2"), `EXPLORE.md`, `CHECKS_T2.md`.*
""")

md(r"""
## Settings

The settings below only steer what is shown (which stored results, colours, the axis range of the summary plots). The runs themselves are fixed by the design files; changing a setting here does not rerun anything.
""")

code(r"""
# ---------------- EDIT HERE ----------------
RESULTS = "results/narrative/cnn_crsp/v2"   # aggregate results, relative to the repo root
PICK = ("cnn", "screen_al")                 # the pick, as recorded in EXPLORE.md before the test run
COLORS = {"cnn": "#2a6fdb", "tcn": "#d9822b", "closure": "#59636e"}
XLIM_DIFF = (-0.06, 0.08)                   # axis range of the difference plots (rows outside are marked)
MAX_LAG_SHOWN = 60                          # lags shown in the attribution plot
# --------------------------------------------
import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore", message=".*padding='same'.*")   # PyTorch's note on even kernels with padding='same'
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parents[1]
sys.path[:0] = [str(ROOT / "narrative" / "cnn_crsp"), str(ROOT / "narrative"), str(ROOT)]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
R = ROOT / RESULTS
STATE = json.loads((R / "explore" / "state.json").read_text(encoding="utf-8"))
TEST = json.loads((R / "explore" / "test_pick.json").read_text(encoding="utf-8"))
CHK = json.loads((R / "checks" / "checks.json").read_text(encoding="utf-8")) if (R / "checks" / "checks.json").exists() else None
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#d8dee4", "axes.axisbelow": True, "font.size": 9})
iv = lambda m, lo, hi, k=3: f"{m:+.{k}f} ({lo:+.{k}f} to {hi:+.{k}f})"
ivs = lambda s, k=3: iv(s["mean"], s["lo90"], s["hi90"], k)
""")

md(r"""
## 1. The question

Avellaneda and Lee (2010) trade a stock's residual (its return after removing what stocks share) as a mean reverting spread. Earlier tests in this project found that per stock OU forecasts on CRSP residuals did no better than on the same series with the sign of every daily move flipped at random. This notebook asks a narrower question: **when a residual spread is away from its recent mean, can a network tell, from the window alone, how much of the gap will close over the next days, better than the plain OU fit can?** And is what it finds reversion, or something the null shares?
""")

md(r"""
## 2. Data and windows

* **Universe:** daily CRSP, the point in time top 25% of US common stocks by market cap, delisted stocks included.
* **Residuals:** two stage rolling PCA with $k = 18$ factors; a stock's spread $Y_t$ is its cumulated residual within a stretch of consecutive days in the universe.
* **Windows:** 126 days (base), one every 20 days; the first $M = 116$ days are the fit days, the next $H = 10$ are scored. $\sigma_{\text{pre}}$ is the sd of the stock's daily residual over the 252 days before the window.
* **Filters, on the fit days only:** the jump filter drops a window if any fit day move exceeds $8\,\sigma_{\text{pre}}$; the screen keeps windows whose fitted AR(1) coefficient $\hat\phi$ (on the demeaned fit days) gives a half life $\tau \ln 2$, with $\tau = -1/\ln\hat\phi$, between 1 and 10 days. No detrending.
* **Split:** stocks 80/10/10 with seed 42. Development data: training and validation stocks, windows ending by 2018. The test period: test stocks, windows scored from 2019, opened once.

Window counts on the development data, per variant (real; the sign flip null in brackets):
""")

code(r"""
LAB = {"base": "Base (126 days, H 10, half life < 10, volatility aware)", "closure_scalars": "Closure, phi and gap as extra scalars",
       "n60": "Window 60 days, H 10", "h5": "H 5", "h20": "H 20", "screen_none": "Screen: none",
       "screen_al": "Screen: A&L, tau < 30", "screen_hl5": "Screen: half life < 5", "shape": "Input: shape only",
       "context": "Input: plus context"}
ORDER = list(LAB)
rows = []
for v in ORDER:
    r = STATE["cnn"].get(v) or STATE["tcn"].get(v)
    if r is None:
        rows.append({"variant": LAB[v], "windows": "skipped", "after jump filter": "", "after screen": "", "stocks": ""})
        continue
    c, n = r["counts_real"], r["counts_sign_flip"]
    rows.append({"variant": LAB[v], "windows": f"{c['windows']:,}", "after jump filter": f"{c['pass_jump']:,}",
                 "after screen": f"{c['pass_jump_and_screen']:,} ({n['pass_jump_and_screen']:,})", "stocks": f"{c['stocks']:,}"})
display(pd.DataFrame(rows).set_index("variant"))
""")

md(r"""
## 3. The target and the closure baseline

With $\tilde Y_t$ the spread minus its mean over the fit days and $M$ the last fit day, the **closure target** is how much of the gap closed on average over the next $H$ days, in units of the stock's normal daily volatility:

$$y = \frac{|\tilde Y_M| - \tfrac{1}{H}\sum_{k=1}^{H} |\tilde Y_{M+k}|}{\sigma_{\text{pre}}}.$$

Positive means the spread came back. It measures reversion directly, with no fitted variance (the earlier CRPS target failed its positive control because it mixes reversion with variance fit).

The **closure baseline** is what the plain in-window OU fit predicts for the same quantity: with $\mathbb E[\tilde Y_{M+k}] = \hat\phi^{k}\tilde Y_M$,

$$\hat y_{\text{closure}} = \frac{|\tilde Y_M|}{\sigma_{\text{pre}}}\left(1 - \frac{1}{H}\sum_{k=1}^{H}\hat\phi^{k}\right).$$

It uses two numbers from the fit days: the gap at the end and $\hat\phi$. A network earns its place only if it ranks $y$ better than this.

A synthetic example (an OU spread, not CRSP):
""")

code(r"""
rng = np.random.default_rng(3)
N_, H_ = 126, 10; M_ = N_ - H_
phi_true, s = 0.85, 1.0
x = np.zeros(N_)
for t in range(1, N_):
    x[t] = phi_true * x[t - 1] + s * rng.standard_normal()
x[M_ - 1] = 3.2 * s / np.sqrt(1 - phi_true ** 2)          # a wide gap at the last fit day, for the picture
for t in range(M_, N_):
    x[t] = phi_true * x[t - 1] + s * rng.standard_normal()
Yt = x - x[:M_].mean()
y0, y1 = Yt[:M_ - 1], Yt[1:M_]
phi_hat = float(np.sum(y0 * y1) / np.sum(y0 ** 2))
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(range(M_), Yt[:M_], color="#1f2328", lw=1.2, label="fit days")
ax.plot(range(M_ - 1, N_), Yt[M_ - 1:], color=COLORS["cnn"], lw=1.8, label=f"scored days (H = {H_})")
ax.plot(range(M_ - 1, N_), Yt[M_ - 1] * phi_hat ** np.arange(0, H_ + 1), "--", color=COLORS["closure"], lw=1.5,
        label=f"OU path implied by the fit, phi hat {phi_hat:.2f}")
ax.axhline(0, color="#59636e", lw=0.8)
ax.annotate("gap at the last fit day", (M_ - 1, Yt[M_ - 1]), (M_ - 45, Yt[M_ - 1] * 0.95),
            arrowprops=dict(arrowstyle="->", color="#59636e"), color="#59636e")
ax.set_xlabel("day in the window"); ax.set_ylabel("spread minus fit day mean")
ax.set_title("Synthetic OU window: the target is how far the scored days come back toward 0", loc="left")
ax.legend(frameon=False, loc="lower left")
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. The null: sign flips

Every daily residual move of every stretch gets an independent random sign, and everything (windows, filters, screen, inputs, split, training, baselines, evaluation) is rebuilt from the flipped series. The sizes and the timing of the moves stay, so the volatility, its clustering and the fat tails are kept; any reversion is destroyed, because each move's direction is now a coin flip.

**Why it is needed here:** the target has predictable parts that have nothing to do with reversion. A random walk drifts away from the fit day mean on average (the target is negative on average under the null), and how much depends on the gap and on the shape of the window. A network can learn those mechanics on the null too. So the measure of reversion is **real minus null**, and an edge over the closure baseline counts only if it is larger on real data than on the null.
""")

md(r"""
## 5. The two architectures

* **CNN** (the proof of concept's `Phase3CNN`, adapted only to the inputs): four 1D convolutions (32, 64, 128 and 128 channels; kernels 4, 8, 16 and 8 with dilation 2; batch norm and ReLU), global average pooling, and a head of 64, 32 and 1 units. Its receptive field covers the window, but pooling averages over positions, so it is largely position blind.
* **TCN**, tried as a second architecture so that the result does not rest on one design. The CNN pools over positions; a TCN keeps the order of the days and reads out at the last fit day, where the closure target is decided. It has a 1x1 input convolution to 96 channels, five residual blocks with dilations 1, 2, 4, 8 and 16, each two causal convolutions of kernel 3 with batch norm and ReLU, and the output at the last fit day into the same head. Receptive field $1 + 2(3-1)(1+2+4+8+16) = 125$ days, covering the 116 fit days.
* **Inputs (volatility aware):** the demeaned spread and its daily moves, both divided by $\sigma_{\text{pre}}$, and the market wide residual volatility relative to its level before the window.
* **Training, the same for both:** Huber loss on the target clipped to its training 1st to 99th percentiles and scaled by its training sd; Adam with cosine decay; early stopping on validation loss with patience 3, at most 30 epochs.
""")

code(r"""
import explore_t2 as ex
import cnn2lib as c2
pc = sum(p.numel() for p in c2.make_cnn(3, 0).parameters())
pt = sum(p.numel() for p in ex.make_tcn(3, 0).parameters())
display(pd.DataFrame({"parameters": [f"{pc:,}", f"{pt:,}"], "receptive field (days)": ["covers the window, then pooled", "125 (causal, read at the last fit day)"]},
                     index=["CNN (Phase3CNN)", "TCN"]))
""")

md(r"""
## 6. The exploration (development data only)

Each variant changes one thing from the base. Development data only: 5 fold cross validation grouped by stock (seed 0), training on 4 folds with early stopping on 10% of their stocks, evaluating on the held out fold, with real and null on the same stocks and folds. Numbers are means over the 5 folds; intervals are 90%, mean $\pm t_{0.95,4}\,s/\sqrt 5$. "Minus closure" is the network's rank correlation minus the closure baseline's on the same windows. **The TCN with $H = 5$ was dropped before running, for time** (the CNN with $H = 5$ was the weakest row). "Screen: none" was skipped, also before running.
""")

code(r"""
rows = []
for v in ORDER:
    for a in ("cnn", "tcn"):
        r = STATE[a].get(v)
        if r is None:
            note = "skipped" if v == "screen_none" else ("dropped before running, for time" if (a, v) == ("tcn", "h5") else "not run")
            rows.append({"variant": LAB[v], "model": a.upper(), "real": note})
            continue
        S = r["summary"]
        rows.append({"variant": LAB[v], "model": a.upper(), "real": f"{S['real_cnn']['mean']:+.3f}", "null": f"{S['sign_flip_cnn']['mean']:+.3f}",
                     "minus closure, real": ivs(S["cnn_minus_closure_real"]), "minus closure, null": ivs(S["cnn_minus_closure_null"]),
                     "real minus null": ivs(S["cnn_real_minus_null"]),
                     "closure real / null": f"{S['real_closure']['mean']:+.3f} / {S['sign_flip_closure']['mean']:+.3f}"})
EX = pd.DataFrame(rows).set_index(["variant", "model"]).fillna("")
display(EX)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
vs = [v for v in ORDER if v != "screen_none"]
ypos = {v: len(vs) - 1 - i for i, v in enumerate(vs)}
off = {"cnn": 0.17, "tcn": -0.17}
for a in ("cnn", "tcn"):
    for v in vs:
        r = STATE[a].get(v)
        if r is None:
            axes[0].text(XLIM_DIFF[0] + 0.002, ypos[v] + off[a], "TCN dropped before running", va="center", fontsize=7, color="#59636e")
            continue
        S = r["summary"]
        for ax, keys in ((axes[0], ("cnn_minus_closure_real", "cnn_minus_closure_null")), (axes[1], ("cnn_real_minus_null",))):
            y = ypos[v] + off[a]
            offscale = []
            for k in keys:
                s = S[k]
                filled = k != "cnn_minus_closure_null"
                if XLIM_DIFF[0] <= s["mean"] <= XLIM_DIFF[1]:
                    ax.plot([max(s["lo90"], XLIM_DIFF[0]), min(s["hi90"], XLIM_DIFF[1])], [y, y], color=COLORS[a], lw=1.5, alpha=0.9 if filled else 0.5)
                    ax.plot(s["mean"], y, "o", ms=6, color=COLORS[a] if filled else "white", mec=COLORS[a], mew=1.5)
                else:
                    offscale.append(f"{'null' if k.endswith('null') else 'real'} {s['mean']:+.3f}")
            if offscale:
                ax.text(XLIM_DIFF[0] + 0.002, y, f"{a.upper()} off scale: " + ", ".join(offscale), va="center", ha="left",
                        fontsize=7, color=COLORS[a], bbox=dict(facecolor="white", edgecolor="none", pad=1))
for ax in axes:
    ax.axvline(0, color="#59636e", lw=1); ax.set_xlim(*XLIM_DIFF)
axes[0].set_yticks(list(ypos.values()), [LAB[v] for v in vs])
axes[0].set_title("Minus closure baseline: filled real, hollow null", loc="left")
axes[1].set_title("Real minus null", loc="left")
for ax in axes:
    ax.set_xlabel("difference in rank correlation (90% interval over folds)")
from matplotlib.lines import Line2D
axes[1].legend([Line2D([], [], color=COLORS["cnn"], marker="o"), Line2D([], [], color=COLORS["tcn"], marker="o")], ["CNN", "TCN"],
               frameon=False, loc="lower right")
plt.tight_layout(); plt.show()
""")

md(r"""
**The pick rule**, given together with the TCN instruction, before the remaining rows ran: a row qualifies only if its gap over the closure baseline is larger on real data than on the null (means over folds) **and** its real minus null interval lies above 0. Among qualifying rows, the one with the largest gap over the closure baseline on real data is run once on the test period.
""")

code(r"""
q = []
for a in ("cnn", "tcn"):
    for v, r in STATE[a].items():
        S = r["summary"]
        more = S["cnn_minus_closure_real"]["mean"] > S["cnn_minus_closure_null"]["mean"]
        above = S["cnn_real_minus_null"]["lo90"] > 0
        q.append({"model": a.upper(), "variant": LAB[v], "gap larger on real than null": more, "real minus null above 0": above,
                  "qualifies": more and above, "minus closure, real": round(S["cnn_minus_closure_real"]["mean"], 4)})
Q = pd.DataFrame(q).sort_values("minus closure, real", ascending=False)
display(Q[Q.qualifies])
display(Markdown(f"**{len(Q[Q.qualifies])} of {len(Q)} rows qualify.** The pick, recorded in `EXPLORE.md` before the test run: "
                 f"**{PICK[0].upper()}, {LAB[PICK[1]]}**. Its real minus null lower bound on the development data is "
                 f"{STATE[PICK[0]][PICK[1]]['summary']['cnn_real_minus_null']['lo90']:+.4f}: it qualifies by a hair."))
""")

md(r"""
## 7. The test period

The pick was fixed on the development data before this run. Test stocks, windows scored from 2019; trained on training stocks (windows ending by 2014) with early stopping on validation stocks (2015 to 2018). Intervals: 90%, from 2,000 bootstrap resamples of the test months, real and null drawn with the same months.
""")

code(r"""
M = TEST["metrics"]; Dd = TEST["differences"]
f3 = lambda v: iv(v[0], v[1], v[2])
T = pd.DataFrame({
    "real": [f3(M["real"]["cnn_spearman"]), f3(M["real"]["cnn_partial_trend"]), f3(M["real"]["closure_spearman"]), f3(Dd["cnn minus closure, real"])],
    "null": [f3(M["sign_flip"]["cnn_spearman"]), f3(M["sign_flip"]["cnn_partial_trend"]), f3(M["sign_flip"]["closure_spearman"]), f3(Dd["cnn minus closure, null"])],
    "real minus null": [f3(Dd["cnn real minus null"]), f3(Dd["cnn real minus null, given trend"]), f3(Dd["closure real minus null"]), ""]},
    index=["CNN", "CNN, given trend strength", "closure baseline", "CNN minus closure"])
display(Markdown(f"Test windows: real {TEST['real_counts']['test']['windows']:,} ({TEST['real_counts']['test']['stocks']} stocks), "
                 f"null {TEST['sign_flip_counts']['test']['windows']:,}. Rank correlation with the target:"))
display(T)
V = TEST["verdict"]
cond = pd.DataFrame({"condition": ["1a. beats the closure baseline on real data", "1b. beats the four window features on real data",
                                   "2. real minus null above 0", "3. real minus null above 0, given trend strength"],
                     "interval": [f3(Dd["cnn minus closure, real"]), f3(Dd["cnn minus four features, real"]), f3(Dd["cnn real minus null"]),
                                  f3(Dd["cnn real minus null, given trend"])],
                     "result": ["pass" if V[k] else "fail" for k in ("beats_closure", "beats_four_features", "beats_null", "beats_null_given_trend")]})
display(cond.set_index("condition"))
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.2))
items = [("CNN", "cnn_spearman"), ("CNN, given trend", "cnn_partial_trend"), ("closure baseline", "closure_spearman")]
for i, (lab, k) in enumerate(items):
    for j, (s, col, name) in enumerate((("real", "#1f2328", "real CRSP"), ("sign_flip", "#d9822b", "sign flip null"))):
        v = M[s][k]; y = len(items) - 1 - i + (0.15 if j == 0 else -0.15)
        ax.plot([v[1], v[2]], [y, y], color=col, lw=2)
        ax.plot(v[0], y, "o", ms=7, color=col, mec="white", mew=1.2, label=name if i == 0 else None)
ax.set_yticks(range(len(items)), [l for l, _ in items][::-1])
ax.set_xlabel("rank correlation with the target, test period (90% interval over months)")
ax.set_title("Test period, the pick: real against null", loc="left")
ax.legend(frameon=False, loc="lower right")
plt.tight_layout(); plt.show()
""")

md(r"""
**The pick fails the trend strength condition and does not count.** It beats both baselines and the null, but once trend strength is controlled for, its real minus null interval reaches below 0. The pick was fixed on the development data before this test run. The closure baseline separates real from null more clearly than the CNN does (+0.059 against +0.036), and the CNN's gap over the closure baseline is about twice as large on the null as on real data.
""")

md(r"""
## 8. Three checks on the pick (development data)

Stated before they were run (`CHECKS_T2.md`). The CNN pick was retrained once on the exploration's folds and seeds, saving its predictions and fold 0 models; the TCN got no checks, because its fold models were not saved and it was not retrained.
""")

code(r"""
if CHK is None:
    print("checks.json not found: run python narrative/cnn_crsp/check_t2.py analyse cnn:screen_al")
else:
    row = CHK["rows"][0]; C = CHK["checks_12"][row]["checks"]
    rows = []
    for k in C:
        rows.append({"version": k, "CNN real": f"{C[k]['model']['real']['mean']:+.3f}", "CNN null": f"{C[k]['model']['sign_flip']['mean']:+.3f}",
                     "CNN real minus null": ivs(C[k]["model"]["real_minus_null"]),
                     "closure real": f"{C[k]['closure']['real']['mean']:+.3f}", "closure null": f"{C[k]['closure']['sign_flip']['mean']:+.3f}",
                     "closure real minus null": ivs(C[k]["closure"]["real_minus_null"]),
                     "CNN minus closure, real": ivs(C[k]["model_minus_closure"]["real"]) if "model_minus_closure" in C[k] else "",
                     "CNN minus closure, null": ivs(C[k]["model_minus_closure"]["sign_flip"]) if "model_minus_closure" in C[k] else ""})
    display(pd.DataFrame(rows).set_index("version"))
    display(Markdown(f"Demeaning groups: {CHK['checks_12'][row]['date_grouping']} (median {CHK['checks_12'][row]['median_windows_per_group']:.0f} windows per group)."))
""")

code(r"""
if CHK is not None:
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ks = list(C)
    for i, k in enumerate(ks):
        for j, (who, col) in enumerate((("model", COLORS["cnn"]), ("closure", COLORS["closure"]))):
            s = C[k][who]["real_minus_null"]; y = len(ks) - 1 - i + (0.15 if j == 0 else -0.15)
            ax.plot([s["lo90"], s["hi90"]], [y, y], color=col, lw=2)
            ax.plot(s["mean"], y, "o", ms=7, color=col, mec="white", mew=1.2, label=("CNN pick" if who == "model" else "closure baseline") if i == 0 else None)
    ax.axvline(0, color="#59636e", lw=1)
    ax.set_yticks(range(len(ks)), ks[::-1])
    ax.set_xlabel("real minus null, rank correlation (90% interval over folds)")
    ax.set_title("Checks 1 and 2: does real minus null survive?", loc="left")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.tight_layout(); plt.show()
""")

code(r"""
if CHK is not None:
    P = CHK["attribution"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [2.2, 1]})
    for key, col, lab in ((f"{row}:real", "#1f2328", "trained on real"), (f"{row}:sign_flip", "#d9822b", "trained on the null")):
        lag = np.array(P[key]["by_lag"])[:MAX_LAG_SHOWN]
        a1.plot(np.arange(len(lag)), lag, color=col, lw=1.6, label=f"{lab}: last day {P[key]['last1']:.0%}, last 5 {P[key]['last5']:.0%}")
    a1.set_xlabel("lag (days before the last fit day)"); a1.set_ylabel("share of attribution")
    a1.set_title("Integrated gradients by lag, CNN pick", loc="left"); a1.legend(frameon=False)
    chn = ["spread level", "daily move", "market volatility"]
    w = 0.38
    for j, (key, col) in enumerate(((f"{row}:real", "#1f2328"), (f"{row}:sign_flip", "#d9822b"))):
        a2.bar(np.arange(3) + (j - 0.5) * w, P[key]["by_channel"], width=w, color=col, label="real" if j == 0 else "null")
    a2.set_xticks(range(3), chn); a2.set_title("By input channel", loc="left"); a2.legend(frameon=False)
    plt.tight_layout(); plt.show()
    corr = CHK["profile_correlations"]
    display(Markdown("Correlation of the lag profiles: " + "; ".join(f"{k.replace(row + ':', '')}: {v:.2f}" for k, v in corr.items())))
""")

md(r"""
**What the checks say** (interpretations fixed beforehand in `CHECKS_T2.md`):

1. **Skip day 1.** Measured as asked (from the gap at the last fit day to days $M+2$ to $M+H$) nothing changes, because the day 1 move stays inside the later levels. With the day 1 move left out entirely, real minus null falls by about 40% for the CNN and the closure baseline alike (+0.015 to +0.009) and its interval includes 0. Part of the extra closure on real data happens on the first day, but not all of it. The CNN's gap over the closure baseline does not sit in day 1: it is the same with and without it, and the same on the null.
2. **Demean by date.** Real minus null is unchanged (+0.016 for the CNN, +0.015 for the closure baseline): the extra closure on real data is within dates, not common timing. But the CNN's gap over the closure baseline halves on real and null alike (+0.037 to +0.017): about half of what the CNN adds is ranking dates, which it does as well on the null.
3. **Attribution.** The models trained on real and on null data lean on the same lags (profile correlation 0.96, about 40% of the attribution on the last 5 fit days), with slightly more weight on the spread level at the window's end in the real model. The TCN was skipped: its fold models were not saved.
""")

md(r"""
## 9. Conclusion

* **Plain OU captures a small real reversion from 2019 onward.** On the test period the closure baseline, which needs no training, ranks the 10 day closure better on real residual spreads than on their sign flips (+0.059, interval +0.021 to +0.094). On the development years the same gap is small (+0.013 on the pick's windows).
* **The networks' edge over it comes from the window setup, not from reversion.** On the test period the CNN beats the closure baseline by +0.021 on real data but by +0.044 on the null. On the development data the gap is about the same on real and null in almost every variant, for both architectures. The pick fails the trend strength condition and does not count.
* **Where the edge comes from.** About half of it is ranking dates rather than stocks (it halves when the target is demeaned by date, on real and null alike); none of it sits in the first scored day; and the real and null models read the same parts of the window. What is left looks like the mechanics of a demeaned window under a random walk, which the network learns on any series with these volatility patterns.
* **The CNN and the TCN agree.** The TCN's gap over the closure baseline is smaller than the CNN's in every variant run with both (except the half life under 5 screen, where both are negative and very noisy), and like the CNN's it is about as large on the null as on real data. No TCN row met the pick rule (the A&L screen missed by a hair). Two different designs find the same thing: nothing beyond the plain OU fit that is specific to real data.
""")


def main():
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} exists; it is yours to edit. Use --force to overwrite.")
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
