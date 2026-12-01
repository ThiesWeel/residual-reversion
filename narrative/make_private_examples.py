"""The private evidence notebooks: real CRSP stock examples, one per evidence notebook (Claude).

notebooks/private/ is gitignored: these notebooks show real stocks' residual spreads, which may not be
published (CRSP licence). Each matches the "What is being tested" part of its public notebook, where
the same plots use synthetic, CRSP-like series.
  python narrative/make_private_examples.py [E2 E3 E4 E5 E6]
"""
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "private"

SETUP = """import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "narrative"), str(ROOT / "environment")]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import figstyle, detrend
from residual_reversion.config import OUT_DIR
figstyle.style()
REAL, NULL, THIRD, FOURTH, GREY = figstyle.REAL, figstyle.NULL, figstyle.THIRD, figstyle.FOURTH, figstyle.TEXT2
d18 = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
full = d18.notna().sum()
picks = list(np.random.default_rng(7).choice(full[full > 2500].index, 3, replace=False))
print("stocks (permno):", picks)"""

E2 = """fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
for ax, p in zip(axes, picks):
    x = d18[p].dropna().values
    end = len(x) - 30
    win, ahead = x[end - 59:end + 1], x[end + 1:end + 6]
    f = detrend.window_ou_detrended(win[:, None], ahead[:, None], trend="local")
    Y = np.cumsum(x[end - 59:end + 6])
    t = np.arange(60)
    line = Y[:60].mean() + f["trend"][0] * (t - t.mean())
    dev = Y[:60] - line
    eq = line + dev[-1] + f["level_gap"][0]
    ax.plot(t, Y[:60], color=REAL, label="cumulative residual (real stock)")
    ax.plot(t, eq, color=FOURTH, label="fitted equilibrium (D1 c)")
    ax.fill_between(t, eq - dev.std(), eq + dev.std(), color=FOURTH, alpha=0.15, linewidth=0, label="+/- 1 sd")
    ax.plot(np.arange(59, 65), Y[59:65], color=REAL, linestyle="--", label="actual, 5 days after")
    ax.plot([59, 64], [Y[59], Y[59] + f["pred"][0]], "-o", color=THIRD, label="OU forecast")
    ax.plot([59, 64], [Y[59], Y[59]], "-x", color=NULL, label="random walk forecast")
    ax.set_title(f"permno {p}: phi {f['phi'][0]:.2f}; sq. errors OU {f['err_ou'][0]*1e4:.1f}, RW {f['err_rw'][0]*1e4:.1f} (x1e-4)", fontsize=8, loc="left")
    ax.set_xlabel("day in the window, then 5 days after")
axes[0].set_ylabel("cumulative residual (log return)")
axes[0].legend(fontsize=7)
fig.suptitle("E2, private: real stock windows, the OU fit and the 5 day forecast", x=0.01, ha="left")
fig.tight_layout(); plt.show()"""

E3 = """res = {k: pd.read_pickle(OUT_DIR / f"residuals_daily_k{k}.pkl")["dY"] for k in (6, 50)}
res[18] = d18
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=False)
for ax, p in zip(axes, picks):
    s = d18[p].dropna()
    start, end = s.index[max(0, len(s) - 504)], s.index[-1]
    for k, c in ((6, FOURTH), (18, REAL), (50, THIRD)):
        x = res[k][p].loc[start:end].fillna(0).cumsum()
        ax.plot(x.index, x.values, color=c, label=f"PCA k = {k}")
    ax.set_title(f"permno {p}", loc="left"); ax.set_ylabel("cumulative residual")
axes[0].legend(fontsize=8)
for ax in axes: ax.set_xlabel("date")
fig.suptitle("E3, private: the same real stock under three residualizations", x=0.01, ha="left")
fig.tight_layout(); plt.show()"""

E4 = """fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
for ax, p in zip(axes, picks):
    x = d18[p].dropna().values
    win = x[-160:-100]
    Y = np.cumsum(win); t = np.arange(60)
    fn = detrend.window_ou_detrended(win[:, None], trend="none")
    fl = detrend.window_ou_detrended(win[:, None], trend="local")
    ax.plot(t, Y, color=REAL, label="cumulative residual (real stock)")
    ax.axhline(Y[-1] + fn["level_gap"][0], color=NULL, label=f"no trend (phi {fn['phi'][0]:.2f})")
    ax.plot(t, Y.mean() + fl["trend"][0] * (t - t.mean()), color=FOURTH, label=f"D1 (c) line (phi {fl['phi'][0]:.2f})")
    ax.plot(t, Y[0] + (Y[-1] - Y[0]) * t / 59, color=THIRD, linestyle="--", label="endpoint line (demeaned returns)")
    ax.set_title(f"permno {p}", loc="left", fontsize=9); ax.set_xlabel("day in the window")
axes[0].set_ylabel("cumulative residual"); axes[0].legend(fontsize=7)
fig.suptitle("E4, private: detrending options on real stock windows", x=0.01, ha="left")
fig.tight_layout(); plt.show()"""

E5 = """import envlib
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=False)
for ax, p in zip(axes, picks):
    x = d18[p].dropna()
    e_ou, e_rw, _ = detrend.ou_errors_detrended(x.values[:, None], 60, 5, "local")
    s126, s21 = envlib.skill(e_ou, e_rw, 126, 5)[:, 0], envlib.skill(e_ou, e_rw, 21, 5)[:, 0]
    theta = float(np.nanquantile(s126, 0.9))
    eps = envlib.episodes(s126, s21, np.ones(len(x), bool), theta)
    ax.plot(x.index, s126, color=REAL, label="skill over 126 forecasts")
    ax.axhline(theta, color=FOURTH, linestyle="--", label="threshold (this stock's 90th percentile, illustration)")
    for s, e, f in eps:
        ax.axvspan(x.index[s], x.index[e], color=THIRD, alpha=0.15, linewidth=0)
    ax.set_title(f"permno {p}: {len(eps)} episodes", loc="left", fontsize=9); ax.set_ylabel("OU skill")
axes[0].legend(fontsize=7)
fig.suptitle("E5, private: OU skill and episodes on real stocks", x=0.01, ha="left")
fig.tight_layout(); plt.show()"""

E6 = """fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
for ax, p in zip(axes, picks):
    x = d18[p].dropna()
    e_ou, e_rw, _ = detrend.ou_errors_detrended(x.values[:, None], 60, 5, "local")
    import envlib
    fwd = envlib.skill(e_ou, e_rw, 21, 5)[:, 0]
    y = pd.Series(fwd, x.index).shift(-26)
    vol = x.rolling(21).std()
    z = (vol - vol.rolling(126).mean()) / vol.rolling(126).std()
    m = y.notna() & z.notna()
    ax.plot(z[m].iloc[::21], y[m].iloc[::21], "o", color=REAL, markersize=3)
    ax.set_title(f"permno {p}", loc="left", fontsize=9); ax.set_xlabel("residual volatility, z score")
axes[0].set_ylabel("OU skill over the next 21 forecasts")
fig.suptitle("E6, private: one condition against future OU skill, monthly, for real stocks", x=0.01, ha="left")
fig.tight_layout(); plt.show()"""

BODIES = {"E2": E2, "E3": E3, "E4": E4, "E5": E5, "E6": E6}
CAPTIONS = {
    "E2": "*Three real 60 day windows (D1 c fit): the OU forecast (green) and the random walk forecast (orange) for the 5 days after; the title gives each forecast's squared error.*",
    "E3": "*The last two years of each stock's cumulative residual under k = 6, 18 and 50 factors; flat stretches are days the stock was outside the universe.*",
    "E4": "*One real window per stock: the level the fit reverts to without detrending (orange), the D1 (c) line (purple) and the endpoint line (green); phi changes with the choice.*",
    "E5": "*OU skill over the last 126 forecasts; shaded: episodes above this stock's own 90th percentile (an illustration, not the study's threshold).*",
    "E6": "*Monthly points: residual volatility (z score against its 126 day history) against OU skill over the next 21 forecasts.*",
}


def build(nb_id: str) -> Path:
    head = (f"# Private examples for {nb_id} (real CRSP stocks; not for publication)\n\n*Written by Claude. Gitignored "
            "(`notebooks/private/`). The public notebook shows the same plots on synthetic, CRSP-like series.*")
    cells = [nbformat.v4.new_markdown_cell(head), nbformat.v4.new_code_cell(SETUP), nbformat.v4.new_code_cell(BODIES[nb_id]), nbformat.v4.new_markdown_cell(CAPTIONS[nb_id])]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.mkdir(parents=True, exist_ok=True)
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT)}})
    path = OUT / f"evidence_examples_{nb_id}.ipynb"
    nbformat.write(nb, path)
    imgs = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    print(f"{path.name}: {imgs} image(s)", flush=True)
    return path


if __name__ == "__main__":
    for i in sys.argv[1:] or list(BODIES):
        build(i)
