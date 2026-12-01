"""Example and definition figures of the evidence notebooks: the objects being tested (Claude).

Public data only: your PoC's Fama-French portfolios (Ken French's library, public), your Yahoo pair
prices, and synthetic series. Per stock CRSP series never appear here; the CRSP notebooks show
synthetic residuals built to match the aggregate CRSP statistics in results/narrative/crsp_residual_stats.csv,
labelled as synthetic, and the real CRSP examples live in notebooks/private/.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import figstyle
from evidence_figs import FOURTH, GREY, NAR, NULL, REAL, THIRD, _plt, save

ROOT = Path(__file__).resolve().parents[1]


# ── shared pieces ─────────────────────────────────────────────────────────────

def crsp_like(n: int = 600, seed: int = 0) -> np.ndarray:
    """Synthetic daily residuals with the median CRSP residual's sd, heavy tails and lag one autocorrelation."""
    st = pd.read_csv(NAR / "crsp_residual_stats.csv").set_index("stat")
    sd, ac = st.loc["daily_sd", "q50"], st.loc["lag1_autocorr", "q50"]
    rng = np.random.default_rng(seed)
    e = rng.standard_t(5, n + 1) / np.sqrt(5 / 3)                 # t(5), unit variance
    vol = np.exp(np.convolve(rng.standard_normal(n + 60) * 0.15, np.ones(60) / np.sqrt(60), "valid")[:n + 1])
    x = (e * vol)[1:] + ac * (e * vol)[:-1]                       # MA(1) gives the lag one autocorrelation
    return x / x.std() * sd


def _band(ax, x, center, sd, color, label):
    ax.fill_between(x, center - sd, center + sd, color=color, alpha=0.15, linewidth=0, label=label)


def ff_series(i: int = 0):
    import poc_lib as pl
    for j, (tk, X) in enumerate(pl.ff_portfolio_series()):
        if j == i:
            return tk, X
    raise IndexError(i)


# ── E1: the PoC window, the label, the gain after the window ──────────────────

def e1_examples():
    """Three real Fama-French portfolio windows (high, middle, low label) and the 21 days after each."""
    import poc_lib as pl
    tk, X = ff_series(0)
    v = X.values
    starts, Wm = pl.windows_of(v, 126, 5, H=21)
    d = pl.diagnostics(Wm[:, :126])
    order = np.argsort(d["label"])
    picks = [order[-1], order[len(order) // 2], order[0]]
    cnn = pl.cnn_scores(Wm[picks, :126])
    plt = _plt()
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.5), gridspec_kw={"width_ratios": [1.6, 1]})
    for row, i, score, name in zip(axes, picks, cnn, ("highest label", "middle label", "lowest label")):
        w = Wm[i]
        k = np.arange(147)
        line = d["c"][i] + d["slope"][i] * (k - 62.5) + d["zbar"][i]
        sd = (w[:126] - line[:126]).std()
        phi = d["phi"][i]
        ou = line[126:] + phi * (w[125:-1] - line[125:-1])
        rw = w[125:-1] + d["slope"][i]
        e_ou = np.abs(w[126:] - ou).mean()
        e_rw = np.abs(w[126:] - rw).mean()
        for ax, lo in ((row[0], 0), (row[1], 106)):
            ax.plot(k[lo:126], w[lo:126], color=REAL, label="log index (real), the window")
            ax.plot(k[lo:], line[lo:], color=FOURTH, linewidth=1.5, label="fitted equilibrium (local trend line)")
            _band(ax, k[lo:], line[lo:], sd, FOURTH, "equilibrium +/- 1 sd")
            ax.plot(k[125:], w[125:], color=REAL, linestyle="--", label="after the window (actual)")
            ax.axvline(125.5, color=GREY, linestyle=":", linewidth=1)
        z = row[1]
        z.plot(k[126:], ou, "o", color=THIRD, markersize=4, label="OU one step forecast")
        z.plot(k[126:], rw, "x", color=NULL, markersize=5, label="random walk forecast")
        for kk, a, o, r in zip(k[126:], w[126:], ou, rw):
            z.plot([kk, kk], [a, o], color=THIRD, linewidth=1)
            z.plot([kk + 0.25, kk + 0.25], [a, r], color=NULL, linewidth=1)
        row[0].set_title(f"{name}: label {d['label'][i]:.3f}, CNN score {score:.3f}, phi {phi:.2f}", loc="left", fontsize=9)
        z.set_title(f"after the window: mean abs error OU {e_ou * 1e3:.1f}, RW {e_rw * 1e3:.1f} (x 1e-3); "
                    f"gain {(e_rw - e_ou) / e_rw:+.3f}", loc="left", fontsize=8)
        row[0].set_ylabel("log index")
    axes[-1][0].set_xlabel("trading day (window: 0 to 125)")
    axes[-1][1].set_xlabel("trading day (zoom: 106 to 146; after the window from 126)")
    axes[0][0].legend(fontsize=7, loc="best")
    axes[0][1].legend(fontsize=7, loc="best")
    fig.suptitle(f"What is being tested: three real windows of one Fama-French portfolio ({tk.split('__')[-1]}); "
                 "vertical segments are the forecast errors", x=0.01, ha="left", fontsize=11)
    return save(fig, "E1_examples")


def e1_nulls():
    tk, X = ff_series(0)
    from poc_beyond_window import flipped
    from poc_drift_null import drift_preserving
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(X.index, X.values, color=REAL, label="real log index")
    ax.plot(X.index, flipped(X, 1).values, color=NULL, label="sign flip null: every daily move gets a random sign")
    ax.plot(X.index, drift_preserving(X, 1).values, color=NULL, linestyle="--",
            label="drift preserving null: the local drift is kept, the rest flipped")
    ax.set_ylabel("log index")
    ax.set_xlabel("date")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("One real portfolio and its two null versions: same daily move sizes and timing, no reversion", loc="left")
    return save(fig, "E1_nulls")


# ── E2: a CRSP-like residual, the OU fit and the forecast ─────────────────────

def e2_examples():
    """Synthetic residuals matched to CRSP: two 60 day windows, the detrended OU fit and the 5 day forecast."""
    import detrend
    x = crsp_like(400, seed=3)
    Y = np.cumsum(x)
    calm = [e for e in range(70, 390, 5) if np.abs(x[e - 59:e + 6]).max() < 4 * x.std()]   # typical windows, no extreme shock
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=False)
    for ax, end in zip(axes, (calm[len(calm) // 4], calm[3 * len(calm) // 4])):
        win = x[end - 59:end + 1][:, None]
        f = detrend.window_ou_detrended(win, x[end + 1:end + 6][:, None], trend="local")
        Yw = np.cumsum(win[:, 0])
        off = Y[end - 59] - Yw[0]
        t = np.arange(60)
        gamma, phi = f["trend"][0], f["phi"][0]
        line = Yw.mean() + gamma * (t - t.mean())
        dev = Yw - line
        eq = line + (dev[-1] + f["level_gap"][0]) - 0                     # line plus the fitted mean of the deviation
        sd = dev.std()
        ax.plot(t, Yw + off, color=REAL, label="cumulative residual Y (synthetic, CRSP-like)")
        ax.plot(t, eq + off, color=FOURTH, label="fitted equilibrium (D1 c)")
        _band(ax, t, eq + off, sd, FOURTH, "+/- 1 sd")
        L_end = Yw[-1] + f["level_gap"][0]
        after = Y[end:end + 6]
        ax.plot(np.arange(59, 65), after, color=REAL, linestyle="--", label="actual, 5 days after")
        ax.plot([59, 64], [Y[end], Y[end] + f["pred"][0]], color=THIRD, marker="o", label="OU forecast of the 5 day move")
        ax.plot([59, 64], [Y[end], Y[end]], color=NULL, marker="x", label="random walk forecast (no move)")
        ax.set_title(f"window ending day {end}: phi {phi:.2f}, squared errors OU {f['err_ou'][0] * 1e4:.1f}, "
                     f"RW {f['err_rw'][0] * 1e4:.1f} (x 1e-4)", loc="left", fontsize=9)
        ax.set_xlabel("day in the window (0 to 59), then 5 days after")
    axes[0].set_ylabel("cumulative residual (log return)")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("What is being tested: a 60 day window, its OU fit, and the forecast of the next 5 days (synthetic, CRSP-like)",
                 x=0.01, ha="left", fontsize=10)
    return save(fig, "E2_examples")


def e2_nulls():
    import ou_null_diagnosis as q6
    x = crsp_like(500, seed=4)[:, None]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(np.cumsum(x), color=REAL, label="cumulative residual (synthetic, CRSP-like)")
    ax.plot(np.cumsum(x * np.where(np.random.default_rng(1).random(x.shape) < 0.5, -1, 1)), color=NULL,
            label="sign flip: each day a random sign")
    ax.plot(np.cumsum(q6.block_flip(x, 5, 2)), color=NULL, linestyle="--", label="block sign flip: one sign per 5 days")
    ax.plot(np.cumsum(q6.block_flip(x, 21, 3)), color=NULL, linestyle=":", label="block sign flip: one sign per 21 days")
    ax.set_xlabel("trading day")
    ax.set_ylabel("cumulative residual (log return)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("A residual and its nulls: the same daily sizes and timing, reversion removed beyond the block", loc="left")
    return save(fig, "E2_nulls")


# ── E3: one stock, several residualizations ───────────────────────────────────

def e3_examples():
    """A synthetic market with known residuals: one stock's spread under PCA with k = 2, 13 (true), 40."""
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.synthetic import simulate_market
    m = simulate_market(T=800, N=150, n_industries=10, n_style=2, ou_share=0.3, loading_drift=0.01, seed=5)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    j = 7
    ax.plot(np.cumsum(np.r_[np.zeros(252), m.idio.values[252:, j]]), color=GREY, linewidth=2.5, label="true residual (known here)")
    for k, c in ((2, FOURTH), (13, REAL), (40, THIRD)):
        dY = two_stage_residuals(m.panel, k)[0].values[:, j]
        ax.plot(np.cumsum(np.nan_to_num(dY)), color=c, label=f"estimated, PCA k = {k}")
    ax.set_xlim(252, 800)
    ax.set_xlabel("trading day")
    ax.set_ylabel("cumulative residual (log return)")
    ax.legend(fontsize=8)
    ax.set_title("The same stock, three residualizations: three different spreads (synthetic market, 13 true factors)", loc="left")
    return save(fig, "E3_examples")


# ── E4: the detrending options ────────────────────────────────────────────────

def e4_examples():
    import detrend
    x = crsp_like(200, seed=6)
    win = x[100:160]
    Y = np.cumsum(win)
    t = np.arange(60)
    fits = {k: detrend.window_ou_detrended(win[:, None], x[160:165][:, None], trend=k, carry=False) for k in ("none", "local")}
    gamma = fits["local"]["trend"][0]
    ls_line = Y.mean() + gamma * (t - t.mean())
    chord = Y[0] + (Y[-1] - Y[0]) * t / 59
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.plot(t, Y, color=REAL, label="cumulative residual (synthetic, CRSP-like)")
    ax.axhline(Y[-1] + fits["none"]["level_gap"][0], color=NULL, label=f"no detrending: a flat mean (phi {fits['none']['phi'][0]:.2f})")
    ax.plot(t, ls_line, color=FOURTH, label=f"D1 (c): least squares line (phi {fits['local']['phi'][0]:.2f})")
    ax.plot(t, chord, color=THIRD, linestyle="--", label="demeaned returns: the line through the endpoints")
    ax.set_xlabel("day in the window")
    ax.set_ylabel("cumulative residual")
    ax.legend(fontsize=7)
    ax.set_title("three ways to remove a trend", loc="left", fontsize=10)
    ax = axes[1]
    for carry, c, name in ((False, FOURTH, "D2 (a): revert to the line's level at the window end"),
                           (True, THIRD, "D2 (b): carry the line forward")):
        f = detrend.window_ou_detrended(win[:, None], x[160:165][:, None], trend="local", carry=carry)
        ax.plot([0, 5], [Y[-1], Y[-1] + f["pred"][0]], "-o", color=c, label=name)
    ax.plot(np.arange(6), np.r_[Y[-1], Y[-1] + np.cumsum(x[160:165])], color=REAL, linestyle="--", label="actual")
    ax.plot([0, 5], [Y[-1], Y[-1]], "-x", color=NULL, label="random walk")
    ax.set_xlabel("days after the window")
    ax.set_ylabel("cumulative residual")
    ax.legend(fontsize=7)
    ax.set_title("two ways to forecast with a trend", loc="left", fontsize=10)
    fig.suptitle("Detrending choices on one window (synthetic, CRSP-like)", x=0.01, ha="left", fontsize=11)
    return save(fig, "E4_examples")


# ── E5: an episode ────────────────────────────────────────────────────────────

def e5_examples():
    """Synthetic: daily OU skill S over 126 and 21 forecasts, the threshold, one episode and its failure."""
    import sys
    sys.path.insert(0, str(ROOT / "environment"))
    import detrend
    import envlib
    x = crsp_like(1200, seed=8)[:, None]
    e_ou, e_rw, _ = detrend.ou_errors_detrended(x, 60, 5, "local")
    s126, s21 = envlib.skill(e_ou, e_rw, 126, 5)[:, 0], envlib.skill(e_ou, e_rw, 21, 5)[:, 0]
    theta = float(np.nanquantile(s126, 0.9))
    eps = envlib.episodes(s126, s21, np.ones(len(x), bool), theta)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(s126, color=REAL, label="skill over the last 126 forecasts")
    ax.plot(s21, color=REAL, alpha=0.4, linewidth=1, label="skill over the last 21 forecasts")
    ax.axhline(theta, color=FOURTH, linestyle="--", label="threshold: its 90th percentile (an episode starts above it)")
    ax.axhline(envlib.FAIL_AT, color=NULL, linestyle=":", label="failure: 21 forecast skill below -0.25")
    for s, e, failed in eps[:6]:
        ax.axvspan(s, e, color=THIRD, alpha=0.15, linewidth=0)
    ax.set_xlabel("trading day")
    ax.set_ylabel("OU skill 1 - sum e_OU / sum e_RW")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Episodes (shaded) on a synthetic CRSP-like residual: start above the threshold, end at failure", loc="left")
    return save(fig, "E5_examples")


# ── E6: what heterogeneity would look like ────────────────────────────────────

def e6_examples():
    rng = np.random.default_rng(2)
    c = rng.standard_normal(600)
    g = np.repeat([0, 1], 300)
    y = np.where(g == 0, 0.15, -0.15) * c + rng.standard_normal(600) * 0.5
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for gi, col, name in ((0, REAL, "group A: skill rises with the condition"), (1, FOURTH, "group B: skill falls with it")):
        m = g == gi
        ax.plot(c[m], y[m], "o", color=col, markersize=3, alpha=0.5, label=name)
        b = np.polyfit(c[m], y[m], 1)
        xs = np.linspace(-3, 3, 10)
        ax.plot(xs, np.polyval(b, xs), color=col, linewidth=2)
    b = np.polyfit(c, y, 1)
    ax.plot(xs, np.polyval(b, xs), color=GREY, linestyle="--", linewidth=2, label="pooled: the slopes cancel")
    ax.set_xlabel("a condition (z score)")
    ax.set_ylabel("OU skill after the window (illustration)")
    ax.legend(fontsize=8)
    ax.set_title("What heterogeneity would look like: opposite relations that cancel when pooled (illustration)", loc="left")
    return save(fig, "E6_examples")


# ── E7: a Yahoo pair and the layer's target ───────────────────────────────────

def e7_examples():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import duckdb
    import pairs_reversal_check as prc
    con = duckdb.connect(str(prc.DB), read_only=True)
    df = con.execute("SELECT Date, Close_KO, Close_PEP FROM pp_cointegrated_KO_PEP_2006_2024 ORDER BY Date").fetchdf()
    con.close()
    df = df.set_index(pd.to_datetime(df.Date))
    la, lb = df.Close_KO, df.Close_PEP
    beta = prc.rolling_ols_beta(la, lb)
    spread = la - beta * lb
    sr = spread.diff()
    beta_term = -(beta - beta.shift(1)) * lb
    sl = slice("2015-01-01", "2016-12-31")
    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(spread[sl].index, spread[sl], color=REAL, label="spread log KO - beta_t log PEP")
    axes[0].set_ylabel("spread (log)")
    axes[0].legend(fontsize=8)
    axes[1].plot(sr[sl].index, sr[sl].rolling(5).mean(), color=REAL, label="the layer's target: daily spread change (5 day mean)")
    axes[1].plot(beta_term[sl].index, beta_term[sl].rolling(5).mean(), color=FOURTH, label="of which: the hedge ratio's daily change x log PEP")
    axes[1].set_ylabel("daily change (log)")
    axes[1].set_xlabel("date")
    axes[1].legend(fontsize=8)
    fig.suptitle("What the pairs layer predicted (KO/PEP, Yahoo prices): mostly the rolling hedge ratio's drift",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E7_examples")
