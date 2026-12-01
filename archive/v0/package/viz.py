"""Plots for inspecting what an OU fit does on one window, and how fits behave over time."""
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from .plotting import INK, INK2, MUTED, AXIS, SERIES, zero_line
from .variants import LABELS, VARIANTS, fit, valid_range

VCOL = dict(zip(VARIANTS, SERIES))
RW_COL = MUTED


def _dates(ax, n=4):
    loc = mdates.AutoDateLocator(maxticks=n)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def shared_legend(fig, ax, ncol=6):
    """One legend for a grid of fit panels, below the figure."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=8, bbox_to_anchor=(0.5, -0.03))


def plot_fit(f, ax, ax_score=None, title=True, legend=False):
    """Window, OU long-run mean with a 2 sigma_eq band, OU forecast cone vs RW cone, realised path."""
    c = VCOL[f.variant]
    d_all = f.dates_win.append(f.dates_fut)
    t_date = f.dates_win[-1]
    ax.plot(f.dates_win, f.level_win, color=INK2, lw=1.2, label="window (fitted)")
    ax.plot(np.r_[t_date, f.dates_fut], np.r_[f.level_win[-1], f.level_fut], color=INK, lw=1.8, label="realised")
    if f.valid:
        cen = np.r_[f.centre_win, f.centre_fut]
        ax.plot(d_all, cen, color=c, lw=1, ls="--", label="OU long-run mean")
        ax.fill_between(d_all, cen - 2 * f.sigma_eq, cen + 2 * f.sigma_eq, color=c, alpha=0.08, lw=0,
                        label="OU stationary band (2 sd)")
    x_f = np.r_[t_date, f.dates_fut]
    m = np.r_[f.level_win[-1], f.path_mean]
    sd = np.r_[0, f.path_sd]
    ax.plot(x_f, m, color=c, lw=2, label="OU forecast from t")
    ax.fill_between(x_f, m - 2 * sd, m + 2 * sd, color=c, alpha=0.18, lw=0)
    rw = np.r_[0, f.rw_sd]
    ax.plot(x_f, f.level_win[-1] + 2 * rw, color=RW_COL, lw=1, ls=":", label="RW 2 sd cone")
    ax.plot(x_f, f.level_win[-1] - 2 * rw, color=RW_COL, lw=1, ls=":")
    ax.axvline(t_date, color=AXIS, lw=1)
    if title:
        hl = f"{f.half_life:.0f}d" if f.valid else "none"
        ax.set_title(f"{LABELS[f.variant]}  |  b = {f.b:.3f}, half-life {hl}, J/day = {f.J / f.h:+.3f}",
                     fontsize=10)
    if legend:
        ax.legend(fontsize=7, loc="best")
    _dates(ax)
    if ax_score is not None:
        cum = np.r_[0, np.cumsum(f.step_score)]
        ax_score.plot(x_f, cum, color=c, lw=2, marker="o", ms=3)
        zero_line(ax_score)
        ax_score.set_ylabel("cumulative\nOU - RW log score", fontsize=8)
        _dates(ax_score)


def fits_over_time(ctx, i, W, h, variants=VARIANTS, step=1):
    """Fit each variant at every valid t for stock i; one row per (t, variant)."""
    rows = []
    for t in valid_range(ctx, i, W, h)[::step]:
        for v in variants:
            f = fit(ctx, i, t, W, h, v)
            rows.append({"date": ctx.dates[t], "variant": v, "b": f.b, "valid": f.valid,
                         "half_life": f.half_life, "J_per_day": f.J / h})
    return pd.DataFrame(rows)


def plot_timeline(ctx, i, tl, W, h, smooth=126):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1, 1]})
    y = pd.Series(ctx.Y[:, i], ctx.dates).dropna()
    axes[0].plot(y.index, y, color=INK, lw=1.2)
    axes[0].set_title(f"{ctx.tickers[i]}: residual index Y", fontsize=10)
    for v, g in tl.groupby("variant", sort=False):
        g = g.set_index("date")
        hl = g["half_life"].where(g["valid"]).clip(upper=10 * W)
        axes[1].plot(hl.index, hl.rolling(21, min_periods=5).median(), color=VCOL[v], lw=1.4, label=LABELS[v])
        axes[2].plot(g.index, g["J_per_day"].rolling(smooth, min_periods=20).mean(), color=VCOL[v], lw=1.4,
                     label=LABELS[v])
    axes[1].set_yscale("log"); axes[1].axhline(W, color=AXIS, lw=1, ls="--")
    axes[1].text(y.index[0], W * 1.1, f" W = {W}", color=INK2, fontsize=8)
    axes[1].set_title(f"fitted half-life in days (21-day rolling median, W = {W})", fontsize=10)
    axes[1].legend(fontsize=8, loc="upper right")
    zero_line(axes[2])
    axes[2].set_title(f"OU minus RW, J per day ({smooth}-day rolling mean, h = {h}); above 0 = OU better",
                      fontsize=10)
    plt.tight_layout()
    return fig
