"""Three ways to fit an OU model on day t, with a common interface for plotting and scoring.

plain      AR(1) on the residual index Y over the last W days (the v0 pipeline).
al         Avellaneda-Lee style: regress the stock's excess returns on PCA factor
           returns over the W-day window (with intercept), cumulate the regression
           residuals from 0 inside the window (so X ends at 0), fit AR(1) on X.
           Future residuals use the frozen intercept and betas.
detrended  Remove an OLS line from Y over the window, fit AR(1) on the deviation,
           forecast = extrapolated line + OU deviation.

Each fit is frozen at t and scored on the next h days with one-step-ahead
Gaussian log scores against a driftless random walk on the same series.
plain and detrended live on Y and share the same random walk; al lives on its own
residual series X, so its random walk is a different benchmark.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LOG2PI = np.log(2 * np.pi)
VARIANTS = ("plain", "al", "detrended")
LABELS = {"plain": "plain AR(1)", "al": "Avellaneda-Lee", "detrended": "detrended"}


@dataclass
class Context:
    """Arrays shared by all fits: residual index Y, excess returns x, dates."""
    Y: np.ndarray
    x: np.ndarray
    dates: pd.DatetimeIndex
    tickers: list
    pca_window: int = 252
    k: int = 6
    _pca_cache: dict = field(default_factory=dict)

    @classmethod
    def from_residuals(cls, res, cfg):
        return cls(Y=res.Y.values, x=res.excess.values, dates=res.Y.index,
                   tickers=list(res.Y.columns), pca_window=cfg.pca_window, k=cfg.k)

    def pca_at(self, t):
        """Eigenvectors, means and stds of the correlation matrix on days t-L+1..t (known at end of day t)."""
        if t not in self._pca_cache:
            X = self.x[t - self.pca_window + 1:t + 1]
            m, s = X.mean(0), np.maximum(X.std(0), 1e-12)
            Z = (X - m) / s
            lam, vec = np.linalg.eigh(Z.T @ Z / len(Z))
            self._pca_cache[t] = (vec[:, ::-1][:, :self.k], m, s)
        return self._pca_cache[t]


@dataclass
class Fit:
    variant: str
    t: int
    W: int
    h: int
    dates_win: pd.DatetimeIndex
    dates_fut: pd.DatetimeIndex
    level_win: np.ndarray      # series the OU is fitted to (plotting space)
    level_fut: np.ndarray      # realised continuation in the same space
    centre_win: np.ndarray     # OU long-run mean over the window (a line for detrended)
    centre_fut: np.ndarray     # its continuation over the future
    sigma_eq: float
    path_mean: np.ndarray      # OU multi-step mean from t
    path_sd: np.ndarray
    rw_sd: np.ndarray
    pred_ou: np.ndarray        # one-step forecasts
    pred_rw: np.ndarray
    step_score: np.ndarray     # per-step log score OU minus RW
    a: float
    b: float
    sig2: float
    sig2_rw: float

    @property
    def valid(self):
        return 0 < self.b < 1

    @property
    def half_life(self):
        return np.log(2) / -np.log(self.b) if self.valid else np.inf

    @property
    def J(self):
        return float(self.step_score.sum()) if self.valid else 0.0


def _ar1(v):
    x, y = v[:-1], v[1:]
    xm, ym = x.mean(), y.mean()
    b = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    a = ym - b * xm
    e = y - a - b * x
    return a, b, (e ** 2).sum() / (len(e) - 2)


def _ll(x, mu, s2):
    return -0.5 * (LOG2PI + np.log(s2) + (x - mu) ** 2 / s2)


def fit(ctx: Context, i: int, t: int, W: int, h: int, variant: str) -> Fit:
    """Fit `variant` for stock i on the window ending at t; score it on t+1..t+h."""
    win = np.arange(t - W + 1, t + 1)
    fut = np.arange(t + 1, t + h + 1)
    j = np.arange(1, h + 1)

    if variant in ("plain", "detrended"):
        L_win, L_fut = ctx.Y[win, i], ctx.Y[fut, i]
        tau = np.arange(W + h) - (W - 1)          # 0 at day t
        if variant == "plain":
            line = np.zeros(W + h)
        else:
            tw = tau[:W]
            g = ((tw - tw.mean()) * (L_win - L_win.mean())).sum() / ((tw - tw.mean()) ** 2).sum()
            line = L_win.mean() + g * (tau - tw.mean())
        dev_win = L_win - line[:W]
    elif variant == "al":
        V, m, s = ctx.pca_at(t)
        F = ((ctx.x[np.r_[win, fut]] - m) / s) @ V            # factor returns, frozen loadings
        A = np.c_[np.ones(W), F[:W]]
        coef, *_ = np.linalg.lstsq(A, ctx.x[win, i], rcond=None)
        eps = ctx.x[np.r_[win, fut], i] - np.c_[np.ones(W + h), F] @ coef
        X = np.cumsum(eps)
        L_win, L_fut = X[:W], X[W:]
        line = np.zeros(W + h)
        dev_win = L_win
    else:
        raise ValueError(variant)

    a, b, sig2 = _ar1(dev_win)
    sig2_rw = (np.diff(L_win) ** 2).mean()
    ok = 0 < b < 1
    mu = a / (1 - b) if ok else dev_win[-1]
    sigma_eq = np.sqrt(sig2 / (1 - b ** 2)) if ok else np.nan

    # one-step forecasts on the realised path, parameters frozen at t
    prev = np.r_[L_win[-1], L_fut[:-1]]
    prev_dev = prev - line[W - 1:W + h - 1]
    pred_ou = line[W:] + a + b * prev_dev if ok else prev
    step = _ll(L_fut, pred_ou, sig2) - _ll(L_fut, prev, sig2_rw) if ok else np.zeros(h)

    # multi-step mean path from t
    if ok:
        path_mean = line[W:] + mu + b ** j * (dev_win[-1] - mu)
        path_sd = np.sqrt(sig2 * (1 - b ** (2 * j)) / (1 - b ** 2))
    else:
        path_mean, path_sd = np.full(h, L_win[-1]), np.sqrt(sig2_rw * j)

    return Fit(variant=variant, t=t, W=W, h=h, dates_win=ctx.dates[win], dates_fut=ctx.dates[fut],
               level_win=L_win, level_fut=L_fut, centre_win=line[:W] + mu, centre_fut=line[W:] + mu,
               sigma_eq=sigma_eq, path_mean=path_mean, path_sd=path_sd, rw_sd=np.sqrt(sig2_rw * j),
               pred_ou=pred_ou, pred_rw=prev, step_score=step, a=a, b=b, sig2=sig2, sig2_rw=sig2_rw)


def valid_range(ctx: Context, i: int, W: int, h: int):
    """Positions t where stock i has a full window and future (and PCA history for al)."""
    ok = np.isfinite(ctx.Y[:, i])
    first = max(np.argmax(ok) + W - 1, ctx.pca_window + W)
    return np.arange(first, len(ctx.dates) - h)


def sample_performance(ctx: Context, n: int, Ws, hs, seed: int = 0) -> pd.DataFrame:
    """Score every variant on the same n random (stock, date) draws."""
    rng = np.random.default_rng(seed)
    W_max, h_max = max(Ws), max(hs)
    rows = []
    for _ in range(n):
        i = int(rng.integers(len(ctx.tickers)))
        t = int(rng.choice(valid_range(ctx, i, W_max, h_max)))
        for W in Ws:
            for h in hs:
                for v in VARIANTS:
                    f = fit(ctx, i, t, W, h, v)
                    rows.append({"ticker": ctx.tickers[i], "date": ctx.dates[t], "W": W, "h": h,
                                 "variant": v, "valid": f.valid, "b": f.b, "half_life": f.half_life,
                                 "J_per_day": f.J / h})
    return pd.DataFrame(rows)


def summarize(perf: pd.DataFrame) -> pd.DataFrame:
    v = perf[perf["valid"]].assign(hl_gt_W=lambda d: d["half_life"] > d["W"])
    g = v.groupby(["variant", "W", "h"])
    out = pd.DataFrame({
        "mean J/day": g["J_per_day"].mean(),
        "median J/day": g["J_per_day"].median(),
        "P(OU wins)": g["J_per_day"].apply(lambda s: (s > 0).mean()),
        "median half-life (days)": g["half_life"].median(),
        "half-life > W": g["hl_gt_W"].mean(),
    })
    out["no-OU share"] = 1 - perf.groupby(["variant", "W", "h"])["valid"].mean()
    return out.rename(index=LABELS, level=0)
