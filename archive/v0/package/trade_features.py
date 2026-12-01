"""Features at the entry day of each A&L trade. Everything uses data up to and including t.

S1  the deviation and the window it sits in
S2  how the deviation developed over the last days (temporal shape)
S5  market state
S3  the stock's own price, range and volume behaviour (ablation)
S4  the stock against the factors (ablation)

Features that depend on the trade direction are multiplied by `side` (+1 = buy the
residual, -1 = sell it), so that positive always means "moving in the trade's favour".
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .features import window_features
from .trades import daily_fits

GROUPS = {
    "S1": ["abs_s", "side", "rev_mom3", "hl_over_W", "hurst", "vr_2", "vr_5", "vr_10", "skew", "exkurt",
           "zero_cross_rate", "acf1_inc", "vol_ratio_20", "vol_ratio_slope10"],
    "S2": ["build_len", "s_slope5", "s_slope10", "jump_share10", "db20", "dhl20", "s_peak10"],
    "S5": ["vix", "vix_chg20", "disp5", "evr_k", "lam1_share"],
    "S3": ["overnight_share10", "range5", "range_rel", "vol5", "vol20", "vol_ratio_5_20", "mom21", "mom252", "abvol"],
    "S4": ["r2_factor", "r2_chg60", "idio_share60", "idio_chg60"],
}
SIDED = ["rev_mom3", "s_slope5", "s_slope10"]


def _rolling_slope(s: pd.Series, n: int) -> pd.Series:
    x = pd.Series(np.arange(len(s), dtype=float), s.index)
    return s.rolling(n).cov(x) / x.rolling(n).var()


def _hurst(Y: np.ndarray, W: int, lags=(2, 4, 8, 16)) -> np.ndarray:
    T = len(Y)
    out = np.full(T, np.nan)
    if T < W:
        return out
    win = sliding_window_view(Y, W)
    ok = np.isfinite(win).all(1)
    w = win[ok]
    logsd = np.stack([np.log(np.maximum((w[:, L:] - w[:, :-L]).std(1), 1e-12)) for L in lags], 1)
    ll = np.log(np.asarray(lags, float))
    ll = ll - ll.mean()
    out[np.arange(W - 1, T)[ok]] = ((logsd - logsd.mean(1, keepdims=True)) * ll).sum(1) / (ll ** 2).sum()
    return out


def _acf1_inc(Y: np.ndarray, W: int) -> np.ndarray:
    T = len(Y)
    out = np.full(T, np.nan)
    if T < W:
        return out
    win = sliding_window_view(Y, W)
    ok = np.isfinite(win).all(1)
    d = np.diff(win[ok], axis=1)
    d = d - d.mean(1, keepdims=True)
    out[np.arange(W - 1, T)[ok]] = (d[:, 1:] * d[:, :-1]).sum(1) / np.maximum((d ** 2).sum(1), 1e-300)
    return out


def stock_daily(Y: pd.Series, x: pd.Series, dY: pd.Series, r2: pd.Series, ohlcv: dict, tk: str, W: int, cfg) -> pd.DataFrame:
    """All per-stock daily feature series for one ticker."""
    y = Y.values
    f = pd.DataFrame(index=Y.index)
    wf = window_features(y, x.values, dY.values, W, cfg)
    for c in ("hl_over_W", "skew", "exkurt", "zero_cross_rate", "vr_2", "vr_5", "vr_10", "vol_ratio_20", "b_hat"):
        f[c] = wf[c]
    fits = daily_fits(y, W)
    s = pd.Series(fits["s"].values, Y.index)
    sd_d = pd.Series(fits["sd_d"].values, Y.index)
    dy = Y.diff()
    f["s"] = s
    f["abs_s"] = s.abs()
    f["rev_mom3"] = dy.ewm(span=3, adjust=False).mean() / sd_d
    f["hurst"] = _hurst(y, W)
    f["acf1_inc"] = _acf1_inc(y, W)
    f["vol_ratio_slope10"] = f["vol_ratio_20"] - f["vol_ratio_20"].shift(10)
    # S2: temporal shape of the deviation
    near0 = (s.abs() < 0.5).astype(float).where(s.notna())
    last0 = pd.Series(np.where(near0 == 1, np.arange(len(s)), np.nan), s.index).ffill()
    f["build_len"] = (np.arange(len(s)) - last0).clip(upper=120)
    f["s_slope5"] = _rolling_slope(s, 5)
    f["s_slope10"] = _rolling_slope(s, 10)
    move10 = (Y - Y.shift(10)).abs()
    f["jump_share10"] = (dy.abs().rolling(10).max() / move10.clip(lower=1e-4)).clip(upper=5)
    f["db20"] = f["b_hat"] - f["b_hat"].shift(20)
    f["dhl20"] = f["hl_over_W"] - f["hl_over_W"].shift(20)
    f["s_peak10"] = s.abs().rolling(10).max() - s.abs()
    # S3: the stock's own trading behaviour
    O, H, L, C, V = (ohlcv[k][tk] for k in ("Open", "High", "Low", "Close", "Volume"))
    gap = np.log(O / C.shift(1))
    intra = np.log(C / O)
    sg, si = gap.rolling(10).sum().abs(), intra.rolling(10).sum().abs()
    f["overnight_share10"] = sg / (sg + si).clip(lower=1e-8)
    rng = (H - L) / C
    f["range5"] = rng.rolling(5).mean()
    f["range_rel"] = f["range5"] / rng.rolling(60).mean()
    lr = np.log(C).diff()
    f["vol5"], f["vol20"] = lr.rolling(5).std(), lr.rolling(20).std()
    f["vol_ratio_5_20"] = f["vol5"] / f["vol20"]
    f["mom21"] = np.log(C / C.shift(21))
    f["mom252"] = np.log(C.shift(21) / C.shift(252))
    f["abvol"] = V.rolling(5).mean() / V.rolling(60).mean()
    # S4: the stock against the factors
    f["r2_factor"] = r2
    f["r2_chg60"] = r2 - r2.shift(60)
    f["idio_share60"] = dY.rolling(60).var() / x.rolling(60).var()
    f["idio_chg60"] = f["idio_share60"] - f["idio_share60"].shift(60)
    return f


def market_daily(res, vix: pd.Series) -> pd.DataFrame:
    m = pd.DataFrame(index=res.dY.index)
    m["vix"] = vix
    m["vix_chg20"] = np.log(vix / vix.shift(20))
    m["disp5"] = res.dY.std(axis=1).rolling(5).mean()
    m["evr_k"] = res.market["evr_k"]
    m["lam1_share"] = res.market["lam1_share"]
    return m


def entry_features(trades: pd.DataFrame, Yc: pd.DataFrame, res, ohlcv: dict, vix: pd.Series, W: int, cfg) -> pd.DataFrame:
    """One feature row per trade, taken on the entry day."""
    mk = market_daily(res, vix)
    parts = []
    for tk, g in trades.groupby("ticker"):
        f = stock_daily(Yc[tk], res.excess[tk], res.dY[tk], res.r2[tk], ohlcv, tk, W, cfg)
        rows = f.iloc[g["t"].values].reset_index(drop=True)
        rows.index = g.index
        parts.append(rows)
    F = pd.concat(parts).loc[trades.index]
    F = pd.concat([F, mk.iloc[trades["t"].values].set_index(trades.index)], axis=1)
    F["side"] = trades["side"].values
    for c in SIDED:
        F[c] = F[c] * F["side"]
    return F
