"""Avellaneda-Lee style trades on the residual index, as events.

Every day an AR(1) (OU) is fitted on the last W days of the residual index Y, giving
mu = a/(1-b), sigma_eq = sigma/sqrt(1-b^2) and the s-score s = (Y - mu)/sigma_eq.

Entry: |s| > entry while no trade is open in that stock. Side = -sign(s): buy the
residual when it is far below its mean, sell it when far above.

Exit, two versions from the same entry:
  frozen   mu and sigma_eq fixed at entry; exit when the frozen s is back inside
           +-exit. Measures whether the price itself reverted.
  rolling  A&L's rule: exit when the daily re-estimated s is back inside +-exit.
           Can trigger because the window adapted rather than the price.
Both close at the cap (max holding days) if not exited earlier. The next entry in a
stock is allowed after the frozen trade has closed, so events never overlap.

Return in residual log units: side * (Y_exit - Y_entry); also in units of the daily
residual volatility at entry.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .ou import ar1_fit


def daily_fits(Y: np.ndarray, W: int) -> pd.DataFrame:
    """AR(1) fit on the window ending at every t (NaN where incomplete or no OU)."""
    T = len(Y)
    cols = {c: np.full(T, np.nan) for c in ("a", "b", "sig2", "mu", "sigma_eq", "s", "sd_d")}
    if T >= W:
        win = sliding_window_view(Y, W)
        ok = np.isfinite(win).all(1)
        idx = np.arange(W - 1, T)[ok]
        w = win[ok]
        if len(w):
            f = ar1_fit(w)
            a, b, sig2 = f["a"], f["b"], f["sig2"]
            good = (b > 0) & (b < 1)
            mu = np.where(good, a / (1 - np.where(good, b, 0.5)), np.nan)
            seq = np.where(good, np.sqrt(sig2 / (1 - np.where(good, b, 0.5) ** 2)), np.nan)
            cols["a"][idx], cols["b"][idx], cols["sig2"][idx] = a, b, sig2
            cols["mu"][idx], cols["sigma_eq"][idx] = mu, seq
            cols["s"][idx] = (w[:, -1] - mu) / seq
            cols["sd_d"][idx] = np.diff(w, axis=1).std(1)
    return pd.DataFrame(cols)


def simulate(Y: np.ndarray, fits: pd.DataFrame, entry=1.5, exit=0.5, cap=60) -> list:
    s = fits["s"].values
    mu, seq, sd = fits["mu"].values, fits["sigma_eq"].values, fits["sd_d"].values
    T = len(Y)
    trades, t = [], 0
    while t < T:
        if not (np.isfinite(s[t]) and abs(s[t]) > entry) or t + cap >= T:
            t += 1
            continue
        side = -np.sign(s[t])
        # frozen exit
        fz = (Y[t + 1:t + cap + 1] - mu[t]) / seq[t]
        hit = np.where(np.abs(fz) < exit)[0] if side != 0 else np.array([])
        k_f = int(hit[0]) + 1 if len(hit) else cap
        # rolling exit (daily re-estimated s; NaN days do not trigger)
        rs = s[t + 1:t + cap + 1]
        hit_r = np.where(np.isfinite(rs) & (np.abs(rs) < exit))[0]
        k_r = int(hit_r[0]) + 1 if len(hit_r) else cap
        r_f = side * (Y[t + k_f] - Y[t])
        r_r = side * (Y[t + k_r] - Y[t])
        trades.append({"t": t, "side": side, "s_entry": s[t], "sd_entry": sd[t],
                       "hold_frozen": k_f, "ret_frozen": r_f, "target_frozen": len(hit) > 0,
                       "hold_rolling": k_r, "ret_rolling": r_r, "target_rolling": len(hit_r) > 0})
        t = t + k_f + 1
    return trades


def jensen_corrected(res, window: int = 60) -> pd.DataFrame:
    """Residual index without volatility drag.

    The log residual dY = log(1+r) - log(1+r_hat) drifts by about -0.5 * Var(dY) per day
    (Jensen). Adding back half the trailing variance (past days only) removes it.
    """
    dY = res.dY
    drag = 0.5 * dY.rolling(window, min_periods=window // 2).var().shift(1)
    dYc = dY + drag.fillna(0.0)
    return dYc.cumsum(skipna=True).where(dY.notna())


def build_trades(res_or_Y, W=60, entry=1.5, exit=0.5, cap=60) -> pd.DataFrame:
    Ydf = res_or_Y if isinstance(res_or_Y, pd.DataFrame) else res_or_Y.Y
    dates = Ydf.index
    out = []
    for tk in Ydf.columns:
        Y = Ydf[tk].values
        tr = simulate(Y, daily_fits(Y, W), entry, exit, cap)
        if tr:
            df = pd.DataFrame(tr)
            df.insert(0, "ticker", tk)
            out.append(df)
    df = pd.concat(out, ignore_index=True)
    df["date"] = dates[df["t"].values]
    df["exit_date_frozen"] = dates[(df["t"] + df["hold_frozen"]).values]
    for v in ("frozen", "rolling"):
        df[f"ret_vol_{v}"] = df[f"ret_{v}"] / df["sd_entry"]
        df[f"win_{v}"] = (df[f"ret_{v}"] > 0).astype(int)
    return df


def assign_split(df, train_end, val_end):
    """Train trades must close before train_end; val trades enter after it and close before val_end."""
    tr, va = pd.Timestamp(train_end), pd.Timestamp(val_end)
    s = np.full(len(df), "embargo", dtype=object)
    s[df["exit_date_frozen"] <= tr] = "train"
    s[(df["date"] > tr) & (df["exit_date_frozen"] <= va)] = "val"
    s[df["date"] > va] = "test"
    return s


def month_block_bootstrap(df, stat, n_boot=1000, seed=0):
    """Resample calendar months of entries (trades in the same month share market conditions)."""
    rng = np.random.default_rng(seed)
    months = df["date"].dt.to_period("M")
    groups = [g.index.values for _, g in df.groupby(months)]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        out.append(stat(df.loc[np.concatenate([groups[i] for i in pick])]))
    return np.quantile(out, [0.025, 0.975])
