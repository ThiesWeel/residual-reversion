"""Within-group short-term reversal portfolio of Cartea, Cucuringu and Jin (2023), with trading costs.

At the close of a rebalance day t, for the stocks eligible for day t+1 (top 25% at the close of t)
with a signal return on each of the last w days, the deviation of stock i in group g is

    D_i = sum_{s=t-w+1..t} (R_{i,s} - mean_{j in g} R_{j,s}).

Stocks with D_i > p are previous winners and are sold short, those with D_i < -p are bought.
In each group with both sides, the long leg holds 1 dollar and the short leg 1 dollar, equally
weighted; groups are averaged, so the whole book has 1 dollar long and 1 short. Positions are held
buy-and-hold for `hold` days, or until the book has gained `stop_win` since the rebalance. Every
dollar traded at a rebalance costs cost_bp basis points. Daily returns are on 1 dollar of capital.
"""
import numpy as np
import pandas as pd


def group_deviation(S: np.ndarray, groups: np.ndarray, members: np.ndarray) -> np.ndarray:
    """S_i minus the mean of S over i's group, for members; NaN otherwise."""
    out = np.full(S.shape, np.nan)
    g = groups[members]
    cnt = np.bincount(g)
    mean = np.bincount(g, weights=S[members]) / np.maximum(cnt, 1)
    out[members] = S[members] - mean[g]
    return out


def target_weights(D: np.ndarray, groups: np.ndarray, p: float) -> np.ndarray:
    w = np.zeros(len(D))
    ok = np.isfinite(D)
    active = 0
    for g in np.unique(groups[ok]):
        in_g = ok & (groups == g)
        win, lose = in_g & (D > p), in_g & (D < -p)
        if win.any() and lose.any():
            w[win] = -1.0 / win.sum()
            w[lose] = 1.0 / lose.sum()
            active += 1
    return w / max(active, 1)


def backtest(R_signal: np.ndarray, R_trade: np.ndarray, eligible: np.ndarray, groups: np.ndarray, dates,
             w: int = 5, hold: int = 3, p: float = 0.0, stop_win: float | None = None, cost_bp: float = 0.0,
             start=None, end=None) -> pd.DataFrame:
    """Daily gross and net returns, turnover and the number of positions."""
    T, N = R_trade.shape
    r = np.nan_to_num(R_trade)
    fin = np.isfinite(R_signal)
    c = np.vstack([np.zeros(N), np.cumsum(np.nan_to_num(R_signal), axis=0)])
    cn = np.vstack([np.zeros(N, dtype=int), np.cumsum(fin, axis=0)])
    dates = pd.DatetimeIndex(dates)
    t_lo = max(w, dates.searchsorted(pd.Timestamp(start)) - 1) if start else w
    t_hi = dates.searchsorted(pd.Timestamp(end), side="right") if end else T
    v = np.zeros(N)
    held, since = hold, 0.0
    out = []
    for t in range(t_lo, min(t_hi, T - 1)):
        turnover = 0.0
        if held >= hold or (stop_win is not None and since >= stop_win):
            members = eligible[t + 1] & (cn[t + 1] - cn[t + 1 - w] == w) & (groups[t] >= 0)
            S = c[t + 1] - c[t + 1 - w]
            target = target_weights(group_deviation(S, groups[t].astype(int), members), groups[t], p)
            turnover = np.abs(target - v).sum()
            v = target
            held, since = 0, 0.0
        pnl = float(v @ r[t + 1])
        v = v * (1.0 + r[t + 1])
        held += 1
        since += pnl
        out.append((dates[t + 1], pnl, pnl - turnover * cost_bp * 1e-4, turnover, int((v != 0).sum())))
    df = pd.DataFrame(out, columns=["date", "gross", "net", "turnover", "positions"]).set_index("date")
    return df


def summarize(daily: pd.Series) -> dict:
    mu, sd = daily.mean(), daily.std()
    down = np.sqrt(np.mean(np.minimum(daily, 0.0) ** 2))
    return {"ann_return": 252 * mu, "sharpe": np.sqrt(252) * mu / sd, "sortino": np.sqrt(252) * mu / down}
