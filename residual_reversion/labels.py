"""Fit-free labels of docs/label_definitions.md: monthly reversal strength and cluster cohesion loss."""
import numpy as np
import pandas as pd

MIN_GROUP = 10


def stock_reversal_terms(dY: np.ndarray, eligible: np.ndarray, groups: np.ndarray, h: int = 5) -> np.ndarray:
    """Per stock and day s: -z(D_{i,s-1}) z(r_{i,s}), standardized within the stock's group on day s."""
    T, N = dY.shape
    fin = np.isfinite(dY)
    c = np.vstack([np.zeros(N), np.cumsum(np.nan_to_num(dY), axis=0)])
    cn = np.vstack([np.zeros(N, dtype=int), np.cumsum(fin, axis=0)])
    out = np.full((T, N), np.nan, dtype=np.float32)
    for s in range(h, T):
        m = eligible[s] & fin[s] & (cn[s] - cn[s - h] == h) & (groups[s] >= 0)
        if m.sum() < MIN_GROUP:
            continue
        g = groups[s, m].astype(int)
        D = c[s, m] - c[s - h, m]
        r = dY[s, m].astype(float)
        cnt = np.bincount(g)
        big = cnt[g] >= MIN_GROUP
        zD, zr = _z(D, g, cnt), _z(r, g, cnt)
        term = np.where(big, -zD * zr, np.nan)
        out[s, np.flatnonzero(m)] = term
    return out


def _z(v, g, cnt):
    mu = np.bincount(g, weights=v) / np.maximum(cnt, 1)
    sd = np.sqrt(np.maximum(np.bincount(g, weights=v ** 2) / np.maximum(cnt, 1) - mu ** 2, 1e-30))
    return (v - mu[g]) / sd[g]


def month_ids(dates: pd.DatetimeIndex) -> np.ndarray:
    return (dates.year * 12 + dates.month).values


def monthly_group_labels(terms: np.ndarray, groups: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Rows (month, group): label = mean over the month's days of the group's daily score rho, and the
    noise variance Var(rho) / n_days. The month is the one the label covers; it is formed at the end
    of the month before."""
    mid = month_ids(dates)
    rows = []
    for m in np.unique(mid):
        days = np.flatnonzero(mid == m)
        G = groups[days]
        X = terms[days]
        ok = np.isfinite(X) & (G >= 0)
        for g in np.unique(G[ok]):
            sel = ok & (G == g)
            rho = np.array([X[d][sel[d]].mean() for d in range(len(days)) if sel[d].sum() >= MIN_GROUP])
            if len(rho) < 10:
                continue
            rows.append({"month": dates[days[0]].to_period("M"), "group": int(g), "label": rho.mean(),
                         "noise_var": rho.var(ddof=1) / len(rho), "n_days": len(rho),
                         "n_stocks": int(np.median(sel.sum(axis=1)))})
    return pd.DataFrame(rows)


def monthly_stock_labels(terms: np.ndarray, dates: pd.DatetimeIndex, columns) -> pd.DataFrame:
    mid = month_ids(dates)
    df = pd.DataFrame(terms, index=mid, columns=columns)
    g = df.groupby(level=0)
    n = g.count()
    out = pd.DataFrame({"label": g.mean().stack(), "noise_var": (g.var() / n).stack(), "n_days": n.stack()})
    out = out[out.n_days >= 10].reset_index()
    out.columns = ["month_id", "permno", "label", "noise_var", "n_days"]
    out["month"] = [pd.Period(year=int((m - 1) // 12), month=int((m - 1) % 12 + 1), freq="M") for m in out.month_id]
    return out.drop(columns="month_id")


def r2_max(label, noise_var) -> float:
    """Predictability ceiling of a label: the share of its variance that is not sampling noise.

    label holds one value per (month, group); noise_var the sampling variance of each value, here
    Var(daily score) / n_days within the month. R2_max = 1 - mean(noise_var) / Var(label).
    Any forecast made at the month end can at best explain this share (tests/test_ceiling.py).
    """
    label = np.asarray(label, dtype=float)
    return float(1.0 - np.mean(np.asarray(noise_var, dtype=float)) / np.var(label, ddof=1))


def mean_pairwise_corr(R: np.ndarray) -> float:
    """Mean off-diagonal correlation of the columns of R (rows with any NaN dropped)."""
    R = R[np.isfinite(R).all(axis=1)]
    if len(R) < 10 or R.shape[1] < 2:
        return np.nan
    C = np.corrcoef(R, rowvar=False)
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def cohesion_loss(x: np.ndarray, market: np.ndarray, labels: np.ndarray, dates: pd.DatetimeIndex,
                  window: int = 252, ahead: int = 63) -> pd.DataFrame:
    """Per month start and cluster: mean pairwise correlation of market residuals ahead minus in the
    formation window. Betas come from the formation window and are applied unchanged ahead."""
    T = len(x)
    month_start = np.flatnonzero(np.r_[True, dates.month[1:] != dates.month[:-1]])
    rows = []
    for t in month_start:
        if t < window or t + ahead > T:
            continue
        lab = labels[t]
        for g in np.unique(lab[lab >= 0]):
            cols = np.flatnonzero(lab == g)
            if len(cols) < 5:
                continue
            Xw, mw = x[t - window:t, cols], market[t - window:t]
            beta = ((Xw - Xw.mean(0)) * (mw - mw.mean())[:, None]).mean(0) / mw.var()
            before = mean_pairwise_corr(Xw - np.outer(mw, beta))
            after = mean_pairwise_corr(x[t:t + ahead, cols] - np.outer(market[t:t + ahead], beta))
            rows.append({"month": dates[t].to_period("M"), "group": int(g), "n_stocks": len(cols),
                         "formation": before, "ahead": after, "delta": after - before})
    return pd.DataFrame(rows)
