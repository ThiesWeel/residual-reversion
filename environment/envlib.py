"""Environment change as a warning for OU failure. Definitions: environment/DEFINITION.md.

Kept outside the package so the whole study can be deleted as one folder.
"""
import numpy as np
import pandas as pd

W, H = 60, 5
L_LEVEL, L_RECENT = 126, 21
FAIL_AT, AT_RISK_FROM, MAX_LEN, LABEL_H, ROW_STEP = -0.25, 26, 252, 10, 5
REF = 126


def _roll(a: np.ndarray, n: int) -> np.ndarray:
    """Sum over the trailing n rows (row t covers t-n+1..t); NaN for the first n-1 rows."""
    c = np.cumsum(np.vstack([np.zeros((1,) + a.shape[1:]), a]), axis=0)
    out = np.full(a.shape, np.nan)
    out[n - 1:] = c[n:] - c[:-n]
    return out


def ou_errors(dY: np.ndarray, w: int = W, h: int = H):
    """Daily OU and random walk squared errors of the h day forecast, by forecast day.

    dY (T, n) residuals. Returns err_ou, err_rw, b (T, n); NaN where the window or the h days after
    are not complete.
    """
    fin = np.isfinite(dY)
    Y = np.cumsum(np.where(fin, dY, 0.0).astype(np.float64), axis=0)
    T = len(Y)
    y0 = np.vstack([np.full((1, Y.shape[1]), np.nan), Y[:-1]])    # Y_{j-1} at row j
    n = w - 1
    pair_ok = np.vstack([np.zeros((1, Y.shape[1])), fin[1:]])      # pair j needs dY_j finite
    y0z = np.nan_to_num(y0)
    S0, S1 = _roll(y0z, n), _roll(Y, n)
    S00, S01 = _roll(y0z * y0z, n), _roll(y0z * Y, n)
    cnt = _roll(pair_ok.astype(float), n)
    sxx = S00 - S0 * S0 / n
    b = (S01 - S0 * S1 / n) / np.where(sxx > 1e-14, sxx, np.nan)
    a = (S1 - b * S0) / n
    ok = (b > 0) & (b < 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = a / (1 - b)
        pred = np.where(ok, (1 - b ** h) * (m - Y), 0.0)
    move = np.full_like(Y, np.nan)
    move[:-h] = Y[h:] - Y[:-h]
    fwd_ok = np.zeros_like(fin)
    fc = np.cumsum(np.vstack([np.zeros((1, Y.shape[1])), fin]), axis=0)
    fwd_ok[:-h] = (fc[h + 1:] - fc[1:T - h + 1]) == h            # dY_{d+1..d+h} finite
    valid = (cnt == n) & fwd_ok & np.isfinite(b)
    err_ou = np.where(valid, (move - pred) ** 2, np.nan)
    err_rw = np.where(valid, move ** 2, np.nan)
    return err_ou, err_rw, np.where(valid | ((cnt == n) & np.isfinite(b)), b, np.nan)


def skill(err_ou: np.ndarray, err_rw: np.ndarray, L: int, h: int = H, min_share: float = 0.9) -> np.ndarray:
    """S_L(t) = 1 - sum e_ou / sum e_rw over the last L forecasts resolved by day t (made on d <= t-h)."""
    ok = np.isfinite(err_ou)
    so, sr = _roll(np.where(ok, err_ou, 0.0), L), _roll(np.where(ok, err_rw, 0.0), L)
    c = _roll(ok.astype(float), L)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where((c >= min_share * L) & (sr > 0), 1 - so / sr, np.nan)
    out = np.full_like(s, np.nan)
    out[h:] = s[:-h]                                                  # shift to the day it is known
    return out


def episodes(s_level: np.ndarray, s_recent: np.ndarray, eligible: np.ndarray, theta: float) -> list:
    """Episodes of one stock: list of (start, end, failed). Arrays are 1d over days."""
    T = len(s_level)
    above = s_level >= theta
    prev = np.r_[False, above[:-1]]
    starts = np.flatnonzero(above & ~prev & eligible & np.isfinite(s_level))
    stop = ~eligible | ~np.isfinite(s_recent)                       # censoring
    fail = np.nan_to_num(s_recent, nan=1.0) < FAIL_AT
    stop_idx, fail_idx = np.flatnonzero(stop), np.flatnonzero(fail)
    out, busy_until = [], -1
    for s in starts:
        if s <= busy_until:
            continue
        c_i = stop_idx[np.searchsorted(stop_idx, s + 1)] if np.searchsorted(stop_idx, s + 1) < len(stop_idx) else T
        f_pos = np.searchsorted(fail_idx, s + AT_RISK_FROM)
        f_i = fail_idx[f_pos] if f_pos < len(fail_idx) else T
        end_cap = min(s + MAX_LEN, T - 1)
        if f_i <= min(c_i - 1, end_cap):
            out.append((s, f_i, True))
            busy_until = f_i
        else:
            end = min(c_i - 1, end_cap)
            out.append((s, end, False))
            busy_until = end
    return out


def rows_for(ep: tuple) -> list:
    """(t, y) rows of one episode: at risk days every ROW_STEP, label fail within (t, t + LABEL_H]."""
    s, e, failed = ep
    rows = []
    for t in range(s + AT_RISK_FROM, e, ROW_STEP):
        if failed and e <= t + LABEL_H:
            rows.append((t, 1))
        elif t + LABEL_H <= e:
            rows.append((t, 0))
    return rows


def rolling_mean(df: pd.DataFrame, n: int, min_share: float = 0.8) -> pd.DataFrame:
    return df.rolling(n, min_periods=max(1, int(np.ceil(min_share * n)))).mean()


def stock_features(raw: dict, ret: pd.DataFrame, market: pd.Series) -> dict:
    """Group A features, each a (T, n) DataFrame. raw holds prc, vol, high, low, bid, ask, open, shrout."""
    prc = raw["prc"].abs()
    r = ret
    f = {}
    f["rv5"] = np.sqrt(rolling_mean(r ** 2, 5))
    f["rv21"] = np.sqrt(rolling_mean(r ** 2, 21))
    hl = np.log(raw["high"].where(raw["high"] > 0) / raw["low"].where(raw["low"] > 0))
    f["range5"] = np.sqrt(rolling_mean(hl.where(hl >= 0) ** 2 / (4 * np.log(2)), 5))
    dv = (prc * raw["vol"]).where(raw["vol"] > 0)
    f["dvol5"] = np.log(rolling_mean(dv, 5))
    f["turn5"] = np.log(rolling_mean((raw["vol"] / raw["shrout"].where(raw["shrout"] > 0)).where(raw["vol"] > 0), 5))
    bid, ask = raw["bid"].where(raw["bid"] > 0), raw["ask"].where(raw["ask"] > 0)
    sp = ((ask - bid) / ((ask + bid) / 2)).where(lambda x: (x >= 0) & (x < 0.5))
    f["spread5"] = rolling_mean(sp, 5)
    f["amihud21"] = np.log(rolling_mean((r.abs() / dv).where(dv > 0), 21))
    on = np.log(raw["open"].where(raw["open"] > 0) / prc.shift(1).where(prc.shift(1) > 0)).abs()
    intra = np.log(prc.where(prc > 0) / raw["open"].where(raw["open"] > 0)).abs()
    tot = rolling_mean(on + intra, 21)
    f["overnight21"] = rolling_mean(on, 21) / tot.where(tot > 0)
    rv63_before = np.sqrt(rolling_mean(r ** 2, 63)).shift(21)
    f["jump21"] = r.abs().rolling(21, min_periods=17).max() / rv63_before
    mk = pd.DataFrame(np.repeat(market.values[:, None], r.shape[1], 1), r.index, r.columns).where(r.notna())
    rm, mm = rolling_mean(r, 21), rolling_mean(mk, 21)
    cov = rolling_mean(r * mk, 21) - rm * mm
    vr = rolling_mean(r ** 2, 21) - rm ** 2
    vm = rolling_mean(mk ** 2, 21) - mm ** 2
    f["corr21"] = cov / np.sqrt((vr * vm).where((vr > 0) & (vm > 0)))
    return f


def residual_features(dY: pd.DataFrame, rv21: pd.DataFrame, b: np.ndarray) -> dict:
    rv = np.sqrt(rolling_mean(dY ** 2, 21))
    return {"resvol21": rv, "idio21": rv ** 2 / (rv21 ** 2).where(rv21 > 0),
            "ou_b": pd.DataFrame(b, dY.index, dY.columns)}


def zscore_rows(feat: np.ndarray, s: int, ts: np.ndarray) -> np.ndarray:
    """z of a feature series (T,) at days ts against the reference window s-REF+1..s."""
    ref = feat[max(0, s - REF + 1):s + 1]
    ref = ref[np.isfinite(ref)]
    if len(ref) < 0.8 * REF:
        return np.full(len(ts), np.nan)
    mu, sd = ref.mean(), ref.std()
    sd = max(sd, 0.01 * abs(mu) + 1e-8)
    return np.clip((feat[ts] - mu) / sd, -10, 10)
