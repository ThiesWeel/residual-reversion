"""Detrended OU fits of the cumulative residual, for the narrative notebooks.

Written by Claude, on your idea: detrending is needed (narrative section 8), the main form is
D1 (c) and the forecast has the two D2 variants (01_research_direction/notebook_plans.md, D1, D2).
It extends two existing fits (also Claude's) without changing them:
dependence.window_ou (one window, many stocks) and environment/envlib.ou_errors (rolling, daily).

The spread is the cumulative residual Y. On each window of W levels the fit is one of

  trend="none"   Y_j = a + phi Y_{j-1} + u_j                     the existing fit, for comparison
  trend="local"  D1 (c), the main version, as in the proof of concept: first remove a local linear
                 trend, Y_t = alpha + gamma t + Ytil_t (least squares over the W levels), then fit
                 Ytil_j = a + phi Ytil_{j-1} + u_j on the detrended levels
  trend="joint"  D1 (a), the check: one regression Y_j = a + c j + phi Y_{j-1} + u_j

Both detrended forms describe a spread that reverts at rate phi around a moving line
L_t = mu + gamma t. For "local", gamma comes from the first stage. For "joint", gamma = c / (1 - phi),
because a line that satisfies the fitted equation must have c = gamma (1 - phi).

The forecast of the move over the h days after the window end d (D2):

  carry=False    D2 (a): the trend only cleans the fit; the spread reverts towards the line's
                 level at the window end:  pred = (1 - phi^h) (L_d - Y_d)
  carry=True     D2 (b): the trend is carried forward:  pred = (1 - phi^h) (L_d - Y_d) + gamma h

If phi is not in (0, 1) the forecast is the random walk (pred = 0), as in the existing fits. The
random walk benchmark stays Y_{d+h} = Y_d, so under carry=True part of any gain or loss is the
drift extrapolation (momentum), not reversion.

Only data up to the window end enters the fit; the rolling version is checked against the direct
one in narrative/test_detrend.py.
"""
import numpy as np

S_ENTRY = 1.25        # as in dependence.py
TRENDS = ("none", "local", "joint")


def _finish(phi, a_til, L_gap, gamma, Y_end, resid_sd, W, h_ahead, ahead, carry):
    """Shared part of window_ou_detrended: admissibility, s-score, signal, forecast."""
    ok = np.isfinite(phi) & (phi > 0) & (phi < 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phis = np.where(ok, phi, 0.5)
        half_life = np.where(ok, np.log(2) / -np.log(phis), np.inf)
        tau = np.where(ok, -1.0 / np.log(phis), np.inf)
        sigma_eq = resid_sd / np.sqrt(1 - phis ** 2)
        s = np.where(ok, -L_gap / sigma_eq, np.nan)          # (Y_d - L_d) / sigma_eq
    admissible = ok & (tau < W / 2)
    signal = np.where(admissible & (s < -S_ENTRY), 1, np.where(admissible & (s > S_ENTRY), -1, 0))
    out = {"b": phi, "phi": phi, "trend": gamma, "half_life": half_life, "admissible": admissible,
           "s": s, "signal": signal, "level_gap": L_gap}
    if ahead is not None:
        h = len(ahead)
        move = ahead.astype(float).sum(0)
        with np.errstate(invalid="ignore", over="ignore"):
            pred = (1 - phis ** h) * L_gap + (gamma * h if carry else 0.0)
        pred = np.where(ok, pred, 0.0)
        out["pred"] = pred
        out["err_rw"] = move ** 2
        out["err_ou"] = (move - pred) ** 2
        out["signal_pnl"] = signal * move
    return out


def window_ou_detrended(dY: np.ndarray, ahead: np.ndarray | None = None, trend: str = "local",
                        carry: bool = False) -> dict:
    """OU fit per column of dY (W, n), the residuals of n stocks over one window, all finite.

    Same keys as dependence.window_ou ("b" is phi), plus "phi", "trend" (gamma, the slope of the
    line in levels per day), "level_gap" (L_d - Y_d) and, with ahead (h, n), "pred".
    trend="none" reproduces dependence.window_ou.
    """
    if trend not in TRENDS:
        raise ValueError(f"trend must be one of {TRENDS}")
    Y = np.cumsum(dY.astype(float), axis=0)
    W = len(Y)
    y0, y1 = Y[:-1], Y[1:]
    n = W - 1
    if trend == "none":
        m0, m1 = y0.mean(0), y1.mean(0)
        sxx = ((y0 - m0) ** 2).sum(0)
        phi = ((y0 - m0) * (y1 - m1)).sum(0) / np.maximum(sxx, 1e-30)
        a = m1 - phi * m0
        resid_sd = np.sqrt(((y1 - a - phi * y0) ** 2).sum(0) / (n - 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            L_gap = a / (1 - phi) - Y[-1]
        gamma = np.zeros(Y.shape[1])
    elif trend == "local":
        t = np.arange(W, dtype=float)[:, None]
        tc = t - t.mean()
        gamma = (tc * (Y - Y.mean(0))).sum(0) / (tc ** 2).sum()
        alpha = Y.mean(0) - gamma * t.mean()
        Yt = Y - alpha - gamma * t
        z0, z1 = Yt[:-1], Yt[1:]
        m0, m1 = z0.mean(0), z1.mean(0)
        sxx = ((z0 - m0) ** 2).sum(0)
        phi = ((z0 - m0) * (z1 - m1)).sum(0) / np.maximum(sxx, 1e-30)
        a = m1 - phi * m0
        resid_sd = np.sqrt(((z1 - a - phi * z0) ** 2).sum(0) / (n - 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            L_gap = a / (1 - phi) - Yt[-1]
    else:  # joint
        j = np.arange(1, W, dtype=float)[:, None]
        jc = j - j.mean()
        x0, yy = y0 - y0.mean(0), y1 - y1.mean(0)
        Vjj, Vj0, V00 = (jc ** 2).sum(), (jc * x0).sum(0), (x0 ** 2).sum(0)
        Cjy, C0y = (jc * yy).sum(0), (x0 * yy).sum(0)
        det = Vjj * V00 - Vj0 ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            c = (V00 * Cjy - Vj0 * C0y) / det
            phi = (Vjj * C0y - Vj0 * Cjy) / det
        # intercept with time measured from the window end, j - (W - 1)
        a_end = y1.mean(0) - c * (j.mean() - (W - 1)) - phi * y0.mean(0)
        u = y1 - (a_end + c * (j - (W - 1)) + phi * y0)
        resid_sd = np.sqrt((u ** 2).sum(0) / (n - 3))
        with np.errstate(divide="ignore", invalid="ignore"):
            gamma = c / (1 - phi)
            L_gap = (a_end - gamma * phi) / (1 - phi) - Y[-1]
        a = a_end
    return _finish(phi, a, L_gap, gamma, Y[-1], resid_sd, W, None, ahead, carry)


def _roll(a: np.ndarray, n: int) -> np.ndarray:
    """Sum over the trailing n rows (row t covers t-n+1..t); NaN for the first n-1 rows (as envlib)."""
    c = np.cumsum(np.vstack([np.zeros((1,) + a.shape[1:]), a]), axis=0)
    out = np.full(a.shape, np.nan)
    out[n - 1:] = c[n:] - c[:-n]
    return out


def fit_rolling(dY: np.ndarray, w: int = 60, h: int = 5, trend: str = "local", carry: bool = False) -> dict:
    """The window fit of window_ou_detrended for every day d at once, causal, as envlib.ou_errors.

    dY (T, n) daily residuals, NaN where missing. The window ending on day d holds the levels
    Y_{d-w+1} .. Y_d (w - 1 complete daily pairs). Returns arrays (T, n): phi, trend (gamma),
    level_gap (L_d - Y_d), pred (forecast of Y_{d+h} - Y_d), move (the realized Y_{d+h} - Y_d),
    err_ou, err_rw, and the masks window_ok and valid (window complete and the h days after it).
    """
    if trend not in TRENDS:
        raise ValueError(f"trend must be one of {TRENDS}")
    fin = np.isfinite(dY)
    Y = np.cumsum(np.where(fin, dY, 0.0).astype(np.float64), axis=0)
    T, N = Y.shape
    n = w - 1
    y0 = np.vstack([np.full((1, N), np.nan), Y[:-1]])                # Y_{j-1} at row j
    y0z = np.nan_to_num(y0)
    pair_ok = np.vstack([np.zeros((1, N)), fin[1:]])
    cnt = _roll(pair_ok.astype(float), n)
    S0, S1 = _roll(y0z, n), _roll(Y, n)
    S00, S01 = _roll(y0z * y0z, n), _roll(y0z * Y, n)
    C01, V00 = S01 - S0 * S1 / n, S00 - S0 * S0 / n
    d = np.arange(T, dtype=np.float64)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        if trend == "none":
            phi = C01 / np.where(V00 > 1e-14, V00, np.nan)
            a = (S1 - phi * S0) / n
            L_gap = a / (1 - phi) - Y
            gamma = np.zeros_like(Y)
        else:
            j = np.arange(T, dtype=np.float64)[:, None]
            Sj0, Sj1 = _roll(j * y0z, n), _roll(j * Y, n)
            jbar = d - (n - 1) / 2.0                                  # mean pair index
            Vj = n * (n * n - 1) / 12.0
            Cj0, Cj1 = Sj0 - jbar * S0, Sj1 - jbar * S1
            if trend == "local":
                wl = n + 1                                            # levels in the window
                Sl, Slt = _roll(Y, wl), _roll(j * Y, wl)
                tbar = d - n / 2.0
                gamma = (Slt - tbar * Sl) / (wl * (wl * wl - 1) / 12.0)
                cov = C01 - gamma * Cj0 - gamma * Cj1 + gamma ** 2 * Vj
                var = V00 - 2 * gamma * Cj0 + gamma ** 2 * Vj
                phi = cov / np.where(var > 1e-14, var, np.nan)
                lvl = Sl / wl                                         # alpha + gamma tbar
                m1 = S1 / n - lvl - gamma * 0.5                       # mean of Ytil_j over the pairs
                m0 = S0 / n - lvl + gamma * 0.5                       # mean of Ytil_{j-1}
                a = m1 - phi * m0
                Yt_end = Y - lvl - gamma * (n / 2.0)
                L_gap = a / (1 - phi) - Yt_end
            else:  # joint
                det = Vj * V00 - Cj0 ** 2
                det = np.where(np.abs(det) > 1e-14, det, np.nan)
                c = (V00 * Cj1 - Cj0 * C01) / det
                phi = (Vj * C01 - Cj0 * Cj1) / det
                a_end = S1 / n + c * (n - 1) / 2.0 - phi * S0 / n     # time measured from d
                gamma = c / (1 - phi)
                L_gap = (a_end - gamma * phi) / (1 - phi) - Y
        ok = (phi > 0) & (phi < 1)
        pred = (1 - np.where(ok, phi, 0.0) ** h) * L_gap + (gamma * h if carry else 0.0)
    pred = np.where(ok, pred, 0.0)
    move = np.full_like(Y, np.nan)
    move[:-h] = Y[h:] - Y[:-h]
    fwd_ok = np.zeros_like(fin)
    fc = np.cumsum(np.vstack([np.zeros((1, N)), fin]), axis=0)
    fwd_ok[:-h] = (fc[h + 1:] - fc[1:T - h + 1]) == h                # dY_{d+1..d+h} finite
    window_ok = (cnt == n) & np.isfinite(phi)
    valid = window_ok & fwd_ok
    return {"phi": phi, "trend": gamma, "level_gap": L_gap, "pred": pred, "move": move,
            "err_ou": np.where(valid, (move - pred) ** 2, np.nan),
            "err_rw": np.where(valid, move ** 2, np.nan),
            "window_ok": window_ok, "valid": valid}


def ou_errors_detrended(dY: np.ndarray, w: int = 60, h: int = 5, trend: str = "local", carry: bool = False):
    """Drop-in for envlib.ou_errors: returns err_ou, err_rw, phi (T, n). trend="none" reproduces it."""
    f = fit_rolling(dY, w, h, trend, carry)
    return f["err_ou"], f["err_rw"], np.where(f["window_ok"], f["phi"], np.nan)


def tag_suffix(trend: str, carry: bool) -> str:
    """File tag suffix used by the reruns: _d1c_d2a, _d1c_d2b, _d1a_d2a, ... ("" for no trend)."""
    if trend == "none":
        return ""
    return {"local": "_d1c", "joint": "_d1a"}[trend] + ("_d2b" if carry else "_d2a")
