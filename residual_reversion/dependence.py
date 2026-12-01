"""The steps after residualization, applied to every stock window: spread, OU fit, signal, outcome.

For a window of W daily residuals ending on day tau, the spread is the cumulative residual
Y_1 .. Y_W. An AR(1) with intercept, Y_j = a + b Y_{j-1} + e_j, is the discrete OU fit. Its slope
does not depend on where the cumulative sum starts. From it:

  half life        ln 2 / (-ln b), for 0 < b < 1
  admissible       0 < b < 1 and mean-reversion time -1 / ln b below W / 2 days (Avellaneda and
                   Lee 2010 use 30 days on a 60 day window)
  s-score          (Y_W - m) / sigma_eq, with m = a / (1 - b) and sigma_eq = sd(e) / sqrt(1 - b^2)
  signal           +1 (buy the spread) if s < -1.25, -1 if s > 1.25, else 0; 0 if not admissible
  outcome          over the next h days: the OU forecast m + b^h (Y_W - m) against the random walk
                   forecast Y_W, and the spread change Y_{W+h} - Y_W earned by the signal

These are the inputs a "when does OU work" model would learn from. agreement() compares them
between two residualizations of the same stocks.
"""
import numpy as np

S_ENTRY = 1.25


def window_ou(dY: np.ndarray, ahead: np.ndarray | None = None) -> dict:
    """OU fit per column of dY (W, n): residuals of n stocks over one window, all finite.

    ahead (h, n), optional: the residuals of the h days after the window, for the outcome.
    """
    Y = np.cumsum(dY.astype(float), axis=0)
    y0, y1 = Y[:-1], Y[1:]
    m0, m1 = y0.mean(0), y1.mean(0)
    sxx = ((y0 - m0) ** 2).sum(0)
    b = ((y0 - m0) * (y1 - m1)).sum(0) / np.maximum(sxx, 1e-30)
    a = m1 - b * m0
    resid_sd = np.sqrt(((y1 - a - b * y0) ** 2).sum(0) / (len(y1) - 2))
    W = len(Y)
    ok = (b > 0) & (b < 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        half_life = np.where(ok, np.log(2) / -np.log(np.where(ok, b, 0.5)), np.inf)
        tau = np.where(ok, -1.0 / np.log(np.where(ok, b, 0.5)), np.inf)
        m = np.where(ok, a / (1 - b), np.nan)
        s = np.where(ok, (Y[-1] - m) / (resid_sd / np.sqrt(1 - b ** 2)), np.nan)
    admissible = ok & (tau < W / 2)
    signal = np.where(admissible & (s < -S_ENTRY), 1, np.where(admissible & (s > S_ENTRY), -1, 0))
    out = {"b": b, "half_life": half_life, "admissible": admissible, "s": s, "signal": signal}
    if ahead is not None:
        h = len(ahead)
        move = ahead.astype(float).sum(0)
        pred_ou = np.where(ok, m + b ** h * (Y[-1] - m), Y[-1]) - Y[-1]   # forecast of the move
        out["err_rw"] = move ** 2
        out["err_ou"] = (move - pred_ou) ** 2
        out["signal_pnl"] = signal * move
    return out


def rank(v: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)


def agreement(a: dict, b: dict) -> dict:
    """How much two residualizations agree on the same stocks in the same window."""
    either = (a["signal"] != 0) | (b["signal"] != 0)
    both = (a["signal"] != 0) & (b["signal"] != 0)
    adm_union = (a["admissible"] | b["admissible"]).sum()
    return {
        "rank_corr_b": float(np.corrcoef(rank(a["b"]), rank(b["b"]))[0, 1]),
        "jaccard_admissible": float((a["admissible"] & b["admissible"]).sum() / adm_union) if adm_union else np.nan,
        "n_signal_either": int(either.sum()),
        "signal_same": float((both & (a["signal"] == b["signal"])).sum() / either.sum()) if either.any() else np.nan,
        "signal_opposite": float((both & (a["signal"] != b["signal"])).sum() / either.sum()) if either.any() else np.nan,
    }
