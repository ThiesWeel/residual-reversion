"""Signals of the residualization (group B of DESIGN.md), per date and per stock and date. 4 December 2026.

  python narrative/cnn_assess/features.py            build everything (writes .part files, renamed at the end)
  python narrative/cnn_assess/features.py check      recompute the residuals of three dates and compare with the stored ones

Redoes the PCA of residual_reversion.factor_residuals.two_stage_residuals on each date t (same core: eligible at t
with all 252 returns of t-252 .. t-1; same standardization; k = 18). Nothing later than t enters a value of date t.
Writes to outputs/narrative/cnn_assess/ (private, CRSP derived):
  market_B.npz   per date: s20, s50 (first eigenvalue share of the 20 and 50 day correlation matrix ending at t),
                 top18 (share of the top 18 eigenvalues in the 252 day window), drift20 (distance between the factor
                 spaces of t and t-20), mismatch (distance between the factor spaces of the 252 day and the last 50 day
                 window), rescorr20 (mean squared residual correlation over t-19 .. t, minus 1/19)
  r2f.npy        (T, N) the stock's R2 on the 18 factors in the 252 day window
  ldrift.npy     (T, N) how far the stock's loadings moved between t-115 and t: ||(P_t - P_{t-115}) e_i||
  leak.npy       (T, N) R2 of the stock's stored residuals over t-115 .. t on [1, F], F the factor returns of the
                 PCA of date t over those days
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT)]
from residual_reversion.factor_residuals import fit_window  # noqa: E402

PRIV = ROOT / "outputs" / "narrative" / "cnn_assess"
K, WIN, FIT_LAG, DRIFT_LAG = 18, 252, 115, 20
MIN_FREE_GB = 1.0


def free_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def wait_for_memory():
    while free_gb() < MIN_FREE_GB:
        print(f"  low memory ({free_gb():.1f} GB free), waiting 60 s", flush=True)
        time.sleep(60)


def load():
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    r = p["ret"].values
    x = (r - p["rf"].values[:, None]).astype(np.float64)
    out = {"x": x, "r": r, "rf": p["rf"].values, "elig": p["eligible"].values.astype(bool),
           "dates": p["ret"].index.values, "perm": np.asarray(p["ret"].columns).astype(np.int64)}
    del p
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    assert np.array_equal(np.asarray(dY.columns).astype(np.int64), out["perm"])
    out["dY"] = dY.values.astype(np.float32)
    del dY
    out["finite"] = np.isfinite(out["x"])
    out["counts"] = np.vstack([np.zeros(x.shape[1], dtype=np.int32), np.cumsum(out["finite"], axis=0, dtype=np.int32)])
    return out


def core_of(D, t: int, window: int = WIN) -> np.ndarray:
    """Eligible at t, all returns of t-window .. t-1 present (as two_stage_residuals)."""
    c = D["counts"]
    return np.flatnonzero(D["elig"][t] & (c[t] - c[t - window] == window))


def first_share(xw: np.ndarray) -> float:
    """First eigenvalue share of the correlation matrix of the columns of xw (days x stocks), via the days x days
    matrix. The trace of a correlation matrix is the number of stocks."""
    n = xw.shape[1]
    if n < 2:
        return np.nan
    Z = (xw - xw.mean(0)) / np.maximum(xw.std(0), 1e-12)
    lam = np.linalg.eigvalsh(Z @ Z.T / len(Z))
    return float(lam[-1] / n)


def recent_share(D, t: int, days: int) -> float:
    """First eigenvalue share over the `days` days ending at t (included), stocks eligible at t with all returns."""
    c = D["counts"]
    cols = np.flatnonzero(D["elig"][t] & (c[t + 1] - c[t + 1 - days] == days))
    return first_share(D["x"][t + 1 - days:t + 1, cols])


def ortho(V: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(V)
    return Q


def common(core_a, Va, core_b, Vb):
    """Rows of both loading matrices restricted to the stocks in both cores, orthonormalized; and those stocks."""
    both, ia, ib = np.intersect1d(core_a, core_b, return_indices=True)
    return both, ortho(Va[ia]), ortho(Vb[ib])


def distance(Qa: np.ndarray, Qb: np.ndarray) -> float:
    """sqrt(1 - ||Qa' Qb||_F^2 / k): 0 for the same space, 1 for orthogonal spaces."""
    k = Qa.shape[1]
    return float(np.sqrt(max(0.0, 1.0 - np.sum((Qa.T @ Qb) ** 2) / k)))


def loading_move(Qa: np.ndarray, Qb: np.ndarray) -> np.ndarray:
    """||(P_a - P_b) e_i|| for every row i, with P = Q Q'."""
    M = Qa.T @ Qb
    v = np.sum(Qa ** 2, 1) + np.sum(Qb ** 2, 1) - 2 * np.sum((Qa @ M) * Qb, 1)
    return np.sqrt(np.maximum(v, 0.0))


def leakage(D, t: int, fit, k: int = K) -> tuple:
    """R2 of each stock's stored residuals over t-FIT_LAG .. t on [1, F], F = the factor returns of date t's PCA over
    those days. Stocks with all residuals present. Returns (columns, R2)."""
    days = slice(t - FIT_LAG, t + 1)
    R = D["dY"][days].astype(np.float64)
    cols = np.flatnonzero(np.isfinite(R).all(0))
    if not len(cols):
        return cols, np.zeros(0)
    R = R[:, cols]
    Zd = np.nan_to_num((D["x"][days][:, fit.core] - fit.m) / fit.s)
    F = Zd @ fit.V[:, :k]
    A = np.column_stack([np.ones(len(F)), F])
    B, *_ = np.linalg.lstsq(A, R, rcond=None)
    sse = np.sum((R - A @ B) ** 2, 0)
    sst = np.sum((R - R.mean(0)) ** 2, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return cols, np.where(sst > 0, 1 - sse / sst, np.nan)


def rescorr(D, t: int, days: int = 20) -> float:
    """Mean squared off diagonal correlation of the stored residuals over t-days+1 .. t (stocks with all of them),
    minus its noise level 1/(days-1). Through the days x days matrix: ||C||_F^2 = ||Z Z' / days||_F^2."""
    R = D["dY"][t + 1 - days:t + 1].astype(np.float64)
    R = R[:, np.isfinite(R).all(0)]
    n = R.shape[1]
    if n < 3:
        return np.nan
    Z = (R - R.mean(0)) / np.maximum(R.std(0), 1e-12)
    G = Z @ Z.T / days
    return float((np.sum(G ** 2) - n) / (n * (n - 1)) - 1.0 / (days - 1))


def residual_check(D, t: int) -> float:
    """Largest absolute difference between the stored residuals of date t (core stocks) and the ones from this PCA."""
    core = core_of(D, t)
    fit = fit_window(D["x"][t - WIN:t], core, K)
    zt = np.nan_to_num((D["x"][t, core] - fit.m) / fit.s)
    fitted = fit.m + fit.s * (fit.V @ (fit.V.T @ zt))
    mine = np.log1p(np.maximum(D["r"][t, core], -0.99)) - np.log1p(np.maximum(D["rf"][t] + fitted, -0.99))
    have = D["dY"][t, core]
    ok = np.isfinite(have) & np.isfinite(mine)
    return float(np.max(np.abs(mine[ok] - have[ok])))


def build(D=None):
    t0 = time.time()
    D = D or load()
    T, N = D["x"].shape
    PRIV.mkdir(parents=True, exist_ok=True)
    out = {name: np.lib.format.open_memmap(PRIV / f"{name}.npy.part", "w+", np.float32, (T, N))
           for name in ("r2f", "ldrift", "leak")}
    for a in out.values():
        a[:] = np.nan
    mk = {name: np.full(T, np.nan) for name in ("s20", "s50", "top18", "drift20", "mismatch", "rescorr20")}
    ring = {}                                    # t -> (core, V) for the last FIT_LAG + 1 dates
    for t in range(WIN, T):
        if t % 250 == 0:
            wait_for_memory()
            print(f"  date {t}/{T}  {time.time() - t0:.0f}s", flush=True)
        mk["s20"][t] = recent_share(D, t, 20)
        mk["s50"][t] = recent_share(D, t, 50)
        mk["rescorr20"][t] = rescorr(D, t)
        core = core_of(D, t)
        if len(core) <= K + 1:
            continue
        fit = fit_window(D["x"][t - WIN:t], core, K)
        V = fit.V[:, :K]
        mk["top18"][t] = fit.lam[:K].sum() / len(core)
        out["r2f"][t, core] = (V ** 2) @ fit.lam[:K]
        f50 = fit_window(D["x"][t - 50:t], core, K)
        mk["mismatch"][t] = distance(ortho(V), ortho(f50.V[:, :K]))
        ring[t] = (core, V)
        ring.pop(t - FIT_LAG - 1, None)
        if t - DRIFT_LAG in ring:
            _, Qa, Qb = common(core, V, *ring[t - DRIFT_LAG])
            mk["drift20"][t] = distance(Qa, Qb)
        if t - FIT_LAG in ring:
            both, Qa, Qb = common(core, V, *ring[t - FIT_LAG])
            out["ldrift"][t, both] = loading_move(Qa, Qb)
        if t - FIT_LAG >= 0:
            cols, r2 = leakage(D, t, fit)
            out["leak"][t, cols] = r2
    for name, a in out.items():
        a.flush()
        del a
    out.clear()
    for name in ("r2f", "ldrift", "leak"):
        (PRIV / f"{name}.npy.part").replace(PRIV / f"{name}.npy")
    np.savez(PRIV / "market_B.npz", dates=D["dates"], **mk)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "build"
    D = load()
    if what == "check":
        T = D["x"].shape[0]
        for t in (WIN + 10, T // 2, T - 5):
            print(t, str(D["dates"][t])[:10], "max abs diff", residual_check(D, t), flush=True)
    else:
        build(D)
