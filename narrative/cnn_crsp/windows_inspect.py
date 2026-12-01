"""What the windows look like under each detrending option, before any CNN training on CRSP. Claude, 30 Nov 2026.

No model. Used by make_windows_notebook.py, which writes notebooks/private/cnn_crsp_windows.ipynb (per stock CRSP
spreads, gitignored). Only the aggregate table (aggregates.csv, per option, horizon and sample) is meant for
DESIGN.md; per window rows stay in memory or in outputs/ (private).

Windows: 126 days every 5 days from each stretch's first day (as cnnlib); for a horizon H the fit uses days 1 to
126 - H and the target is scored on the last H days. Options:
  none  demean on the fit days
  v1    least squares line on the fit days, extended over the scored days (cnn_oos v1_fit with 126 - H fit days)
  v2    v1, kept only if the window passes the trend filter (cnn_oos v2_pass: drift cap, consistent half slopes)
  v3    remove the mean daily drift of the 756 days before the window (same stretch), demean on the fit days
phi, the one step OU and random walk errors and the targets (MAE gain, CRPS skill) as cnn_oos._scores.
To protect the test period, the stocks are drawn from the split's train and validation stocks only, and every
window used here ends on or before 2018-12-31.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cnnlib as cl  # noqa: E402

oos = cl.oos
N, STEP = 126, cl.STEP
HS = (5, 10)
OPTIONS = ("none", "v1", "v2", "v3")
NAMES = {"none": "None (demean)", "v1": "V1 (line)", "v2": "V2 (line + trend filter)", "v3": "V3 (pre-window drift)"}
V3_PRE, YEAR = 756, oos.YEAR
LAST_DAY = np.datetime64("2018-12-31")
TEN_YEARS = 2520                       # trading days with a residual
PRE_END = np.datetime64("2014-12-31")  # the drift and calm picks use only days up to here
SEED_PICK, SEED_SAMPLE, SEED_BOOT = 0, 1, 0
VOL_WIN, SIG_PRE = 20, 252
PRIVATE = cl.PRIVATE / "inspect"


# ---------------------------------------------------------------- data and picks
def stock_split(ids, seed: int = 42) -> dict:
    """The stock part of cnnlib.split_of: sorted unique ids, shuffled with seed 42, 80/10/10."""
    u = np.unique(ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    n = len(u)
    return {"train": set(u[:int(0.8 * n)]), "val": set(u[int(0.8 * n):int(0.9 * n)]), "test": set(u[int(0.9 * n):])}


def load(n_sample=200) -> dict:
    """Reads the residual file once, makes the picks (n_sample None: all train and validation stocks), keeps only the picked stocks' residuals, frees the rest."""
    from residual_reversion.config import OUT_DIR
    d = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    dates = d.index.values.astype("datetime64[D]")
    perm = np.asarray(d.columns).astype(np.int64)
    V = d.values                                        # float32
    del d
    T = len(dates)
    fin = np.isfinite(V)
    sq, cnt = np.zeros(T), fin.sum(1)
    for a in range(0, T, 500):                          # in row blocks, to keep the peak small
        b = V[a:a + 500]
        sq[a:a + 500] = np.nansum(b.astype(np.float64) ** 2, 1)
    cs, cc = np.r_[0.0, np.cumsum(sq)], np.r_[0, np.cumsum(cnt)]
    t = np.arange(VOL_WIN - 1, T)
    mvol = np.full(T, np.nan)
    mvol[t] = np.sqrt((cs[t + 1] - cs[t + 1 - VOL_WIN]) / np.maximum(cc[t + 1] - cc[t + 1 - VOL_WIN], 1))
    has_win = np.array([len(cl.stretches(fin[:, j])) > 0 for j in range(len(perm))])
    days = fin.sum(0)
    split = stock_split(perm[has_win])
    trval = np.isin(perm, list(split["train"] | split["val"]))
    pool = trval & (days >= TEN_YEARS)
    picks = np.sort(np.random.default_rng(SEED_PICK).choice(perm[pool], 4, replace=False))
    # drift and calm: pre-2015 days only, among the pool without the 4 picks, at least 756 such days
    cand = np.flatnonzero(pool & ~np.isin(perm, picks))
    pre = dates <= PRE_END
    P = V[pre][:, cand].astype(np.float64)
    n_pre = np.isfinite(P).sum(0)
    ok = n_pre >= V3_PRE
    with np.errstate(invalid="ignore", divide="ignore"):
        m, s = np.nanmean(P, 0), np.nanstd(P, 0, ddof=1)
        tdrift = np.abs(m) / s * np.sqrt(n_pre)
    del P
    i_drift = np.flatnonzero(ok)[np.nanargmax(tdrift[ok])]
    ok_calm = ok.copy()
    ok_calm[i_drift] = False
    i_calm = np.flatnonzero(ok_calm)[np.nanargmin(s[ok_calm])]
    drift, calm = int(perm[cand[i_drift]]), int(perm[cand[i_calm]])
    others = perm[has_win & trval & ~np.isin(perm, picks)]
    if n_sample is None:                                # every other train and validation stock with a window
        sample = np.sort(others)
    else:
        sample = np.sort(np.random.default_rng(SEED_SAMPLE).choice(others, n_sample, replace=False))
    keep = np.unique(np.r_[picks, [drift, calm], sample])
    col = {p: j for j, p in enumerate(perm)}
    series = {int(p): V[:, col[p]].astype(np.float64) for p in keep}
    info = {"stocks_total": len(perm), "stocks_with_windows": int(has_win.sum()),
            "train_val_stocks": int((has_win & trval).sum()), "pool_10y": int(pool.sum()),
            "drift_t": float(tdrift[i_drift]), "drift_mean_bp": float(m[i_drift] * 1e4),
            "drift_sd_bp": float(s[i_drift] * 1e4), "calm_sd_bp": float(s[i_calm] * 1e4),
            "pre_candidates": int(ok.sum())}
    del V, fin
    return {"dates": dates, "series": series, "mvol": mvol, "picks": [int(p) for p in picks], "drift": drift,
            "calm": calm, "sample": [int(p) for p in sample], "info": info}


# ---------------------------------------------------------------- fits
def fit(W: np.ndarray, H: int, option: str, mu=None) -> dict:
    """One option on windows W (n, 126): the fitted level or line ('base', over all 126 days), the detrended
    Y = W - base, phi on the fit days, the targets on the last H days, V1's slope and t statistic."""
    M = N - H
    k = np.arange(N, dtype=float)
    out = {}
    if option == "none":
        base = np.repeat(W[:, :M].mean(1)[:, None], N, 1)
    elif option == "v1":
        Tc = np.arange(M, dtype=float) - (M - 1) / 2.0
        den = np.sum(Tc ** 2)
        c, slope = W[:, :M].mean(1), W[:, :M] @ Tc / den
        base = c[:, None] + slope[:, None] * (k - (M - 1) / 2.0)[None, :]
        R = W - base
        sse = np.sum(R[:, :M] ** 2, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["tstat"] = np.where(sse > 0, slope / np.sqrt(sse / (M - 2) / den), 0.0)
        out["slope"] = slope
        base = base + R[:, :M].mean(1)[:, None]          # 0 up to rounding; as v1_fit
    elif option == "v3":
        Z = W - mu[:, None] * k[None, :]
        base = mu[:, None] * k[None, :] + Z[:, :M].mean(1)[:, None]
    else:
        raise ValueError(option)
    Y = W - base
    y0, y1 = Y[:, :M - 1], Y[:, 1:M]
    d0 = np.sum(y0 ** 2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.clip(np.sum(y0 * y1, 1) / d0, *oos.PHI_CLIP)
    sc = oos._scores(Y[:, :M], Y[:, M - 1:N - 1], Y[:, M:], phi)
    ok = np.isfinite(W).all(1) & (d0 >= 1e-14)
    if option == "v3":
        ok &= np.isfinite(mu)
    return {**out, **sc, "phi": phi, "base": base, "Y": Y, "ok": ok}


def v2_pass(V: np.ndarray, slope: np.ndarray, mu_pre: np.ndarray) -> np.ndarray:
    """cnn_oos.v2_pass on fit days V (n, 126 - H): the half split is at half the fit days (53 of 106 in run 1)."""
    M = V.shape[1]
    halves = []
    for a, b in ((0, M // 2), (M // 2, M)):
        t = np.arange(b - a, dtype=float)
        t -= t.mean()
        halves.append(V[:, a:b] @ t / np.sum(t ** 2))
    s1, s2 = halves
    cap = np.minimum(oos.V2_CAP, oos.V2_MULT * np.abs(mu_pre) * YEAR)
    big, small = np.maximum(np.abs(s1), np.abs(s2)), np.minimum(np.abs(s1), np.abs(s2))
    with np.errstate(divide="ignore", invalid="ignore"):
        consistent = (np.sign(s1) == np.sign(s2)) & (big <= oos.V2_RATIO * small)
    return np.isfinite(mu_pre) & (np.abs(slope) * YEAR <= cap) & consistent


def drifts(X: np.ndarray, starts: np.ndarray):
    """V3's drift (756 days before the window) and V2's (from the stretch's first day; at least 252 days)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mu3 = np.where(starts >= V3_PRE, (X[starts] - X[np.maximum(starts - V3_PRE, 0)]) / V3_PRE, np.nan)
        mu_pre = np.where(starts >= oos.V2_PRE_MIN, (X[starts] - X[0]) / np.maximum(starts, 1), np.nan)
    return mu3, mu_pre


def window_stats(X: np.ndarray, starts: np.ndarray, H: int) -> dict:
    M = N - H
    W = X[starts[:, None] + np.arange(N)[None, :]]
    mu3, mu_pre = drifts(X, starts)
    f = {o: fit(W, H, o, mu3) for o in ("none", "v1", "v3")}
    out = {"tabs": np.abs(f["v1"]["tstat"]), "sd_fit": np.diff(W[:, :M], axis=1).std(1),
           "v2_hist": np.isfinite(mu_pre), "v2_pass": v2_pass(W[:, :M], f["v1"]["slope"], mu_pre) & f["v1"]["ok"]}
    for o, r in f.items():
        for q in ("phi", "crps", "mae", "ok"):
            out[f"{o}_{q}"] = r[q]
    return out


def stock_windows(sid: int, dates: np.ndarray, inc: np.ndarray, sample: str, H: int) -> pd.DataFrame:
    parts = []
    for s, L in cl.stretches(np.isfinite(inc)):
        X = np.cumsum(cl.transform(inc[s:s + L], sample, (sid, int(s))))
        d = dates[s:s + L]
        starts = np.arange(0, L - N + 1, STEP)
        starts = starts[d[starts + N - 1] <= LAST_DAY]
        if len(starts):
            w = window_stats(X, starts, H)
            parts.append(pd.DataFrame({"sid": sid, "s0": s, "start": starts, "d1": d[starts], **w}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def all_windows(data: dict, stocks) -> pd.DataFrame:
    out = []
    for sample in ("real", "sign_flip"):
        for H in HS:
            for p in stocks:
                w = stock_windows(p, data["dates"], data["series"][p], sample, H)
                if len(w):
                    out.append(w.assign(sample=sample, H=H))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- aggregates
def option_mask(g: pd.DataFrame, o: str) -> np.ndarray:
    return (g["v1_ok"] & g["v2_pass"]).values if o == "v2" else g[f"{o}_ok"].values


def src(o: str) -> str:
    return "v1" if o == "v2" else o


def r2_trend(y: np.ndarray, t: np.ndarray) -> float:
    """Share of the (winsorized) target's variance explained by |t_b| and |t_b|^2 (least squares)."""
    A = np.c_[np.ones_like(t), t, t ** 2]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    return 1 - r.var() / y.var()


def winsor_bounds(df: pd.DataFrame, H: int, o: str):
    """1st and 99th percentiles of the target over real and null together (both get the same bounds)."""
    g = df[df.H == H]
    v = g[f"{src(o)}_crps"].values[option_mask(g, o)]
    return np.nanpercentile(v, [1, 99])


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for H in HS:
        for o in OPTIONS:
            lo, hi = winsor_bounds(df, H, o)
            for sample in ("real", "sign_flip"):
                g = df[(df.H == H) & (df["sample"] == sample)]
                m = option_mask(g, o)
                phi, crps, mae, t = (g[c].values[m] for c in (f"{src(o)}_phi", f"{src(o)}_crps", f"{src(o)}_mae", "tabs"))
                cw = np.clip(crps, lo, hi)
                r = {"H": H, "option": o, "sample": sample, "windows_all": len(g), "windows_kept": int(m.sum()),
                     "kept_share": m.mean(), "stocks": g.sid[m].nunique(),
                     "phi_median": np.median(phi), "phi_q10": np.quantile(phi, 0.1), "phi_q90": np.quantile(phi, 0.9),
                     "phi_at_cap": np.mean(phi >= oos.PHI_CLIP[1]),
                     "crps_mean": crps.mean(), "crps_mean_w": cw.mean(), "crps_median": np.median(crps),
                     "crps_pos": np.mean(crps > 0), "mae_pos": np.mean(mae > 0), "r2_trend": r2_trend(cw, t)}
                if o == "v2":
                    h = g.v2_hist.values
                    r["v2_pass_rate"] = g.v2_pass.values[h].mean()
                    r["v2_hist_share"] = h.mean()
                rows.append(r)
    return pd.DataFrame(rows)


def real_minus_null(df: pd.DataFrame, B: int = 1000) -> pd.DataFrame:
    """Real minus sign flip in the winsorized mean target, the share of target > 0 and the share where OU beats the
    random walk (MAE), with 90% intervals from a bootstrap over stocks (real and null drawn with the same stocks)."""
    rng = np.random.default_rng(SEED_BOOT)
    stocks = np.sort(df.sid.unique())
    draws = rng.integers(0, len(stocks), (B, len(stocks)))
    rows = []
    for H in HS:
        for o in OPTIONS:
            lo, hi = winsor_bounds(df, H, o)
            sums = {}
            for sample in ("real", "sign_flip"):
                g = df[(df.H == H) & (df["sample"] == sample)]
                m = option_mask(g, o)
                q = pd.DataFrame({"sid": g.sid.values[m], "n": 1.0,
                                  "cw": np.clip(g[f"{src(o)}_crps"].values[m], lo, hi),
                                  "cpos": (g[f"{src(o)}_crps"].values[m] > 0).astype(float),
                                  "mpos": (g[f"{src(o)}_mae"].values[m] > 0).astype(float)})
                sums[sample] = q.groupby("sid").sum().reindex(stocks, fill_value=0.0)
            for stat in ("cw", "cpos", "mpos"):
                def diff(idx):
                    a, b = sums["real"].iloc[idx], sums["sign_flip"].iloc[idx]
                    return a[stat].sum() / a.n.sum() - b[stat].sum() / b.n.sum()
                full = diff(np.arange(len(stocks)))
                bs = np.array([diff(i) for i in draws])
                lo90, hi90 = np.quantile(bs, [0.05, 0.95])
                rows.append({"H": H, "option": o, "stat": {"cw": "crps_mean_w", "cpos": "crps_pos", "mpos": "mae_pos"}[stat],
                             "real_minus_null": full, "lo90": lo90, "hi90": hi90})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- single windows, for the figures
def detail(data: dict, sid: int, s0: int, start: int, H: int = 5) -> dict:
    """Everything the panels need for one window: dates, W, each option's fit, V2's pass, the inputs."""
    inc = data["series"][sid]
    L = next(L for s, L in cl.stretches(np.isfinite(inc)) if s == s0)
    X = np.cumsum(inc[s0:s0 + L])
    st = np.array([start])
    W = X[start:start + N][None, :]
    mu3, mu_pre = drifts(X, st)
    f = {o: fit(W, H, o, mu3) for o in ("none", "v1", "v3")}
    M = N - H
    p2 = bool(v2_pass(W[:, :M], f["v1"]["slope"], mu_pre)[0] & f["v1"]["ok"][0])
    a = max(start - SIG_PRE, 0)
    sig_pre = np.diff(X[a:start + 1]).std(ddof=1)
    g0 = s0 + start
    mv = data["mvol"]
    return {"sid": sid, "dates": data["dates"][g0:g0 + N], "W": W[0], "fits": f, "v2_pass": p2, "mu3": mu3[0],
            "mu_pre": mu_pre[0], "H": H, "sig_pre": sig_pre, "sig_pre_days": start - a,
            "mvol": mv[g0:g0 + N], "mvol_pre": np.nanmean(mv[max(g0 - SIG_PRE, 0):g0])}


def pick_examples(df: pd.DataFrame, shown) -> dict:
    """Two calm, two volatile and two strongly drifting windows among the shown stocks (real, H = 5, windows with
    the 756 day history V3 needs): lowest and highest sd of the daily moves on the fit days, highest |t_b|; each
    pair from two different stocks, no window used twice."""
    g = df[(df["sample"] == "real") & (df.H == 5) & df.sid.isin(shown) & df.v3_ok & df.v1_ok].copy()
    used, out = set(), {}
    for kind, key, asc in (("calm", "sd_fit", True), ("volatile", "sd_fit", False), ("drift", "tabs", False)):
        chosen, sids = [], set()
        for _, r in g.sort_values(key, ascending=asc).iterrows():
            k = (r.sid, r.s0, r.start)
            if r.sid in sids or k in used:
                continue
            chosen.append(k)
            sids.add(r.sid)
            used.add(k)
            if len(chosen) == 2:
                break
        out[kind] = chosen
    return out


def fake_data(n: int = 12, seed: int = 5) -> dict:
    """A small synthetic stand in for load(), to check the notebook's code without CRSP (make_windows_notebook --check)."""
    rng = np.random.default_rng(seed)
    dates = np.arange(np.datetime64("1999-01-04"), np.datetime64("2025-12-31"), dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)]
    T = len(dates)
    series = {}
    for i in range(n):
        x = rng.standard_normal(T) * 0.015 * rng.uniform(0.5, 2) + rng.normal(0, 3e-4)
        a = rng.integers(0, 2000)
        x[:a] = np.nan
        if i % 3 == 0:
            x[a + 3000:a + 3040] = np.nan
        series[1000 + i] = x
    mvol = pd.Series(np.nanmean(np.vstack(list(series.values())) ** 2, 0)).rolling(VOL_WIN).mean().pow(0.5).values
    ids = sorted(series)
    return {"dates": dates, "series": series, "mvol": mvol, "picks": ids[:4], "drift": ids[4], "calm": ids[5],
            "sample": ids[6:], "info": {"stocks_total": n, "stocks_with_windows": n, "train_val_stocks": n,
                                        "pool_10y": n, "drift_t": 0.0, "drift_mean_bp": 0.0, "drift_sd_bp": 0.0,
                                        "calm_sd_bp": 0.0, "pre_candidates": n}}


def half_life(phi: float) -> float:
    return np.log(2) / -np.log(phi) if 0 < phi < 1 else np.inf
