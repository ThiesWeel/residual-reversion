"""Is detrending forced? Where the drift in a cumulative residual comes from, and what it does.

Written by Claude, on your idea (detrending is needed, narrative section 1 layer 2 and section 8).
Uses the package unchanged: synthetic.simulate_market, factor_residuals.fit_window and
two_stage_residuals, and narrative/detrend.py. All outputs are aggregates (trend_*.csv).

Parts
  T0  what the generator can do (generator_report); a wrapper simulate() adds what it lacks
      (a factor mean, a planted alpha) without changing the package
  T1  synthetic: spurious drift from estimating the residualization, against an oracle
  T2  synthetic: what no trend, a fitted trend and demeaned returns do to phi
  T3  CRSP: are the window trends larger than noise? (sign flip and random walk nulls)
  T4  CRSP: lagged loadings against loadings estimated inside the window
  T5  every fix is a form of detrending (algebra below, numbers on CRSP windows)
  T6  estimating the residualization bias without knowing beta_t: residual on factors, the
      aggregate excess, the fingerprint, and the calibration of T1's loading drift

Why no trend t-statistic. The usual t-statistic of a time trend fitted to a cumulated series is
invalid as evidence: the deviations around the line are strongly autocorrelated, so the
regression is spurious (Phillips 1986; Durlauf and Phillips 1988) and |t| > 2 in most windows of a
pure random walk (83% at W = 60, 89% at W = 126, see the D1 answer in notebook_plans.md). Here the
fitted slope is compared with its distribution under explicit nulls instead.

The slope. For a window of W cumulated residuals Y_1 .. Y_W, gamma is the least squares slope
of Y on time (the first stage of the D1 (c) fit). Its scale is made comparable across stocks by
dividing by the window's daily residual standard deviation sigma: z_gamma = gamma / sigma.

T5, the algebra. Let e_1 .. e_W be the daily residuals of a window, Y_j = e_1 + ... + e_j (Y_0 = 0),
and ebar = Y_W / W their mean.
  (1) Demeaned returns. Cumulating e_s - ebar gives
        Ytil_j = sum_{s<=j} (e_s - ebar) = Y_j - (j / W) Y_W,
      the spread minus the straight line through its two endpoints (0, Y_0) and (W, Y_W). So
      demeaning the returns is detrending the levels, with a line fixed by the endpoints rather
      than fitted by least squares.
  (2) An intercept in the returns regression (Avellaneda and Lee). Regressing the stock's return
      on [1, f] over the window leaves residuals that sum to zero, so their cumulative sum ends
      where it starts: Y_W = Y_0. By (1) that is the same as cumulating demeaned residuals of the
      regression without intercept (with the loadings of the centered regression): again the
      spread minus the line through its endpoints.
  (3) A trend in the fit, Y_t = a + b t + phi Y_{t-1}, or a local line removed first (D1), takes
      out a line fitted to all W points instead of the two endpoints.
  So all three remove a straight line from the window; they differ only in which line.

  python narrative/trend_analysis.py t0|t1|t2|t3|t4|t6d|all
"""
import argparse
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import detrend
from residual_reversion import synthetic
from residual_reversion.dependence import window_ou
from residual_reversion.factor_residuals import fit_window, two_stage_residuals
from residual_reversion.universe import Panel

OUT = HERE.parent / "results" / "narrative"
W = 60


# ── T0 ────────────────────────────────────────────────────────────────────────

def generator_report() -> pd.DataFrame:
    sig = inspect.signature(synthetic.simulate_market)
    src = inspect.getsource(synthetic.simulate_market)
    rows = [
        {"switch": "(a) loadings that drift over time", "in_simulate_market": "loading_drift" in sig.parameters,
         "how": "loading_drift: daily sd of a random walk in each nonzero loading (default 0, no drift)"},
        {"switch": "(b) factor returns with a non-zero mean", "in_simulate_market": "mean" in str(sig),
         "how": "not available: f = standard normal times the factor vols, mean zero; added by "
                "narrative/trend_analysis.simulate(factor_mean=...), which adds B_t mu to the returns"},
        {"switch": "(c) residualization through estimated (PCA) factors", "in_simulate_market": "pca" in src.lower(),
         "how": "not a generator task: the generator returns the true idiosyncratic part (idio), and the "
                "panel goes through the pipeline's own two_stage_residuals (PCA) or, as a control, a rolling "
                "regression on the true factors (narrative/trend_analysis.residualize)"},
    ]
    return pd.DataFrame(rows)


def simulate(T=1500, N=300, n_industries=10, n_style=3, b=0.9, loading_drift=0.0, factor_mean=0.0,
             alpha=0.0, alpha_share=0.0, seed=0):
    """simulate_market with pure OU residuals (ou_share = 1, zero drift), plus two switches it lacks.

    factor_mean: each factor's daily mean as a multiple of its daily vol (0 = the package default).
    alpha, alpha_share: a true drift alpha per day added to the residual of the first share of stocks.
    Returns (panel, true residual u (T, N), factor returns (T, K), loadings (T, N, K), alpha stocks).
    """
    m = synthetic.simulate_market(T=T, N=N, n_industries=n_industries, n_style=n_style, ou_share=1.0, b=b,
                                  loading_drift=loading_drift, seed=seed)
    f = m.factors.values.copy()
    B = m.loadings
    x = m.panel.ret.values - m.panel.rf.values[:, None]
    u = m.idio.values.copy()
    if factor_mean:
        mu = factor_mean * f.std(0)
        f = f + mu
        x = x + np.einsum("tnk,k->tn", B, mu)
    has_alpha = np.arange(N) < int(round(alpha_share * N))
    if alpha:
        u[:, has_alpha] += alpha
        x[:, has_alpha] += alpha
    ret = pd.DataFrame(x + m.panel.rf.values[:, None], m.panel.ret.index, m.panel.ret.columns)
    market = pd.Series(f[:, 0] + m.panel.rf.values, m.panel.ret.index)
    panel = Panel(ret, m.panel.eligible, m.panel.industry, m.panel.rf, market, m.panel.cap)
    return panel, u, f, B, has_alpha


def residualize(panel: Panel, f: np.ndarray, how: str, k: int | None = None, window: int = 252) -> np.ndarray:
    """Residual returns (T, N), NaN before the first full window.

    true_factors  rolling OLS of each stock's excess return on [1, f] over the past `window` days,
                  residual x_t - a - beta' f_t (loadings estimated, factors true)
    pca           the pipeline: two_stage_residuals with k factors (loadings and factors estimated)
    """
    x = panel.ret.values - panel.rf.values[:, None]
    if how == "pca":
        return two_stage_residuals(panel, k)[0].values.astype(np.float64)
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in range(window, T):
        A = np.column_stack([np.ones(window), f[t - window:t]])
        coef = np.linalg.solve(A.T @ A, A.T @ x[t - window:t])
        out[t] = x[t] - np.r_[1.0, f[t]] @ coef
    return out


# ── window statistics ─────────────────────────────────────────────────────────

def window_stats(e: np.ndarray, starts=None, w: int = W, step: int = 20) -> pd.DataFrame:
    """Per stock and window: the mean daily residual, sigma, the slope gamma of the cumulated window and
    phi from three fits (no trend, the D1 (c) trend, demeaned returns). e (T, N) residual returns."""
    T, N = e.shape
    first = np.flatnonzero(np.isfinite(e).all(1))
    starts = np.arange(first[0], T - w + 1, step) if starts is None else starts
    rows = []
    for s in starts:
        blk = e[s:s + w]
        ok = np.isfinite(blk).all(0)
        blk = blk[:, ok]
        if blk.shape[1] == 0:
            continue
        sig = blk.std(0, ddof=1)
        loc = detrend.window_ou_detrended(blk, trend="local")
        rows.append(pd.DataFrame({
            "start": s, "stock": np.flatnonzero(ok), "mean": blk.mean(0), "sigma": sig,
            "gamma": loc["trend"], "z_gamma": loc["trend"] / sig, "z_drift": blk.sum(0) / (sig * np.sqrt(w)),
            "phi_none": window_ou(blk)["b"], "phi_trend": loc["phi"],
            "phi_demeaned": window_ou(blk - blk.mean(0))["b"]}))
    return pd.concat(rows, ignore_index=True)


def admissible(phi: np.ndarray, w: int = W) -> np.ndarray:
    """As dependence.window_ou: 0 < phi < 1 and mean reversion time -1 / ln phi below W / 2."""
    ok = (phi > 0) & (phi < 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ok & (-1.0 / np.log(np.where(ok, phi, 0.5)) < w / 2)


# ── T1 and T2 ─────────────────────────────────────────────────────────────────

def t1(calibrated_drift: float, fast_factor: float = 2.0, T=1500, N=300, seed=0, alpha=0.0005) -> tuple:
    grid, keep = [], {}
    for drift_name, drift in (("off", 0.0), ("calibrated", calibrated_drift), ("fast", fast_factor * calibrated_drift)):
        for mean_name, fm in (("zero", 0.0), ("positive", 0.03)):
            panel, u, f, B, _ = simulate(T=T, N=N, loading_drift=drift, factor_mean=fm, seed=seed)
            K = f.shape[1]
            orc = window_stats(np.where(np.arange(T)[:, None] >= 252, u, np.nan))
            for how in ("true_factors", "pca"):
                est = window_stats(residualize(panel, f, how, k=K))
                grid.append(summarize_t1(est, orc, drift_name, drift, mean_name, how))
                keep[(drift_name, mean_name, how)] = est
            keep[(drift_name, mean_name, "oracle")] = orc
    # one setting with a planted alpha on 20% of the stocks
    panel, u, f, B, has = simulate(T=T, N=N, loading_drift=calibrated_drift, factor_mean=0.03,
                                   alpha=alpha, alpha_share=0.2, seed=seed)
    orc = window_stats(np.where(np.arange(T)[:, None] >= 252, u, np.nan))
    est = window_stats(residualize(panel, f, "pca", k=f.shape[1]))
    alpha_rows = []
    for name, s in (("oracle", orc), ("pca", est)):
        s = s.assign(alpha_stock=has[s.stock])
        for a, g in s.groupby("alpha_stock"):
            pers = g.sort_values(["stock", "start"]).groupby("stock").z_gamma.apply(
                lambda v: np.corrcoef(v.values[:-1], v.values[1:])[0, 1] if len(v) > 2 else np.nan).mean()
            alpha_rows.append({"residual": name, "alpha_stock": bool(a), "alpha_per_day": alpha if a else 0.0,
                               "mean_daily_residual": g["mean"].mean(), "mean_gamma": g.gamma.mean(),
                               "sd_z_gamma": g.z_gamma.std(), "persistence_z_gamma_next_window": pers})
    return pd.DataFrame(grid), pd.DataFrame(alpha_rows), keep


def summarize_t1(est, orc, drift_name, drift, mean_name, how) -> dict:
    j = est.merge(orc, on=["start", "stock"], suffixes=("", "_oracle"))
    leak = j.gamma - j.gamma_oracle
    return {"loading_drift": drift_name, "loading_drift_daily_sd": drift, "factor_mean": mean_name,
            "residualization": how, "windows": len(j),
            "sd_gamma": j.gamma.std(), "sd_gamma_oracle": j.gamma_oracle.std(),
            "spurious_sd_gamma": np.sqrt(max(j.gamma.var() - j.gamma_oracle.var(), 0.0)),
            "sd_gamma_minus_oracle": leak.std(), "mean_gamma": j.gamma.mean(), "mean_gamma_oracle": j.gamma_oracle.mean(),
            "sd_window_mean": j["mean"].std(), "sd_window_mean_oracle": j["mean_oracle"].std(),
            "var_ratio_z_gamma": j.z_gamma.var() / j.z_gamma_oracle.var()}


def t2(keep: dict, b: float = 0.9, n_rw: int = 20000, seed=1) -> pd.DataFrame:
    rows = []
    for key in (("calibrated", "positive", "pca"), ("calibrated", "positive", "oracle"), ("off", "zero", "oracle")):
        s = keep[key]
        for fit in ("none", "trend", "demeaned"):
            p = s[f"phi_{fit}"]
            rows.append({"data": "/".join(key), "true_phi": b, "fit": fit, "windows": len(p), "mean_phi": p.mean(),
                         "bias": p.mean() - b, "sd_phi": p.std(), "rmse": np.sqrt(((p - b) ** 2).mean()),
                         "share_admissible": admissible(p.values).mean()})
    rw = np.random.default_rng(seed).standard_normal((W, n_rw))
    loc = detrend.window_ou_detrended(rw, trend="local")
    for fit, p in (("none", window_ou(rw)["b"]), ("trend", loc["phi"]), ("demeaned", window_ou(rw - rw.mean(0))["b"])):
        rows.append({"data": "pure random walk", "true_phi": 1.0, "fit": fit, "windows": n_rw, "mean_phi": p.mean(),
                     "bias": p.mean() - 1.0, "sd_phi": p.std(), "rmse": np.sqrt(((p - 1) ** 2).mean()),
                     "share_admissible": admissible(p).mean()})
    return pd.DataFrame(rows)


# ── CRSP ──────────────────────────────────────────────────────────────────────

def load_crsp(need_x: bool = True):
    from residual_reversion.config import OUT_DIR
    dYdf = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    dY = dYdf.values.astype(np.float64)
    if not need_x:
        return dYdf.index, None, None, None, dY
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    x = p["ret"].values - p["rf"].values[:, None]
    mkt = (p["market"] - p["rf"]).values
    return p["ret"].index, x, mkt, p["eligible"].values, dY


def month_ends(dates, every: int = 1):
    me = np.flatnonzero(np.r_[dates.month[1:] != dates.month[:-1], True])
    return me[::every]


def flip(a: np.ndarray, seed: int) -> np.ndarray:
    return a * np.where(np.random.default_rng(seed).random(a.shape) < 0.5, -1.0, 1.0)


def crsp_windows(dates, dY, w=W, every=1, seed=7):
    """T3: z_gamma and z_drift of every complete stock window ending at a month end, real and sign flipped."""
    rows = []
    for tau in month_ends(dates, every):
        if tau - w + 1 < 0:
            continue
        blk = dY[tau - w + 1:tau + 1]
        ok = np.isfinite(blk).all(0)
        if ok.sum() < 50:
            continue
        blk = blk[:, ok]
        for kind, b in (("real", blk), ("sign_flip", flip(blk, seed + tau))):
            sig = b.std(0, ddof=1)
            loc = detrend.window_ou_detrended(b, trend="local")
            rows.append(pd.DataFrame({"date": dates[tau], "kind": kind, "stock": np.flatnonzero(ok),
                                      "z_gamma": loc["trend"] / sig, "z_drift": b.sum(0) / (sig * np.sqrt(w))}))
    rw = np.random.default_rng(seed).standard_normal((w, 200000))
    rows.append(pd.DataFrame({"date": pd.NaT, "kind": "random_walk", "stock": -1,
                              "z_gamma": detrend.window_ou_detrended(rw, trend="local")["trend"] / rw.std(0, ddof=1),
                              "z_drift": rw.sum(0) / (rw.std(0, ddof=1) * np.sqrt(w))}))
    return pd.concat(rows, ignore_index=True)


def excess_share(t: pd.DataFrame, col: str, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Share of windows with |col| above the 95th percentile of each null, with a bootstrap over months."""
    real = t[t.kind == "real"]
    rows = []
    for null in ("sign_flip", "random_walk"):
        q95 = np.quantile(np.abs(t[t.kind == null][col]), 0.95)
        for kind in ("real", "sign_flip"):
            s = t[t.kind == kind]
            hit = (np.abs(s[col]) > q95).groupby(s.date).agg(["sum", "size"])
            rng = np.random.default_rng(seed)
            boot = []
            for _ in range(n_boot):
                i = rng.integers(0, len(hit), len(hit))
                boot.append(hit["sum"].values[i].sum() / hit["size"].values[i].sum())
            rows.append({"stat": col, "data": kind, "null": null, "null_q95_abs": q95,
                         "share_above": hit["sum"].sum() / hit["size"].sum(),
                         "lo90": np.percentile(boot, 5), "hi90": np.percentile(boot, 95),
                         "var_ratio_vs_null": s[col].var() / t[t.kind == null][col].var(), "windows": len(s)})
    for kind in ("real", "sign_flip", "random_walk"):
        s = t[t.kind == kind][col]
        rows.append({"stat": col, "data": kind, "null": "quantiles", **{f"q{q:02d}": np.quantile(s, q / 100)
                                                                       for q in (1, 5, 25, 50, 75, 95, 99)}})
    return pd.DataFrame(rows)


def fixed_basis_windows(dates, x, mkt, elig, dY, w=W, every=3, k=18, est=252):
    """T4, T5, T6: for month ends every `every` months, rebuild the pipeline's factor basis on the 252
    days before the window (fit_window), hold it fixed over the window, and return per window the
    pieces needed: residuals with lagged loadings, with in-window loadings (with and without an
    intercept), the pipeline's own residuals, factor returns, the market, and the stocks' prior betas."""
    out = []
    T, N = x.shape
    fin = np.isfinite(x)
    cnt = np.vstack([np.zeros(N, int), np.cumsum(fin, 0)])
    for tau in month_ends(dates, every):
        s0 = tau - w + 1
        if s0 - est < 0:
            continue
        core = np.flatnonzero(elig[s0] & (cnt[s0] - cnt[s0 - est] == est) & (cnt[tau + 1] - cnt[s0] == w)
                              & np.isfinite(dY[s0:tau + 1]).all(0))
        if len(core) < 100:
            continue
        fit = fit_window(x[s0 - est:s0], core, k)
        Z = (x[s0:tau + 1, core] - fit.m) / fit.s
        F = Z @ fit.V                                                     # (w, k) factor returns
        lagged = x[s0:tau + 1, core] - fit.m - fit.s * (F @ fit.V.T)      # pipeline formula, fixed basis
        Xw = x[s0:tau + 1, core]
        c0 = np.linalg.lstsq(F, Xw, rcond=None)[0]
        inwin = Xw - F @ c0
        A = np.column_stack([np.ones(w), F])
        inwin_c = Xw - A @ np.linalg.lstsq(A, Xw, rcond=None)[0]
        mk = mkt[s0 - est:s0]
        xe = x[s0 - est:s0, core]
        beta = ((xe - xe.mean(0)) * (mk - mk.mean())[:, None]).sum(0) / ((mk - mk.mean()) ** 2).sum()
        out.append({"date": dates[tau], "core": core, "lagged": lagged, "in_window": inwin,
                    "in_window_intercept": inwin_c, "pipeline": dY[s0:tau + 1, core], "F": F,
                    "load": fit.s[:, None] * fit.V, "mkt": mkt[s0:tau + 1], "beta": beta})
    return out


def t4_t5(wins, seed=11) -> tuple:
    rows, phis = [], []
    for i, wd in enumerate(wins):
        for ver in ("pipeline", "lagged", "in_window", "in_window_intercept"):
            for kind in ("real", "sign_flip"):
                e = wd[ver] if kind == "real" else flip(wd[ver], seed + i)
                sig = e.std(0, ddof=1)
                loc = detrend.window_ou_detrended(e, trend="local")
                rows.append(pd.DataFrame({"date": wd["date"], "version": ver, "kind": kind,
                                          "z_gamma": loc["trend"] / sig, "z_drift": e.sum(0) / (sig * np.sqrt(len(e)))}))
        lag = wd["lagged"]
        phis.append(pd.DataFrame({
            "date": wd["date"],
            "phi_trend": detrend.window_ou_detrended(lag, trend="local")["phi"],
            "phi_demeaned": window_ou(lag - lag.mean(0))["b"],
            "phi_in_window": window_ou(wd["in_window"])["b"],
            "phi_in_window_intercept": window_ou(wd["in_window_intercept"])["b"],
            "phi_none": window_ou(lag)["b"]}))
    z = pd.concat(rows, ignore_index=True)
    res = []
    for ver, g in z.groupby("version"):
        for col in ("z_gamma", "z_drift"):
            q95 = np.quantile(np.abs(g[g.kind == "sign_flip"][col]), 0.95)
            r = g[g.kind == "real"][col]
            hit = (np.abs(r) > q95).groupby(g[g.kind == "real"].date).agg(["sum", "size"])
            boot = []
            rng = np.random.default_rng(0)
            for _ in range(500):
                j = rng.integers(0, len(hit), len(hit))
                boot.append(hit["sum"].values[j].sum() / hit["size"].values[j].sum())
            res.append({"version": ver, "stat": col, "windows": len(r), "share_above_flip_q95": (np.abs(r) > q95).mean(),
                        "lo90": np.percentile(boot, 5), "hi90": np.percentile(boot, 95),
                        "excess_share": (np.abs(r) > q95).mean() - 0.05,
                        "var_ratio_vs_flip": r.var() / g[g.kind == "sign_flip"][col].var()})
    p = pd.concat(phis, ignore_index=True)
    pairs = []
    for a, b in (("phi_trend", "phi_demeaned"), ("phi_trend", "phi_in_window"), ("phi_demeaned", "phi_in_window"),
                 ("phi_trend", "phi_in_window_intercept"), ("phi_demeaned", "phi_in_window_intercept"),
                 ("phi_none", "phi_trend")):
        pairs.append({"a": a, "b": b, "windows": len(p), "corr": p[[a, b]].corr().iloc[0, 1],
                      "mean_diff_a_minus_b": (p[a] - p[b]).mean(), "mean_a": p[a].mean(), "mean_b": p[b].mean()})
    return pd.DataFrame(res), pd.DataFrame(pairs)


def cluster_ols(y, X, groups):
    """OLS with standard errors clustered by group (e.g. the window date)."""
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        m = groups == g
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    G = len(np.unique(groups))
    V = XtX_inv @ meat @ XtX_inv * G / max(G - 1, 1)
    return b, np.sqrt(np.diag(V))


def t6(wins, seed=21) -> tuple:
    """T6a residual on a few factors, T6b aggregate drift excess, T6c the fingerprint."""
    a_rows, fp = [], []
    for i, wd in enumerate(wins):
        e = wd["pipeline"]
        Fs = np.column_stack([wd["mkt"], wd["F"][:, :3]])
        A = np.column_stack([np.ones(len(e)), Fs])
        for kind in ("real", "sign_flip"):
            ee = e if kind == "real" else flip(e, seed + i)
            coef = np.linalg.lstsq(A, ee, rcond=None)[0]                 # (5, n)
            g = coef[1:]
            contrib = g.T @ Fs.sum(0)                                     # gamma' sum f, per stock
            sig = ee.std(0, ddof=1)
            a_rows.append(pd.DataFrame({"date": wd["date"], "kind": kind, "gamma_mkt": g[0],
                                        "z_contrib": contrib / (sig * np.sqrt(len(e))),
                                        "z_drift": ee.sum(0) / (sig * np.sqrt(len(e)))}))
            fp.append(pd.DataFrame({"date": wd["date"], "kind": kind, "drift": ee.sum(0),
                                    "cum_mkt": wd["mkt"].sum(), "beta": wd["beta"],
                                    **{f"lf{k}": wd["load"][:, k] * wd["F"][:, k].sum() for k in range(3)}}))
    a = pd.concat(a_rows, ignore_index=True)
    t6a = []
    for kind, g in a.groupby("kind"):
        t6a.append({"kind": kind, "windows": len(g), **{f"z_contrib_q{q}": np.quantile(g.z_contrib, q / 100) for q in (5, 25, 50, 75, 95)},
                    "sd_z_contrib": g.z_contrib.std(), "sd_gamma_mkt": g.gamma_mkt.std(),
                    "corr_contrib_drift": np.corrcoef(g.z_contrib, g.z_drift)[0, 1]})
    t6a = pd.DataFrame(t6a)
    # T6b: excess variance of the window drift over the null, bootstrap over windows (dates)
    t6b = []
    by = a.groupby(["date", "kind"]).z_drift.agg(lambda v: (v ** 2).sum()).unstack()
    n = a.groupby(["date", "kind"]).size().unstack()
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(1000):
        i = rng.integers(0, len(by), len(by))
        boot.append(by["real"].values[i].sum() / n["real"].values[i].sum() - by["sign_flip"].values[i].sum() / n["sign_flip"].values[i].sum())
    t6b.append({"stat": "mean square of z_drift, real minus sign flip", "real": by["real"].sum() / n["real"].sum(),
                "sign_flip": by["sign_flip"].sum() / n["sign_flip"].sum(),
                "excess": by["real"].sum() / n["real"].sum() - by["sign_flip"].sum() / n["sign_flip"].sum(),
                "lo90": np.percentile(boot, 5), "hi90": np.percentile(boot, 95)})
    t6b = pd.DataFrame(t6b)
    # T6c: drift on cumulative factor returns, with the stock's prior beta, clustered by window
    f = pd.concat(fp, ignore_index=True)
    t6c = []
    for kind, g in f.groupby("kind"):
        groups = g.date.values.astype("datetime64[D]").astype(int)
        specs = {"market": ["cum_mkt", "beta_x_cum_mkt", "beta"],
                 "market_and_pcs": ["cum_mkt", "beta_x_cum_mkt", "beta", "lf0", "lf1", "lf2"]}
        g = g.assign(beta_x_cum_mkt=(g.beta - 1) * g.cum_mkt)
        for name, cols in specs.items():
            X = np.column_stack([np.ones(len(g)), g[cols].values])
            b, se = cluster_ols(g.drift.values, X, groups)
            fitted = X[:, 1:] @ b[1:]
            r2 = fitted.var() / g.drift.var()               # share of the drift variance the fingerprint explains
            for c, bb, ss in zip(["const"] + cols, b, se):
                t6c.append({"kind": kind, "spec": name, "term": c, "coef": bb, "se": ss, "t": bb / ss,
                            "lo95": bb - 1.96 * ss, "hi95": bb + 1.96 * ss, "obs": len(g), "windows": len(np.unique(groups)),
                            "share_drift_variance_explained": r2, "sd_drift": g.drift.std(), "sd_fitted": fitted.std()})
    return t6a, t6b, pd.DataFrame(t6c)


# ── T6d: how fast do the rolling loadings move? ───────────────────────────────

def rolling_beta(x: np.ndarray, m: np.ndarray, w: int = 252):
    """Rolling OLS beta of each column of x on m over the w days before t (days t-w .. t-1), and its
    standard error from the regression residuals."""
    fin = np.isfinite(x)
    xz = np.where(fin, x, 0.0)
    M = np.where(fin, m[:, None], 0.0)

    def roll(a):
        c = np.cumsum(np.vstack([np.zeros((1,) + a.shape[1:]), a]), axis=0)
        o = np.full(a.shape, np.nan)
        o[w:] = c[w:-1] - c[:-w - 1]
        return o
    n = roll(fin.astype(float))
    sx, sm, sxm, smm, sxx = roll(xz), roll(M), roll(xz * M), roll(M * M), roll(xz * xz)
    with np.errstate(invalid="ignore", divide="ignore"):
        cmm, cxm, cxx = smm - sm * sm / n, sxm - sx * sm / n, sxx - sx * sx / n
        beta = cxm / cmm
        se = np.sqrt(np.maximum(cxx - beta * cxm, 0) / (n - 2) / cmm)
    bad = n < 0.9 * w
    beta[bad], se[bad] = np.nan, np.nan
    return beta, se


def beta_speed(x: np.ndarray, m: np.ndarray, elig: np.ndarray | None = None, w: int = 252, chunk: int = 600) -> dict:
    """How fast the market loadings move.

    raw: the typical change of the rolling 252 day beta over one month (21 days). Most of it is
    estimation noise from days entering and leaving the window, so it is reported but not used.
    true: the change between betas of consecutive non-overlapping 252 day windows, with the part
    their standard errors explain removed: sd_true^2 = var(beta_2 - beta_1) - mean(se_1^2 + se_2^2).
    This is the movement of the loading itself, and it is what T1's loading drift is calibrated on.
    """
    if x.shape[1] > chunk:                       # in column chunks, to bound memory
        beta = np.full(x.shape, np.nan, np.float32)
        se = np.full(x.shape, np.nan, np.float32)
        for c in range(0, x.shape[1], chunk):
            b_, s_ = rolling_beta(x[:, c:c + chunk], m, w)
            beta[:, c:c + chunk], se[:, c:c + chunk] = b_, s_
        beta, se = beta.astype(np.float64), se.astype(np.float64)
    else:
        beta, se = rolling_beta(x, m, w)
    b0, b1 = beta[:-21:21], beta[21::21]
    ok = np.isfinite(b0) & np.isfinite(b1)
    if elig is not None:
        ok &= elig[:-21:21] & elig[21::21]
    raw = np.median(np.abs((b1 - b0)[ok]))
    B0, B1, S0, S1 = beta[w:-w:w], beta[2 * w::w], se[w:-w:w], se[2 * w::w]
    k = min(len(B0), len(B1))
    B0, B1, S0, S1 = B0[:k], B1[:k], S0[:k], S1[:k]
    ok2 = np.isfinite(B0) & np.isfinite(B1)
    if elig is not None:
        ok2 &= elig[w:-w:w][:k] & elig[2 * w::w][:k]
    d = (B1 - B0)[ok2]
    noise = (S0 ** 2 + S1 ** 2)[ok2].mean()
    true_sd = float(np.sqrt(max(d.var() - noise, 0.0)))
    return {"median_abs_monthly_change_raw": float(raw), "sd_yearly_change": float(d.std()),
            "sd_yearly_change_noise": float(np.sqrt(noise)), "sd_yearly_change_true": true_sd,
            "obs_monthly": int(ok.sum()), "obs_yearly": int(ok2.sum())}


def calibrate_drift(target: float, grid=(0.0, 0.002, 0.004, 0.008, 0.016, 0.024, 0.032, 0.048), T=2520, N=300, seed=3):
    rows = []
    for drift in grid:
        panel, u, f, B, _ = simulate(T=T, N=N, loading_drift=drift, seed=seed)
        x = panel.ret.values - panel.rf.values[:, None]
        rows.append({"loading_drift": drift, **beta_speed(x, f[:, 0])})
    g = pd.DataFrame(rows)
    cal = float(np.interp(target, g.sd_yearly_change_true.values, g.loading_drift.values))
    return g, cal


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["t0", "t1", "t1seeds", "t2", "t3", "t4", "t6d", "all"])
    ap.add_argument("--every", type=int, default=3, help="T4 to T6: every n-th month end")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parts = ["t0", "t6d", "t1", "t3", "t4"] if args.part == "all" else [args.part]
    crsp = None
    for part in parts:
        if part == "t0":
            generator_report().to_csv(OUT / "trend_t0_generator.csv", index=False)
        if part in ("t3", "t4", "t6d") and crsp is None:
            crsp = load_crsp(need_x=part != "t3" or args.part == "all")
        if part == "t6d":
            dates, x, mkt, elig, dY = crsp
            real = beta_speed(x, mkt, elig)
            grid, cal = calibrate_drift(real["sd_yearly_change_true"])
            grid["source"] = "synthetic"
            out = pd.concat([pd.DataFrame([{**real, "source": "crsp", "loading_drift": np.nan}]), grid], ignore_index=True)
            out["calibrated_loading_drift"] = cal
            out.to_csv(OUT / "trend_t6d_calibration.csv", index=False)
            print(out.round(5).to_string(index=False))
        if part == "t1seeds":                  # T1 over 5 seeds, for an interval between simulations
            cal = float(pd.read_csv(OUT / "trend_t6d_calibration.csv").calibrated_loading_drift.iloc[0])
            grids = [t1(cal, seed=sd)[0].assign(seed=sd) for sd in range(5)]
            pd.concat(grids, ignore_index=True).to_csv(OUT / "trend_t1_drift_seeds.csv", index=False)
        if part in ("t1", "t2"):
            cal = float(pd.read_csv(OUT / "trend_t6d_calibration.csv").calibrated_loading_drift.iloc[0])
            grid, alpha, keep = t1(cal)
            grid.to_csv(OUT / "trend_t1_drift.csv", index=False)
            alpha.to_csv(OUT / "trend_t1_alpha.csv", index=False)
            t2(keep).to_csv(OUT / "trend_t2_phi.csv", index=False)
            print(grid.round(5).to_string(index=False)); print(alpha.round(5).to_string(index=False))
        if part == "t3":
            dates, x, mkt, elig, dY = crsp
            res = []
            for w in (60, 126):
                t = crsp_windows(dates, dY, w=w)
                for col in ("z_gamma", "z_drift"):
                    res.append(excess_share(t, col).assign(W=w))
            pd.concat(res, ignore_index=True).to_csv(OUT / "trend_t3_crsp.csv", index=False)
            print(pd.concat(res).round(4).to_string(index=False))
        if part == "t4":
            dates, x, mkt, elig, dY = crsp
            wins = fixed_basis_windows(dates, x, mkt, elig, dY, every=args.every)
            r4, r5 = t4_t5(wins)
            r4.to_csv(OUT / "trend_t4_in_window.csv", index=False)
            r5.to_csv(OUT / "trend_t5_fixes.csv", index=False)
            a, b, c = t6(wins)
            a.to_csv(OUT / "trend_t6a_factors.csv", index=False)
            b.to_csv(OUT / "trend_t6b_excess.csv", index=False)
            c.to_csv(OUT / "trend_t6c_fingerprint.csv", index=False)
            for d in (r4, r5, a, b, c):
                print(d.round(4).to_string(index=False))
        print(f"{part} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
