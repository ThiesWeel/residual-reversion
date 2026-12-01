"""The regime model episode as a clean experiment: shared pieces (design: HMM_DESIGN.md).

Written by Claude. The models are yours: Cointegration-Algorithm/scripts/hmm_level.py (16 April
2026). Its functions are taken straight from the file (by parsing it, so nothing of its module level
code runs and the file is not changed): fit_hmm, predict_one_step, update_garch_one_step,
compute_all_garch_variances, fit_garch, crps_gaussian, crps_gaussian_mixture and their helpers.

Claude's additions:
  crps_mixture        the mixture CRPS in its standard closed form (the check of Step 1)
  fold_scores         one walk-forward fold, with the score of every test day for every model:
                      your HMM (predictive variance as coded, and corrected), your AR(1)+GARCH and
                      random walk + GARCH (same logic as baseline_ar1_garch and baseline_rw_garch, but
                      returning daily scores; checked to give the same means), and two new baselines:
                      AR(1)+GARCH with a linear trend, and AR(1)+GARCH around a causal 63 day mean
  spread_variant      hedge ratio 1, or Engle Granger on the training window
  dm_test             Diebold Mariano with a Newey West standard error
"""
import ast
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
COINT = HERE.parents[2] / "Cointegration-Algorithm"
HMM_FILE = COINT / "scripts" / "hmm_level.py"
DB = COINT / "duckdb_database" / "market_data.ddb"
LOCAL_MEAN = 63          # D-H2
TRAIN = 504


def load_hmm_level() -> dict:
    """All top level functions and plain constants of hmm_level.py, without running its module code."""
    tree = ast.parse(HMM_FILE.read_text(encoding="utf-8"))
    keep = []
    skip = {"DATE_TAG", "RESULTS", "PAIRS"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            keep.append(node)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id not in skip for t in node.targets):
            if isinstance(node.value, (ast.Constant, ast.List, ast.UnaryOp, ast.BinOp, ast.Tuple)):
                keep.append(node)
    ns = {"np": np, "norm": norm, "minimize": minimize, "logsumexp": logsumexp}
    exec(compile(ast.Module(keep, type_ignores=[]), str(HMM_FILE), "exec"), ns)
    return ns


H = load_hmm_level()
EPS = H["EPS"]


# ── CRPS ──────────────────────────────────────────────────────────────────────

def _e_abs_normal(m, s):
    """E|Z| for Z ~ N(m, s^2)."""
    s = np.maximum(s, 1e-300)
    return s * np.sqrt(2 / np.pi) * np.exp(-m ** 2 / (2 * s ** 2)) + m * (2 * norm.cdf(m / s) - 1)


def crps_mixture(y, w, mu, sig):
    """CRPS of a Gaussian mixture: sum_k w_k E|X_k - y| - 1/2 sum_jk w_j w_k E|X_j - X_k|."""
    w, mu, sig = map(np.asarray, (w, mu, sig))
    t1 = np.sum(w * _e_abs_normal(mu - y, sig))
    d = mu[:, None] - mu[None, :]
    s = np.sqrt(sig[:, None] ** 2 + sig[None, :] ** 2)
    t2 = np.sum(w[:, None] * w[None, :] * _e_abs_normal(d, s))
    return float(t1 - 0.5 * t2)


def crps_monte_carlo(y, w, mu, sig, n=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    k = rng.choice(len(w), size=n, p=np.asarray(w) / np.sum(w))
    x = rng.normal(np.asarray(mu)[k], np.asarray(sig)[k])
    x2 = rng.normal(np.asarray(mu)[k[::-1]], np.asarray(sig)[k[::-1]])
    return float(np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x - x2)))


def crps_normal(y, mu, sig):
    return float(H["crps_gaussian"](y, mu, sig))


# ── spreads ───────────────────────────────────────────────────────────────────

def load_pair(con, table: str, ta: str, tb: str):
    df = con.execute(f"SELECT Date, Close_{ta}, Close_{tb} FROM {table} ORDER BY Date").fetchdf()
    return df.Date.values, df[f"Close_{ta}"].values.astype(float), df[f"Close_{tb}"].values.astype(float)


def spread_variant(la, lb, train_sl: slice, variant: str) -> np.ndarray:
    """(a) hedge ratio 1; (b) Engle Granger: OLS of log a on [1, log b] over the training days only."""
    if variant == "a":
        return la - lb
    X = np.column_stack([np.ones(train_sl.stop - train_sl.start), lb[train_sl]])
    alpha, beta = np.linalg.lstsq(X, la[train_sl], rcond=None)[0]
    return la - alpha - beta * lb


# ── one fold ──────────────────────────────────────────────────────────────────

def _garch_init(resid, omega, alpha, beta):
    h = omega / max(1 - alpha - beta, EPS)
    return max(omega + alpha * resid[-1] ** 2 + beta * h, EPS)


def _gauss_path(y_te, mean_fn, resid_fn, garch, h0):
    """Daily log score and CRPS of a Gaussian one step forecast with a GARCH(1,1) variance."""
    omega, alpha, beta = garch
    h, ls, cr = h0, [], []
    for i, y in enumerate(y_te):
        m, s = mean_fn(i), np.sqrt(h)
        ls.append(norm.logpdf(y, m, s))
        cr.append(crps_normal(y, m, s))
        h = max(omega + alpha * resid_fn(i, y) ** 2 + beta * h, EPS)
    return np.array(ls), np.array(cr)


def ar1_garch_days(u_tr, u_te):
    """Your baseline_ar1_garch, returning the daily scores."""
    y_ar, x_ar = u_tr[1:], u_tr[:-1]
    phi = float(np.clip(np.cov(x_ar, y_ar)[0, 1] / (np.var(x_ar) + EPS), -0.9999, 0.9999))
    mu = float(np.mean(y_ar - phi * x_ar))
    resid = u_tr[1:] - mu - phi * u_tr[:-1]
    g = H["fit_garch"](resid)
    h0 = _garch_init(resid, *g)
    lag = np.r_[u_tr[-1], u_te[:-1]]
    return _gauss_path(u_te, lambda i: mu + phi * lag[i], lambda i, y: y - mu - phi * lag[i], g, h0)


def rw_garch_days(u_tr, u_te):
    """Your baseline_rw_garch, returning the daily scores."""
    resid = np.diff(u_tr)
    g = H["fit_garch"](resid)
    h0 = _garch_init(resid, *g)
    lag = np.r_[u_tr[-1], u_te[:-1]]
    return _gauss_path(u_te, lambda i: lag[i], lambda i, y: y - lag[i], g, h0)


def ar1_trend_garch_days(u_tr, u_te):
    """AR(1)+GARCH with a linear trend, joint form u_t = a + c t + phi u_{t-1}; the trend continues."""
    n = len(u_tr)
    t = np.arange(1, n, dtype=float)
    X = np.column_stack([np.ones(n - 1), t, u_tr[:-1]])
    a, c, phi = np.linalg.lstsq(X, u_tr[1:], rcond=None)[0]
    resid = u_tr[1:] - X @ np.array([a, c, phi])
    g = H["fit_garch"](resid)
    h0 = _garch_init(resid, *g)
    lag = np.r_[u_tr[-1], u_te[:-1]]
    tt = n + np.arange(len(u_te), dtype=float)
    return _gauss_path(u_te, lambda i: a + c * tt[i] + phi * lag[i],
                       lambda i, y: y - a - c * tt[i] - phi * lag[i], g, h0)


def local_mean_garch_days(u_hist, n_tr, u_te, L=LOCAL_MEAN):
    """AR(1)+GARCH on x_t = u_t - m_t, m_t the mean of u over the L days before t (causal).

    u_hist: the series up to the end of training, long enough that every training day has L prior days.
    """
    full = np.r_[u_hist, u_te]
    c = np.cumsum(np.r_[0.0, full])
    m = np.full(len(full), np.nan)
    m[L:] = (c[L:-1] - c[:-L - 1]) / L                 # mean of full[t-L .. t-1]
    x = full - m
    start = len(u_hist) - n_tr
    x_tr = x[start:len(u_hist)]
    ok = np.isfinite(x_tr)
    x_tr = x_tr[ok]
    y_ar, x_ar = x_tr[1:], x_tr[:-1]
    phi = float(np.clip(np.cov(x_ar, y_ar)[0, 1] / (np.var(x_ar) + EPS), -0.9999, 0.9999))
    mu = float(np.mean(y_ar - phi * x_ar))
    resid = y_ar - mu - phi * x_ar
    g = H["fit_garch"](resid)
    h0 = _garch_init(resid, *g)
    off = len(u_hist)
    return _gauss_path(u_te, lambda i: m[off + i] + mu + phi * x[off + i - 1],
                       lambda i, y: (y - m[off + i]) - mu - phi * x[off + i - 1], g, h0)


def hmm_days(u_tr, u_te):
    """Your HMM (fit_hmm and the test loop of run_walk_forward), daily scores for two variance forms:
    'coded' (predict_one_step: omega + (alpha + beta) h, one GARCH step too many) and 'corrected'
    (h itself, the variance for the next day after update_garch_one_step). Both use crps_mixture;
    'coded' also reports your crps_gaussian_mixture, for the Step 1 comparison."""
    S = H["N_STATES"]
    u_obs, u_lag = u_tr[1:], u_tr[:-1]
    A, pi, mus, phis, gp, ll, gamma = H["fit_hmm"](u_obs, u_lag, S=S, n_restarts=H["N_RESTARTS"])
    h_train = H["compute_all_garch_variances"](u_obs, u_lag, mus, phis, gp)
    out = {}
    for form in ("coded", "corrected"):
        h_last = h_train[:, -1].copy()
        if form == "corrected":
            eps_last = u_tr[-1] - mus - phis * u_tr[-2]
            h_last = np.maximum(np.array([gp[s][0] + gp[s][1] * eps_last[s] ** 2 + gp[s][2] * h_last[s]
                                          for s in range(S)]), EPS)
        filt = gamma[:, -1].copy()
        u_now = u_tr[-1]
        ls, cr, cr_orig = [], [], []
        for y in u_te:
            w, m, v = H["predict_one_step"](u_now, filt, A, mus, phis, gp, h_last)
            if form == "corrected":
                v = np.maximum(h_last, EPS)
            sig = np.sqrt(v)
            ls.append(H["log_score_gaussian_mixture"](y, w, m, v))
            cr.append(crps_mixture(y, w, m, sig))
            cr_orig.append(H["crps_gaussian_mixture"](y, w, m, sig))
            h_last = H["update_garch_one_step"](y, u_now, mus, phis, gp, h_last)
            lp = np.array([norm.logpdf(y, mus[s] + phis[s] * u_now, sig[s]) for s in range(S)])
            f = w * np.exp(lp - lp.max())
            filt = f / (f.sum() + EPS)
            u_now = y
        out[form] = (np.array(ls), np.array(cr), np.array(cr_orig))
    out["params"] = {"mu": mus, "phi": phis, "ucm": np.where(phis < 1, mus / np.maximum(1 - phis, EPS), np.nan)}
    return out


def fold_scores(u_raw: np.ndarray, train_end: int, step: int, seed: int) -> dict:
    """All models on one fold: training u_raw[train_end-504:train_end], test the next `step` days.
    Centered by the training mean, as in hmm_level.py. Returns daily arrays per model."""
    np.random.seed(seed)                                  # fit_garch draws its starts from numpy's global RNG
    tr_sl = slice(train_end - TRAIN, train_end)
    mean = float(np.mean(u_raw[tr_sl]))
    u = u_raw - mean
    u_tr, u_te = u[tr_sl], u[train_end:train_end + step]
    res = {"n": len(u_te)}
    res["ar1_garch"] = ar1_garch_days(u_tr, u_te)
    res["ar1_trend_garch"] = ar1_trend_garch_days(u_tr, u_te)
    res["ar1_localmean_garch"] = local_mean_garch_days(u[max(0, train_end - TRAIN - LOCAL_MEAN):train_end],
                                                       min(TRAIN, train_end - LOCAL_MEAN), u_te)
    res["rw_garch"] = rw_garch_days(u_tr, u_te)
    hm = hmm_days(u_tr, u_te)
    res["hmm"] = hm["coded"][:2]
    res["hmm_corrected"] = hm["corrected"][:2]
    res["hmm_crps_original_formula"] = hm["coded"][2]
    res["hmm_params"] = hm["params"]
    return res


# ── Diebold Mariano ───────────────────────────────────────────────────────────

def dm_test(d: np.ndarray):
    """Mean of the daily differences d, its Newey West standard error with lag floor(4 (n/100)^(2/9)),
    and the two sided p-value against a normal reference."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = d - d.mean()
    v = e @ e / n
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(max(v, 1e-300) / n)
    stat = d.mean() / se
    return d.mean(), se, stat, 2 * norm.sf(abs(stat))


def bh(p: np.ndarray, q: float = 0.10) -> np.ndarray:
    """Benjamini Hochberg: which hypotheses are rejected at false discovery rate q."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    thr = q * np.arange(1, n + 1) / n
    passed = p[order] <= thr
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    out = np.zeros(n, bool)
    out[order[:k]] = True
    return out


def wilson(k: int, n: int, z: float = 1.645):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h
