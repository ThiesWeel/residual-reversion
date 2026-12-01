"""Rerun 3 of the regime model episode: split sample, clean screen (HMM_DESIGN.md R3-1 to R3-10).

Written by Claude. Pairs: results/narrative/route/clean_pairs.csv (clean_screen.py, screen on 2006 to
2014). Data from 2015-01-01 only. Per pair and spread variant ((a) hedge ratio 1; (b) log a - alpha -
beta log b with alpha, beta from the screen period), walk-forward folds of 504 training days and 63 test
days; every model of Step 2 through hmm_lib.fold_scores (your HMM and baselines unchanged), plus the
new Student t AR(1)+GARCH baseline (ar1_tgarch_days below). Daily scores per task to
outputs/narrative/hmm3/<pair>_<variant>_s63.parquet (private, resumable).

  python narrative/route/run_hmm_step3.py [--workers 3]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hmm_lib as hl  # noqa: E402

PRIVATE = HERE.parents[1] / "outputs" / "narrative" / "hmm3"
PAIRS = HERE.parents[1] / "results" / "narrative" / "route" / "clean_pairs.csv"
TEST_START = "2015-01-01"
STEP = 63
MODELS = ("hmm", "hmm_corrected", "ar1_garch", "ar1_trend_garch", "ar1_localmean_garch", "rw_garch", "ar1_tgarch")
EPS = hl.EPS


# ── Student t AR(1)+GARCH ─────────────────────────────────────────────────────

def t_logpdf_var(y, m, h, nu):
    """Log density of a Student t with nu degrees of freedom, location m and variance h."""
    s = np.sqrt(h * (nu - 2.0) / nu)
    return student_t.logpdf((y - m) / s, nu) - np.log(s)


def crps_t_std(z, nu):
    """CRPS of the standard Student t (location 0, scale 1) at z, closed form (nu > 1)."""
    f, F = student_t.pdf(z, nu), student_t.cdf(z, nu)
    c = 2.0 * np.sqrt(nu) * np.exp(betaln(0.5, nu - 0.5) - 2.0 * betaln(0.5, nu / 2.0)) / (nu - 1.0)
    return z * (2.0 * F - 1.0) + 2.0 * f * (nu + z ** 2) / (nu - 1.0) - c


def crps_t_var(y, m, h, nu):
    s = np.sqrt(h * (nu - 2.0) / nu)
    return s * crps_t_std((y - m) / s, nu)


def tgarch_nll(params, resid):
    omega, alpha, beta, nu = params
    if omega <= 0 or alpha <= 0 or beta <= 0 or alpha + beta >= 1.0 or nu <= 2.05:
        return 1e10
    h = np.maximum(hl.H["compute_garch_variance"](resid, omega, alpha, beta), EPS)
    s2 = h * (nu - 2.0) / nu
    ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * s2)
          - (nu + 1) / 2 * np.log1p(resid ** 2 / (nu * s2)))
    return -float(np.sum(ll))


def fit_tgarch(resid, n_restarts=3, nu_bounds=(2.1, 100.0)):
    var0 = np.var(resid) + EPS
    best_nll, best = np.inf, (var0 * 0.1, 0.05, 0.90, 8.0)
    for _ in range(n_restarts):
        x0 = [np.random.uniform(0.01, 0.3) * var0, np.random.uniform(0.02, 0.15), np.random.uniform(0.75, 0.93),
              np.random.uniform(4.0, 20.0)]
        if x0[1] + x0[2] >= 1.0:
            x0[2] = 0.95 - x0[1]
        try:
            r = minimize(tgarch_nll, x0, args=(resid,), method="L-BFGS-B",
                         bounds=[(1e-8, None), (1e-6, 0.5), (1e-6, 0.9999), tuple(nu_bounds)],
                         options={"maxiter": 300, "ftol": 1e-9})
            if r.fun < best_nll:
                best_nll, best = r.fun, tuple(r.x)
        except Exception:
            pass
    return best


def ar1_tgarch_days(u_tr, u_te, n_restarts=3, nu_bounds=(2.1, 100.0)):
    """AR(1) as in ar1_garch_days, then GARCH(1,1) with Student t innovations; daily log score and CRPS."""
    y_ar, x_ar = u_tr[1:], u_tr[:-1]
    phi = float(np.clip(np.cov(x_ar, y_ar)[0, 1] / (np.var(x_ar) + EPS), -0.9999, 0.9999))
    mu = float(np.mean(y_ar - phi * x_ar))
    resid = u_tr[1:] - mu - phi * u_tr[:-1]
    omega, alpha, beta, nu = fit_tgarch(resid, n_restarts, nu_bounds)
    h = hl._garch_init(resid, omega, alpha, beta)
    lag = np.r_[u_tr[-1], u_te[:-1]]
    ls, cr = [], []
    for i, y in enumerate(u_te):
        m = mu + phi * lag[i]
        ls.append(float(t_logpdf_var(y, m, h, nu)))
        cr.append(float(crps_t_var(y, m, h, nu)))
        h = max(omega + alpha * (y - m) ** 2 + beta * h, EPS)
    return np.array(ls), np.array(cr), float(nu)


# ── one task ──────────────────────────────────────────────────────────────────

def pair_data(row) -> pd.DataFrame:
    import duckdb
    import clean_screen as cs
    con = duckdb.connect(str(cs.DB), read_only=True)
    j = pd.concat([cs.leg(con, row.ticker_a), cs.leg(con, row.ticker_b)], axis=1, join="inner").dropna()
    con.close()
    j.columns = ["a", "b"]
    return j.loc[TEST_START:]


def spread(j: pd.DataFrame, row, variant: str) -> np.ndarray:
    if variant == "a":
        return (j.a - j.b).values
    return (j.a - row.alpha - row.beta * j.b).values


def run_task(task) -> str:
    from types import SimpleNamespace
    row, variant = SimpleNamespace(**task[0]), task[1]
    out = PRIVATE / f"{row.pair}_{variant}_s{STEP}.parquet"
    if out.exists():
        return f"{out.name} exists"
    t0 = time.time()
    j = pair_data(row)
    u_raw = spread(j, row, variant)
    T = len(u_raw)
    rows = []
    for fold, train_end in enumerate(range(hl.TRAIN, T - 2, STEP)):
        n_test = min(STEP, T - train_end)
        if n_test < 3:
            break
        try:
            r = hl.fold_scores(u_raw, train_end, STEP, seed=fold)
            mean = float(np.mean(u_raw[train_end - hl.TRAIN:train_end]))
            u = u_raw - mean
            np.random.seed(100000 + fold)
            ls_t, cr_t, nu = ar1_tgarch_days(u[train_end - hl.TRAIN:train_end], u[train_end:train_end + STEP])
            r["ar1_tgarch"] = (ls_t, cr_t)
        except Exception as e:                          # a failed fold is recorded, not hidden
            rows.append(pd.DataFrame({"fold": [fold], "model": ["error"], "day": [-1], "ls": [np.nan], "crps": [np.nan],
                                      "note": [repr(e)[:200]]}))
            continue
        for m in MODELS:
            ls, cr = r[m]
            rows.append(pd.DataFrame({"fold": fold, "model": m, "day": train_end + np.arange(len(ls)), "ls": ls, "crps": cr,
                                      "note": f"nu={nu:.2f}" if m == "ar1_tgarch" else ""}))
    d = pd.concat(rows, ignore_index=True)
    d["date"] = pd.to_datetime(np.asarray(j.index)[np.clip(d.day.values, 0, T - 1)])
    d["pair"], d["variant"], d["step"] = row.pair, variant, STEP
    PRIVATE.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out)
    return f"{out.name} {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default="", help="comma separated pairs (for a timing test)")
    a = ap.parse_args()
    p = pd.read_csv(PAIRS)
    if a.only:
        p = p[p.pair.isin(a.only.split(","))]
    tasks = [(r, v) for r in p.to_dict("records") for v in ("a", "b")]
    print(f"{len(tasks)} tasks", flush=True)
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(run_task, tasks):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
