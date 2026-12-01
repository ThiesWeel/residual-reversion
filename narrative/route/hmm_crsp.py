"""The HMM on CRSP residual spreads ("Rerun CRSP", HMM_DESIGN.md). Written by Claude, 1 December 2026.

Candidates per fold, fitted on the fold's training days only, all with zero intercept (one equilibrium; states
differ only in phi and variance), Gaussian emissions, GARCH(1,1) variance:
  A  K = 1, AR(1) + GARCH
  B  K = 2, state specific phi, one shared set of GARCH parameters (each state's recursion runs on its own
     residual, Haas et al. 2004 with tied parameters, so the filter stays exact)
  C  K = 3, two OU states and one random walk state (phi = 1), GARCH per state
EM with 5 restarts, at most 100 iterations (tolerance 1e-3 in log likelihood, Rerun 3's), GARCH bounds alpha <= 0.9,
beta <= 0.999 (alpha + beta < 1), phi clipped to [1e-4, 0.9999]. The model is chosen by BIC; the fold's test days are
forecast one step ahead from the filtered state probabilities with the corrected one step variance (each state's
GARCH variance for day t from day t-1's residual). Baselines (fixed, Rerun 3's functions): Gaussian AR(1)+GARCH,
Student t AR(1)+GARCH (nu per fold), random walk + GARCH, AR(1)+GARCH around a 63 day local mean.

  python narrative/route/hmm_crsp.py select           # the 30 stocks (aggregate list of counts only is printed)
  python narrative/route/hmm_crsp.py run [--limit N]  # every stock, resumable (one parquet per stock, private)
  python narrative/route/hmm_crsp.py summary          # results/narrative/route/hmm_crsp_*.csv (aggregates)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT), str(HERE.parent / "cnn_crsp")]
PRIVATE = ROOT / "outputs" / "narrative" / "hmm_crsp"
OUT = ROOT / "results" / "narrative" / "route"
EPS = 1e-12
TRAIN, STEP, MIN_FOLD = 504, 63, 3
TEST_FROM, DATA_FROM = np.datetime64("2017-01-01"), np.datetime64("2015-01-01")
N_STOCKS, MIN_DAYS, PICK_SEED = 30, 756, 42
RESTARTS, MAX_ITER, TOL = 5, 100, 1e-3
ALPHA_MAX, BETA_MAX, PHI_LO, PHI_HI = 0.9, 0.999, 1e-4, 0.9999
SPECS = {"A": dict(types=["ou"], garch="per_state"), "B": dict(types=["ou", "ou"], garch="shared"),
         "C": dict(types=["ou", "ou", "rw"], garch="per_state")}


# ---------------------------------------------------------------- the model
def garch_h(e, omega, alpha, beta, h0):
    """h[0] = h0, h[t] = omega + alpha e[t-1]^2 + beta h[t-1] (a linear filter in e^2)."""
    if len(e) == 1:
        return np.array([h0])
    x = omega + alpha * e[:-1] ** 2
    return np.r_[h0, lfilter([1.0], [1.0, -beta], x, zi=[beta * h0])[0]]


def uncond(omega, alpha, beta, e):
    ab = alpha + beta
    return omega / (1 - ab) if ab < 0.999999 else float(np.var(e)) + EPS


def n_params(spec) -> int:
    K = len(spec["types"])
    n_phi = sum(t == "ou" for t in spec["types"])
    n_g = 3 if spec["garch"] == "shared" else 3 * K
    return n_phi + n_g + K * (K - 1) + (K - 1)


def residuals(u_obs, u_lag, phis):
    return [u_obs - p * u_lag for p in phis]


def variances(E, gp, shared):
    out = []
    for s, e in enumerate(E):
        om, a, b = gp[0] if shared else gp[s]
        out.append(np.maximum(garch_h(e, om, a, b, uncond(om, a, b, e)), EPS))
    return out


def forward_backward(logb, A, pi):
    """Scaled forward backward for K states (K small; plain Python floats, faster than tiny numpy arrays):
    gamma (K, T), xi summed over t (K, K), log likelihood, forward probabilities (T, K)."""
    K, T = logb.shape
    c = logb.max(0)
    Bm = np.exp(logb - c)
    if K == 1:
        ll = float(np.sum(np.log(Bm[0])) + np.sum(c))
        return np.ones((1, T)), np.array([[T - 1.0]]), ll, np.ones((T, 1))
    Bl = Bm.T.tolist()
    Al = A.tolist()
    rk = range(K)
    al = [None] * T
    sc = [0.0] * T
    a = [pi[i] * Bl[0][i] for i in rk]
    s_ = sum(a)
    sc[0] = s_
    al[0] = [v / s_ for v in a]
    for t in range(1, T):
        p, b = al[t - 1], Bl[t]
        a = [sum(p[i] * Al[i][j] for i in rk) * b[j] for j in rk]
        s_ = sum(a)
        sc[t] = s_
        al[t] = [v / s_ for v in a]
    be = [None] * T
    be[T - 1] = [1.0] * K
    for t in range(T - 2, -1, -1):
        nb, b, s_ = be[t + 1], Bl[t + 1], sc[t + 1]
        w = [b[j] * nb[j] for j in rk]
        be[t] = [sum(Al[i][j] * w[j] for j in rk) / s_ for i in rk]
    AL, BE = np.array(al), np.array(be)
    gamma = AL * BE
    gamma /= gamma.sum(1, keepdims=True)
    scn = np.array(sc)
    xi = AL[:-1].T @ ((Bm[:, 1:].T * BE[1:]) / scn[1:, None]) * A
    ll = float(np.sum(np.log(scn)) + np.sum(c))
    return gamma.T, xi, ll, AL


def m_step_garch(E, W, gp, shared, var0):
    """Weighted Gaussian GARCH likelihood: per state, or summed over the states for shared parameters.
    Parameters as (omega / var0, alpha, beta)."""
    def nll(x, idx):
        om, a, b = x[0] * var0, x[1], x[2]
        if a + b >= 0.9999 or om <= 0:
            return 1e12
        tot = 0.0
        for s in idx:
            h = np.maximum(garch_h(E[s], om, a, b, uncond(om, a, b, E[s])), EPS)
            tot += np.sum(W[s] * (np.log(h) + E[s] ** 2 / h))
        return 0.5 * tot

    groups = [list(range(len(E)))] if shared else [[s] for s in range(len(E))]
    new = []
    for gi, idx in enumerate(groups):
        x0 = np.array([gp[gi][0] / var0, gp[gi][1], gp[gi][2]])
        f0 = nll(x0, idx)
        try:
            r = minimize(nll, x0, args=(idx,), method="L-BFGS-B",
                         bounds=[(1e-8, None), (1e-6, ALPHA_MAX), (1e-6, BETA_MAX)], options={"maxiter": 20, "ftol": 1e-9})
            x = r.x if r.fun < f0 else x0
        except Exception:
            x = x0
        new.append((x[0] * var0, x[1], x[2]))
    return new


def fit(u_obs, u_lag, spec, seed):
    types, shared = spec["types"], spec["garch"] == "shared"
    K = len(types)
    ou = [s for s, t in enumerate(types) if t == "ou"]
    var0 = float(np.var(np.diff(np.r_[u_lag[0], u_obs]))) + EPS
    best, runs = None, []
    for r in range(RESTARTS):
        rng = np.random.default_rng([seed, r])
        A = np.array([rng.dirichlet(np.where(np.arange(K) == s, 5.5, 0.5)) for s in range(K)]) if K > 1 else np.ones((1, 1))
        pi = np.ones(K) / K
        phis = np.ones(K)
        phis[ou] = np.sort(rng.uniform(0.85, 0.97, len(ou)))
        ng = 1 if shared else K
        gp = []
        for _ in range(ng):
            a0, b0 = rng.uniform(0.03, 0.10), rng.uniform(0.80, 0.86)
            gp.append((var0 * (1 - a0 - b0), a0, b0))
        prev, it, ll = -np.inf, 0, -np.inf
        for it in range(1, MAX_ITER + 1):
            E = residuals(u_obs, u_lag, phis)
            Hs = variances(E, gp, shared)
            logb = np.vstack([norm.logpdf(E[s], 0, np.sqrt(Hs[s])) for s in range(K)])
            gamma, xi, ll, _ = forward_backward(logb, A, pi)
            if abs(ll - prev) < TOL:
                break
            prev = ll
            if K > 1:
                A = xi / np.maximum(xi.sum(1, keepdims=True), EPS)
                pi = gamma[:, 0] / gamma[:, 0].sum()
            for s in ou:
                w = gamma[s] / Hs[s]
                den = np.sum(w * u_lag ** 2)
                phis[s] = np.clip(np.sum(w * u_lag * u_obs) / den, PHI_LO, PHI_HI) if den > EPS else phis[s]
            E = residuals(u_obs, u_lag, phis)
            gp = m_step_garch(E, gamma, gp, shared, var0)
        converged = it < MAX_ITER
        runs.append({"ll": ll, "iterations": it, "converged": converged})
        if np.isfinite(ll) and (best is None or ll > best["ll"]):
            best = {"A": A.copy(), "pi": pi.copy(), "phi": phis.copy(), "garch": list(gp), "ll": ll, "gamma": gamma.copy(),
                    "converged": converged, "iterations": it}
    if best is None:
        return None
    # label order: OU states by phi (ascending), random walk last
    order = [ou[i] for i in np.argsort(best["phi"][ou], kind="stable")] + [s for s in range(K) if s not in ou]
    if order != list(range(K)):
        best["phi"], best["pi"], best["gamma"] = best["phi"][order], best["pi"][order], best["gamma"][order]
        best["A"] = best["A"][order][:, order]
        if not shared:
            best["garch"] = [best["garch"][s] for s in order]
    best["runs"] = runs
    best["bic"] = -2 * best["ll"] + n_params(spec) * np.log(len(u_obs))
    best["spec"] = spec
    return best


def forecast(fitd, u_tr, u_te):
    """One step mixture forecasts of the test days: weights from the filtered probabilities, state means
    phi_s u_{t-1}, state variances h_s(t) from day t-1's residual (the corrected form)."""
    from hmm_lib import crps_mixture
    spec, shared = fitd["spec"], fitd["spec"]["garch"] == "shared"
    K = len(spec["types"])
    phis, A, gp = fitd["phi"], fitd["A"], fitd["garch"]
    u_obs, u_lag = u_tr[1:], u_tr[:-1]
    E = residuals(u_obs, u_lag, phis)
    Hs = variances(E, gp, shared)
    logb = np.vstack([norm.logpdf(E[s], 0, np.sqrt(Hs[s])) for s in range(K)])
    _, _, _, al = forward_backward(logb, A, fitd["pi"])
    filt = al[-1]
    g = [gp[0] if shared else gp[s] for s in range(K)]
    h = np.array([max(g[s][0] + g[s][1] * E[s][-1] ** 2 + g[s][2] * Hs[s][-1], EPS) for s in range(K)])
    u_prev = u_tr[-1]
    ls, cr = [], []
    for y in u_te:
        w = filt @ A
        m = phis * u_prev
        sig = np.sqrt(h)
        lp = norm.logpdf(y, m, sig)
        mx = lp.max()
        ls.append(float(mx + np.log(np.sum(w * np.exp(lp - mx)))))
        cr.append(float(crps_mixture(y, w, m, sig)))
        f = w * np.exp(lp - mx)
        filt = f / f.sum()
        e = y - m
        h = np.array([max(g[s][0] + g[s][1] * e[s] ** 2 + g[s][2] * h[s], EPS) for s in range(K)])
        u_prev = y
    return np.array(ls), np.array(cr)


# ---------------------------------------------------------------- data
def select():
    """30 of the CNN's test stocks (seed 42 split), at random (seed 42), among those with a stretch of at least 756
    days on or after 2015-01-01. Returns [(permno, first day index, last day index + 1)] and the residual frame."""
    import cnn2lib as c2
    import cnnlib as cl
    from residual_reversion.config import OUT_DIR
    d = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]
    dates = d.index.values.astype("datetime64[D]")
    V = d.values
    perm = np.asarray(d.columns).astype(np.int64)
    has = [int(p) for j, p in enumerate(perm) if cl.stretches(np.isfinite(V[:, j]))]
    sp = c2.stock_split(has)
    first = int(np.searchsorted(dates, DATA_FROM))
    cand = []
    for j, p in enumerate(perm):
        if sp.get(int(p)) != "test":
            continue
        best = None
        for s0, L in cl.stretches(np.isfinite(V[:, j])):
            a, b = max(s0, first), s0 + L
            if b - a >= MIN_DAYS and (best is None or b - a > best[2] - best[1]):
                best = (int(p), a, b)
        if best:
            cand.append(best)
    rng = np.random.default_rng(PICK_SEED)
    pick = [cand[i] for i in np.sort(rng.choice(len(cand), min(N_STOCKS, len(cand)), replace=False))]
    return pick, d, dates, len(cand), sum(v == "test" for v in sp.values())


def folds_of(dates_s):
    """Rerun 3's walk forward: 504 training days, 63 test days, step 63, the first test day on or after 2017-01-01."""
    n = len(dates_s)
    t0 = max(TRAIN, int(np.searchsorted(dates_s, TEST_FROM)))
    out = []
    for te in range(t0, n, STEP):
        k = min(STEP, n - te)
        if k >= MIN_FOLD:
            out.append((te - TRAIN, te, te + k))
    return out


# ---------------------------------------------------------------- one stock
def run_stock(permno, u_raw, dates_s):
    import hmm_lib as hl
    import run_hmm_step3 as r3
    rows, fits = [], []
    for f, (a, te, b) in enumerate(folds_of(dates_s)):
        seed = int(permno) * 1000 + f
        np.random.seed(seed % (2 ** 32))                     # the baselines' fit_garch draws from numpy's global RNG
        mean = float(np.mean(u_raw[a:te]))
        u = u_raw - mean
        u_tr, u_te = u[a:te], u[te:b]
        days = dates_s[te:b]
        scores = {}
        try:
            scores["ar1_garch"] = hl.ar1_garch_days(u_tr, u_te)
            ls, cr, nu = r3.ar1_tgarch_days(u_tr, u_te, 3, (2.1, 100.0))
            scores["ar1_tgarch"] = (ls, cr)
            scores["rw_garch"] = hl.rw_garch_days(u_tr, u_te)
            lo = max(0, a - hl.LOCAL_MEAN)
            scores["ar1_localmean_garch"] = hl.local_mean_garch_days(u[lo:te], min(TRAIN, te - lo - hl.LOCAL_MEAN), u_te)
        except Exception as ex:                              # a baseline failure is recorded, not hidden
            fits.append({"permno": permno, "fold": f, "error": f"baseline: {ex}"})
            continue
        cands = {}
        for name, spec in SPECS.items():
            ft = fit(u_tr[1:], u_tr[:-1], spec, seed)
            if ft is None:
                continue
            cands[name] = ft
            scores[f"cand_{name}"] = forecast(ft, u_tr, u_te)
        chosen = min(cands, key=lambda k: cands[k]["bic"])
        scores["selected"] = scores[f"cand_{chosen}"]
        for model, (ls, cr) in scores.items():
            rows.append(pd.DataFrame({"permno": permno, "fold": f, "day": days, "model": model, "log_score": ls, "crps": cr}))
        info = {"permno": permno, "fold": f, "train_start": str(dates_s[a]), "test_start": str(dates_s[te]), "n_test": b - te,
                "chosen": chosen, "t_nu": nu}
        for name, ft in cands.items():
            K = len(ft["phi"])
            use = ft["gamma"].mean(1)
            g = ft["garch"]
            uncv = [uncond(*(g[0] if ft["spec"]["garch"] == "shared" else g[s]), np.zeros(2)) for s in range(K)]
            # state variance: the mean of the state's fitted GARCH variance over the training days, weighted by gamma
            E = residuals(u_tr[1:], u_tr[:-1], ft["phi"])
            Hs = variances(E, g, ft["spec"]["garch"] == "shared")
            hv = [float(np.sum(ft["gamma"][s] * Hs[s]) / max(ft["gamma"][s].sum(), EPS)) for s in range(K)]
            info.update({f"{name}_bic": ft["bic"], f"{name}_ll": ft["ll"], f"{name}_converged": ft["converged"],
                         f"{name}_restarts_converged": sum(r["converged"] for r in ft["runs"]),
                         f"{name}_iterations": ft["iterations"], f"{name}_phi": json.dumps([float(x) for x in ft["phi"]]),
                         f"{name}_use": json.dumps([float(x) for x in use]), f"{name}_state_var": json.dumps(hv),
                         f"{name}_min_use": float(use.min()),
                         f"{name}_at_bound": bool(any(np.isclose(x, ALPHA_MAX) or np.isclose(y, BETA_MAX) or x + y > 0.9998
                                                      for _, x, y in g) or np.any(np.isclose(ft["phi"][ft["phi"] < 1], PHI_HI))),
                         f"{name}_uncond_var": json.dumps([float(v) for v in uncv])})
        fits.append(info)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), pd.DataFrame(fits)


def run(limit=None):
    import psutil
    pick, d, dates, n_cand, n_test = select()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    print(f"{n_test} test stocks, {n_cand} with a stretch of >= {MIN_DAYS} days from 2015, {len(pick)} picked", flush=True)
    cols = {int(p): j for j, p in enumerate(np.asarray(d.columns).astype(np.int64))}
    V = d.values
    for i, (p, a, b) in enumerate(pick[:limit] if limit else pick):
        f = PRIVATE / f"{p}.parquet"
        if f.exists():
            continue
        if psutil.virtual_memory().available / 2 ** 30 < 1.5:
            print("paused: low memory", flush=True)
            sys.exit(3)
        t0 = time.time()
        u_raw = np.cumsum(V[a:b, cols[p]].astype(float))
        scores, fits = run_stock(p, u_raw, dates[a:b])
        scores.to_parquet(f)
        fits.to_parquet(PRIVATE / f"{p}_fits.parquet")
        print(f"stock {i + 1}/{len(pick)}: {len(fits)} folds ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- summary (aggregates only)
def summary():
    import hmm_lib as hl
    files = sorted(f for f in PRIVATE.glob("*.parquet") if not f.stem.endswith("_fits"))
    S = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    F = pd.concat([pd.read_parquet(PRIVATE / f"{f.stem}_fits.parquet") for f in files], ignore_index=True)
    errors = int(F["error"].notna().sum()) if "error" in F else 0
    F = F[F["error"].isna()] if "error" in F else F
    per = []
    piv = {m: S.pivot_table(index=["permno", "fold", "day"], columns="model", values=m) for m in ("log_score", "crps")}
    for p in sorted(S.permno.unique()):
        for metric in ("log_score", "crps"):
            q = piv[metric].loc[p]
            for base in ("ar1_garch", "ar1_tgarch", "rw_garch", "ar1_localmean_garch"):
                d = (q["selected"] - q[base]) if metric == "log_score" else (q[base] - q["selected"])   # > 0: selected better
                mean, se, z, pv = hl.dm_test(d.values)
                per.append({"permno": p, "metric": metric, "baseline": base, "subset": "all folds", "mean_diff": mean,
                            "dm_z": z, "p": pv, "days": len(d)})
            k2 = F[(F.permno == p) & (F.chosen != "A")].fold.values
            if len(k2):
                q2 = q[q.index.get_level_values(0).isin(k2)]
                for base in ("ar1_garch", "ar1_tgarch"):
                    d = (q2["selected"] - q2[base]) if metric == "log_score" else (q2[base] - q2["selected"])
                    mean, se, z, pv = hl.dm_test(d.values) if len(d) > 5 else (np.nan,) * 4
                    per.append({"permno": p, "metric": metric, "baseline": base, "subset": "folds with K >= 2",
                                "mean_diff": mean, "dm_z": z, "p": pv, "days": len(d)})
    per = pd.DataFrame(per)
    rows = []
    for (metric, base, sub), g in per.groupby(["metric", "baseline", "subset"]):
        g = g.dropna(subset=["p"])
        rej = hl.bh(g.p.values, 0.10)
        better, worse = rej & (g.dm_z.values > 0), rej & (g.dm_z.values < 0)
        lo, hi = hl.wilson(int(better.sum()), len(g))
        rows.append({"metric": metric, "baseline": base, "subset": sub, "stocks": len(g), "better_bh": int(better.sum()),
                     "share_better": better.mean() if len(g) else np.nan, "share_lo90": lo, "share_hi90": hi,
                     "worse_bh": int(worse.sum()), "median_mean_diff": float(g.mean_diff.median()) if len(g) else np.nan})
    summ = pd.DataFrame(rows)
    ls = per[(per.metric == "log_score") & (per.subset == "all folds")]
    sig = {}
    for base in ("ar1_garch", "ar1_tgarch"):
        g = ls[ls.baseline == base].set_index("permno")
        sig[base] = pd.Series(hl.bh(g.p.values, 0.10) & (g.dm_z.values > 0), g.index)
    both = sig["ar1_garch"] & sig["ar1_tgarch"]
    lo, hi = hl.wilson(int(both.sum()), len(both))
    rule = pd.DataFrame([{"stocks": len(both), "stocks_counting": int(both.sum()), "share": both.mean(), "share_lo90": lo,
                          "share_hi90": hi, "better_than_ar1_garch": int(sig["ar1_garch"].sum()),
                          "better_than_ar1_tgarch": int(sig["ar1_tgarch"].sum()), "claim_survives": bool(both.mean() >= 0.5)}])
    # model choice, state structure, fit quality
    ch = F.chosen.value_counts().reindex(list(SPECS), fill_value=0)
    choice = pd.DataFrame({"model": ch.index, "folds": ch.values, "share": ch.values / len(F)})
    hv = []
    for r in F.itertuples():
        name = r.chosen
        if name == "A":
            continue
        phi = np.array(json.loads(getattr(r, f"{name}_phi")))
        var = np.array(json.loads(getattr(r, f"{name}_state_var")))
        ou = phi < 1
        hi_s = int(np.argmax(var))
        hv.append({"model": name, "high_var_state_is_rw": bool(not ou[hi_s]),
                   "high_var_lower_phi_among_ou": bool(ou[hi_s] and phi[hi_s] == phi[ou].min()) if ou.sum() > 1 else np.nan})
    hv = pd.DataFrame(hv)
    qual = []
    for name in SPECS:
        c = F[f"{name}_converged"].astype(bool)
        qual.append({"model": name, "folds": len(F), "best_restart_converged": c.mean(),
                     "not_converged_share": 1 - c.mean(), "mean_restarts_converged": F[f"{name}_restarts_converged"].mean(),
                     "at_bound_share": F[f"{name}_at_bound"].astype(bool).mean(),
                     "unused_state_share": (F[f"{name}_min_use"] < 0.02).mean() if name != "A" else np.nan,
                     "median_iterations": F[f"{name}_iterations"].median()})
    qual = pd.DataFrame(qual)
    OUT.mkdir(parents=True, exist_ok=True)
    per.to_parquet(PRIVATE / "per_stock_tests.parquet")              # per stock: private (WRDS rule)
    for n, t in (("summary", summ), ("rule", rule), ("choice", choice), ("quality", qual)):
        t.to_csv(OUT / f"hmm_crsp_{n}.csv", index=False)
    hvs = hv.groupby("model").agg(folds=("model", "size"), high_var_is_rw=("high_var_state_is_rw", "mean"),
                                  high_var_lower_phi=("high_var_lower_phi_among_ou", "mean")).reset_index() if len(hv) else hv
    hvs.to_csv(OUT / "hmm_crsp_states.csv", index=False)
    meta = {"stocks": int(S.permno.nunique()), "folds": int(len(F)), "failed_folds": errors, "test_days": int(len(piv["log_score"]))}
    (OUT / "hmm_crsp_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(meta)
    print(summ.round(4).to_string(index=False))
    print(rule.to_string(index=False))
    print(choice.to_string(index=False))
    print(hvs.to_string(index=False) if len(hvs) else "no K >= 2 folds")
    print(qual.round(3).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        pick, d, dates, n_cand, n_test = select()
        print(f"{n_test} test stocks; {n_cand} with a stretch of >= {MIN_DAYS} days from 2015; {len(pick)} picked; "
              f"days per stock: median {int(np.median([b - a for _, a, b in pick]))}; "
              f"folds per stock: median {int(np.median([len(folds_of(dates[a:b])) for _, a, b in pick]))}")
    elif cmd == "run":
        run(int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--limit" else None)
    elif cmd == "summary":
        summary()
