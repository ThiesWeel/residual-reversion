"""Part 7 (DESIGN.md): a positive control where the market regime sets the reversion and shows in market volatility.
Synthetic. 5 December 2026.

  python narrative/cnn_assess/regime_control.py quick          oracle and a boosting judge (CPU, no networks)
  python narrative/cnn_assess/regime_control.py cv ARCH        5 fold CV of the network with the base inputs

Writes results/narrative/cnn_assess/regime_control_<what>.json (aggregates of synthetic data).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]
import cnn2lib as c2  # noqa: E402
import prechecks2 as p2  # noqa: E402
import poscontrol as pc  # noqa: E402
import run  # noqa: E402
from power import rho  # noqa: E402

NST, BLOCK, P_CALM, STRESS_VOL, STRESS_PI = 400, 63, 0.6, 1.6, 0.1
M, H, K = pc.M, pc.H, 5
T90 = 2.1318


def market(T: int, seed: int = 7, pi_scale: float = 1.0) -> tuple:
    """Daily moves (T, NST) and the planted OU share (T, NST). pi_scale 0: no reversion anywhere (the search's negative
    control), with the same volatility regimes."""
    rng = np.random.default_rng(seed)
    calm = np.repeat(rng.random(T // BLOCK + 1) < P_CALM, BLOCK)[:T]
    U, PI = np.empty((T, NST)), np.empty((T, NST))
    for j in range(NST):
        s = 0.015 * rng.uniform(0.6, 1.4)
        pj, b = rng.uniform(0.3, 0.8), rng.uniform(0.80, 0.97)
        pi = pi_scale * np.where(calm, pj, STRESS_PI * pj)
        vol = np.where(calm, 1.0, STRESS_VOL)
        z, eta = rng.standard_normal(T), rng.standard_normal(T)
        o = np.zeros(T)
        for t in range(1, T):
            o[t] = b * o[t - 1] + np.sqrt(pi[t] * (1 + b) / 2) * s * eta[t]
        U[:, j] = np.sqrt(1 - pi) * s * vol * z + np.diff(o, prepend=0.0)
        PI[:, j] = pi
    return U, PI


def arms(pi_scale: float = 1.0):
    dates = np.load(c2.PRIVATE / "axes.npz")["dates"]
    U, PI = market(len(dates), pi_scale=pi_scale)
    out = {}
    for s, panel in (("real", U), ("sign_flip", p2.flip(U))):
        R, part = pc.windows(panel, dates)
        t0 = np.searchsorted(dates, R["d1"])
        sid = R["sid"].astype(int)
        R["pi"] = np.array([PI[t + M:t + M + H, j].mean() for t, j in zip(t0, sid)])
        R["dev"] = R["dlast"] < np.datetime64("2019-01-01")
        out[s] = R
    return out


def folds_of(A):
    stocks = np.unique(np.concatenate([A[s]["sid"] for s in A]))
    return {q: i % K for i, q in enumerate(np.random.default_rng(0).permutation(stocks))}


def split(R, fold, k):
    dev = np.flatnonzero(R["dev"])
    fk = np.array([fold[q] for q in R["sid"][dev]])
    ev, trall = dev[fk == k], dev[fk != k]
    st = np.unique(R["sid"][trall])
    es_st = np.random.default_rng(1 + k).choice(st, max(1, len(st) // 10), replace=False)
    m = np.isin(R["sid"][trall], es_st)
    return trall[~m], trall[m], ev


def interval(v):
    v = np.asarray(v, float)
    m, sd = v.mean(), v.std(ddof=1)
    return [round(float(m), 4), round(float(m - T90 * sd / np.sqrt(len(v))), 4), round(float(m + T90 * sd / np.sqrt(len(v))), 4)]


def quick():
    from sklearn.ensemble import HistGradientBoostingRegressor
    A = arms()
    fold = folds_of(A)
    res = {"n_dev": {s: int(A[s]["dev"].sum()) for s in A}, "oracle": [], "hgb_market": [], "hgb_ou": []}
    for k in range(K):
        r = {key: {} for key in ("oracle", "hgb_market", "hgb_ou")}
        for s in A:
            R = A[s]
            tr, es, ev = split(R, fold, k)
            r["oracle"][s] = rho(-R["pi"][ev], R["a"][ev]) if s == "real" else 0.0
            mv = np.nan_to_num(R["mvr"], nan=1.0)
            Xm = np.column_stack([mv[:, -20:].mean(1), mv[:, -5:].mean(1), mv.mean(1), R["closure"]])
            Xo = np.column_stack([R["closure"], np.log(R["sig"].astype(float))])
            for key, X in (("hgb_market", Xm), ("hgb_ou", Xo)):
                lo, hi = np.percentile(R["a"][tr], [1, 99])
                m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
                m.fit(X[np.r_[tr, es]], np.clip(R["a"][np.r_[tr, es]], lo, hi))
                r[key][s] = rho(m.predict(X[ev]), R["a"][ev])
        for key in r:
            res[key].append({"real": r[key]["real"], "null": r[key]["sign_flip"], "diff": r[key]["real"] - r[key]["sign_flip"]})
    summary = {key: {"real": interval([f["real"] for f in res[key]]), "null": interval([f["null"] for f in res[key]]),
                     "real_minus_null": interval([f["diff"] for f in res[key]])} for key in ("oracle", "hgb_market", "hgb_ou")}
    summary["n_dev"] = res["n_dev"]
    run.RES.mkdir(parents=True, exist_ok=True)
    (run.RES / "regime_control_quick.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def cv(arch: str):
    A = arms()
    fold = folds_of(A)
    f = run.RES / f"regime_control_cv_{arch}.json"
    res = json.loads(f.read_text()) if f.exists() else {"folds": {}}
    for s in A:
        R = A[s]
        W = {"a": R["a"], "X": c2.channels(R["Wf"], R["sig"], R["mvr"], "vol").astype(np.float32)}
        for k in range(K):
            key = f"{s}_{k}"
            if key in res["folds"]:
                continue
            run.check_budget(arch)
            t0 = time.time()
            tr, es, ev = split(R, fold, k)
            p, ep = run.fit_eval(W, arch, "base", tr, es, ev, f"regime_{arch}_{key}")
            (run.PRIV / f"ckpt_regime_{arch}_{key}.pt").unlink(missing_ok=True)
            res["folds"][key] = {"rho": rho(p, R["a"][ev]), "epochs": ep, "n": [len(tr), len(es), len(ev)],
                                 "seconds": round(time.time() - t0)}
            f.write_text(json.dumps(res, indent=1))
            print(f"  {arch} {key} rho {res['folds'][key]['rho']:+.3f} ({res['folds'][key]['seconds']} s)", flush=True)
    d = [res["folds"][f"real_{k}"]["rho"] - res["folds"][f"sign_flip_{k}"]["rho"] for k in range(K)]
    res["real"] = interval([res["folds"][f"real_{k}"]["rho"] for k in range(K)])
    res["null"] = interval([res["folds"][f"sign_flip_{k}"]["rho"] for k in range(K)])
    res["real_minus_null"] = interval(d)
    res["passes"] = bool(res["real_minus_null"][1] > 0)
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("real", "null", "real_minus_null", "passes")}, indent=1))


if __name__ == "__main__":
    if "--budget" in sys.argv:
        run.DEADLINE = time.time() + float(sys.argv[sys.argv.index("--budget") + 1])
    try:
        quick() if sys.argv[1] == "quick" else cv(sys.argv[2])
    except run.Budget:
        print("BUDGET: stopped cleanly; run again to continue", flush=True)
