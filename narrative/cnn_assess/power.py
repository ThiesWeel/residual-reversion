"""Part 7 (DESIGN.md): find a target and a measure with which a judge can show it works. Synthetic only. 5 December 2026.

On precheck 4a's market the truth is known: every stock's planted OU share pi and speed b, per 252 day segment.
An oracle judge that knows the planted pi of the scored days must pass a measure, or the measure has no power.

  python narrative/cnn_assess/power.py oracle        measures with the oracle judge (no training)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]
import cnn2lib as c2  # noqa: E402
import prechecks2 as p2  # noqa: E402
import poscontrol as pc  # noqa: E402

H = pc.H
M = pc.M


def truth(T: int, Nst: int, seed: int = 11, seg: int = 252) -> tuple:
    """The planted pi, b and s of prechecks2.segments_panel, day by day (T, Nst): the same draws in the same order."""
    rng = np.random.default_rng(seed)
    PI, BB, S = np.empty((T, Nst)), np.empty((T, Nst)), np.empty(Nst)
    for j in range(Nst):
        S[j] = 0.015 * rng.uniform(0.6, 1.4)
        rng.standard_normal(T), rng.standard_normal(T)
        nseg = T // seg + 1
        PI[:, j] = np.repeat(rng.uniform(0, 0.8, nseg), seg)[:T]
        BB[:, j] = np.repeat(rng.uniform(0.80, 0.97, nseg), seg)[:T]
    return PI, BB, S


def kalman_o(U: np.ndarray, PI, BB, S) -> np.ndarray:
    """The OU part o_t of every stock, filtered with the true parameters: Y_t = W_t + o_t (Y the running sum of u),
    W a random walk with variance (1 - pi) s^2, o_t = b o_{t-1} + noise with variance pi (1 + b) / 2 s^2."""
    T, N = U.shape
    Y = np.cumsum(U, 0)
    m = np.zeros((N, 2))
    P = np.zeros((N, 2, 2))
    P[:, 0, 0] = (1 - PI[0]) * S ** 2
    P[:, 1, 1] = 1e-12
    out = np.empty((T, N))
    for t in range(T):
        if t > 0:
            b = BB[t]
            m[:, 1] *= b
            P[:, 0, 1] *= b
            P[:, 1, 0] *= b
            P[:, 1, 1] *= b * b
            P[:, 0, 0] += (1 - PI[t]) * S ** 2
            P[:, 1, 1] += PI[t] * (1 + b) / 2 * S ** 2
        sv = P[:, 0, 0] + P[:, 1, 1] + P[:, 0, 1] + P[:, 1, 0] + 1e-14
        k = np.stack([P[:, 0, 0] + P[:, 0, 1], P[:, 1, 0] + P[:, 1, 1]], 1) / sv[:, None]
        e = Y[t] - m.sum(1)
        m = m + k * e[:, None]
        hp = np.stack([P[:, 0, 0] + P[:, 1, 0], P[:, 0, 1] + P[:, 1, 1]], 1)
        P = P - k[:, :, None] * hp[:, None, :]
        out[t] = m[:, 1]
    return out


def rank(v):
    from scipy.stats import rankdata
    return rankdata(v)


def rho(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def within_bins(pred, y, c, nb=10):
    """Rank correlation of pred with y inside bins of OU's predicted closure c (deciles), pooled: ranks are taken inside
    each bin and scaled to (0, 1), so the bet size cannot drive it."""
    edges = np.quantile(c, np.linspace(0, 1, nb + 1)[1:-1])
    b = np.searchsorted(edges, c)
    rp, ry = np.empty(len(y)), np.empty(len(y))
    for k in range(nb):
        i = np.flatnonzero(b == k)
        rp[i] = (rank(pred[i]) - 0.5) / len(i)
        ry[i] = (rank(y[i]) - 0.5) / len(i)
    return float(np.corrcoef(rp, ry)[0, 1])


def boot(fn, keep, B=500, seed=0):
    """fn(sample dict of arrays) -> float; real minus null with draws of stocks (the same stocks in both arms)."""
    rng = np.random.default_rng(seed)
    by = {s: {q: np.flatnonzero(keep[s]["sid"] == q) for q in np.unique(keep[s]["sid"])} for s in keep}
    sids = np.unique(np.concatenate([keep[s]["sid"] for s in keep]))
    d = []
    for _ in range(B):
        x = rng.choice(sids, len(sids))
        v = []
        for s in ("real", "sign_flip"):
            i = np.concatenate([by[s].get(q, np.zeros(0, int)) for q in x])
            v.append(fn({k: a[i] for k, a in keep[s].items()}))
        d.append(v[0] - v[1])
    pt = [fn(keep[s]) for s in ("real", "sign_flip")]
    return {"real": pt[0], "null": pt[1], "real_minus_null": pt[0] - pt[1], "ci90": [float(np.percentile(d, 5)), float(np.percentile(d, 95))]}


def test_windows(part_name="test"):
    dates = np.load(c2.PRIVATE / "axes.npz")["dates"]
    U = p2.segments_panel(len(dates), 400)
    PI, BB, S = truth(len(dates), 400)
    O = kalman_o(U, PI, BB, S)
    keep = {}
    for s, panel in (("real", U), ("sign_flip", p2.flip(U))):
        R, part = pc.windows(panel, dates)
        i = np.flatnonzero(part == part_name) if part_name else np.flatnonzero(np.isin(part, ("train", "val", "test")))
        t0 = np.searchsorted(dates, R["d1"][i])
        sid = R["sid"][i].astype(int)
        cols = lambda A, a, b: np.array([A[t + a:t + b, j].mean() for t, j in zip(t0, sid)])
        keep[s] = {"sid": sid, "y": R["y"][i], "c": R["closure"][i], "a": R["a"][i],
                   "pi_score": cols(PI, M, M + H), "pi_fit": cols(PI, 0, M), "b_score": cols(BB, M, M + H)}
        if s == "real":    # the true expected closure: o at the last fit day, decayed with the true b, in the gap's sign
            o_last = O[t0 + M - 1, sid]
            Yw = np.cumsum(panel, 0)
            gap = np.array([Yw[t + M - 1, j] - Yw[t:t + M, j].mean() for t, j in zip(t0, sid)])
            dec = np.array([1 - np.mean(np.cumprod(BB[t + M:t + M + H, j])) for t, j in zip(t0, sid)])
            sig = R["sig"][i].astype(float)
            keep[s]["c_true"] = np.sign(gap) * o_last * dec / sig
        else:
            keep[s]["c_true"] = np.zeros(len(i))
    return keep


if __name__ == "__main__" and "oracle" in sys.argv:
    keep = test_windows(None if "all" in sys.argv else "test")
    import json
    out = {
        "oracle pi rank with y": boot(lambda k: rho(k["pi_score"], k["y"]), keep),
        "oracle pi within closure bins with y": boot(lambda k: within_bins(k["pi_score"], k["y"], k["c"]), keep),
        "oracle pi (fit days) within closure bins with y": boot(lambda k: within_bins(k["pi_fit"], k["y"], k["c"]), keep),
        "oracle minus pi rank with a": boot(lambda k: rho(-k["pi_score"], k["a"]), keep),
        "OU closure rank with y": boot(lambda k: rho(k["c"], k["y"]), keep),
        "oracle true closure rank with y": boot(lambda k: rho(k["c_true"], k["y"]) if k["c_true"].std() > 0 else 0.0, keep),
        "oracle true closure within closure bins with y": boot(lambda k: within_bins(k["c_true"], k["y"], k["c"]) if k["c_true"].std() > 0 else 0.0, keep),
    }
    for k, v in out.items():
        print(f"{k:50s} real {v['real']:+.3f} null {v['null']:+.3f} diff {v['real_minus_null']:+.3f} ({v['ci90'][0]:+.3f}, {v['ci90'][1]:+.3f})")
    print("windows", {s: len(keep[s]["y"]) for s in keep}, "mean pi real", keep["real"]["pi_score"].mean().round(3))


# ---- judges on scalar inputs, 5 fold CV by stock (as on CRSP) ----

SPANS = (116, 252, 504)


def span_stats(u: np.ndarray) -> list:
    """Variance ratios at 5, 10 and 20 days, lag one autocorrelation of the daily moves, and the AR(1) coefficient of
    the demeaned running sum, over one span of daily moves."""
    Y = np.cumsum(u)
    v = u.var()
    out = [np.var(Y[q:] - Y[:-q]) / (q * v) if v > 0 else 1.0 for q in (5, 10, 20)]
    out.append(np.corrcoef(u[1:], u[:-1])[0, 1])
    Yd = Y - Y.mean()
    out.append(np.dot(Yd[1:], Yd[:-1]) / np.dot(Yd[:-1], Yd[:-1]))
    return out


def judge_data():
    """All screened windows of both arms with scalar inputs: the OU fit (phi, closure, gap) and span_stats over the
    116, 252 and 504 days that end on the last fit day; the oracle pi as a reference."""
    dates = np.load(c2.PRIVATE / "axes.npz")["dates"]
    U = p2.segments_panel(len(dates), 400)
    PI, BB, S = truth(len(dates), 400)
    D = {}
    for s, panel in (("real", U), ("sign_flip", p2.flip(U))):
        R, part = pc.windows(panel, dates)
        t0 = np.searchsorted(dates, R["d1"])
        sid = R["sid"].astype(int)
        e = t0 + M - 1
        F = []
        for t, j in zip(e, sid):
            row = []
            for L in SPANS:
                a = max(0, t - L + 1)
                row += span_stats(panel[a:t + 1, j])
            F.append(row)
        F = np.array(F)
        gap = np.where(R["closure"] > 0, R["closure"], 0)
        X = np.column_stack([F, R["closure"], np.log(R["sig"].astype(float))])
        D[s] = {"X": X, "a": R["a"], "y": R["y"], "c": R["closure"], "sid": sid,
                "pi": np.array([PI[t + M:t + M + H, j].mean() for t, j in zip(t0, sid)])}
        print(s, X.shape, flush=True)
    return D


def cv_judge(D, target="a", model="hgb", cols=None, k=5):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    stocks = np.unique(np.concatenate([D[s]["sid"] for s in D]))
    fold = {q: i % k for i, q in enumerate(np.random.default_rng(0).permutation(stocks))}
    res = []
    for f in range(k):
        r = {}
        for s in ("real", "sign_flip"):
            d = D[s]
            fk = np.array([fold[q] for q in d["sid"]])
            tr, te = fk != f, fk == f
            X = d["X"] if cols is None else d["X"][:, cols]
            y = d["a"] if target == "a" else d["y"] - d["c"]
            lo, hi = np.percentile(y[tr], [1, 99])
            m = (HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0) if model == "hgb"
                 else LinearRegression()).fit(X[tr], np.clip(y[tr], lo, hi))
            p = m.predict(X[te])
            r[s] = {"a_rank": rho(p, d["a"][te]) * (1 if target == "a" else -1),
                    "within": within_bins(p if target != "a" else -p, d["y"][te], d["c"][te]),
                    "oracle_a": rho(-d["pi"][te], d["a"][te]), "oracle_within": within_bins(d["pi"][te], d["y"][te], d["c"][te])}
        res.append({m_: r["real"][m_] - r["sign_flip"][m_] for m_ in r["real"]} | {f"{m_}_real": r["real"][m_] for m_ in r["real"]})
    import pandas as pd
    T = pd.DataFrame(res)
    out = {}
    for c_ in ("a_rank", "within", "oracle_a", "oracle_within"):
        mu, sd = T[c_].mean(), T[c_].std(ddof=1)
        out[c_] = (round(mu, 3), round(mu - 2.1318 * sd / np.sqrt(k), 3), round(mu + 2.1318 * sd / np.sqrt(k), 3))
    return out


def run_judges():
    import pickle
    f = Path(__file__).resolve().parents[2] / "outputs" / "narrative" / "cnn_assess" / "power_judge_data.pkl"
    if f.exists():
        D = pickle.load(open(f, "rb"))
    else:
        D = judge_data()
        pickle.dump(D, open(f, "wb"))
    # inputs: 0..4 span 116, 5..9 span 252, 10..14 span 504, 15 closure, 16 log sigma
    sets = {"fit window (116 d) + closure": list(range(5)) + [15, 16],
            "+ 252 d history": list(range(10)) + [15, 16],
            "+ 504 d history": list(range(17))}
    for name, cols in sets.items():
        for target in ("a", "r"):
            print(f"{name:32s} target {target}: ", cv_judge(D, target, "hgb", cols), flush=True)
    # how well the inputs know the planted pi (real arm)
    d = D["real"]
    print("rank corr with planted pi:", {n: round(rho(d["X"][:, i], d["pi"]), 3) for i, n in
          enumerate([f"{q}_{L}" for L in SPANS for q in ("vr5", "vr10", "vr20", "ac1", "ar1")])})


if __name__ == "__main__" and "judges" in sys.argv:
    run_judges()
