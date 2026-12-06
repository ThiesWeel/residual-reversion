"""The path design of notebook 01b. 6 December 2026. Synthetic only.

  python narrative/regime_history/run_paths.py [--smoke] [--budget S]     finished histories are kept, so it resumes

Seven regime blocks of 50 days (A calm, B stress, C rotation), drawn at random for each history, then 400 days that
are identical in every history (the same factors, loadings and shocks). Each day's residual comes from the rolling
PCA of the 252 days before it (k = 18). OU is fitted on 116 days and scored on the 10 after, with the fit end rolled
one day at a time from day 20 of the identical days to day 389. The fit days leave the blocks at identical day 116
and the PCA windows behind them at day 367, after which every history gives the same residuals.
Per stock fits in outputs/narrative/regime_history/paths_<plant>_<seed>.npz (synthetic); aggregates in
results/narrative/regime_history/paths_<plant>_<seed>.csv and paths_stocks_<plant>_<seed>.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as r1  # noqa: E402
import run_perf as rp  # noqa: E402
from residual_reversion import synthetic  # noqa: E402
from residual_reversion.factor_residuals import fit_window  # noqa: E402

N, NI, K, WIN, M, H = r1.N, r1.NI, r1.K, r1.WIN, r1.M, rp.H
BLOCK, NB, TAIL = 50, 7, 400
S1 = BLOCK * NB                                  # 350: the first identical day
TD = S1 + TAIL                                   # 750 days
ENDS = np.arange(S1 + 19, S1 + TAIL - H)         # last fit day, identical days 20 to 390 (1 based)
NHIST = 40
SHOW = 8                                         # stocks whose fits per history are kept in the public csv


def histories(seed: int = 0) -> list:
    rng = np.random.default_rng(1000 + seed)
    h = ["A" * NB] + ["".join(rng.choice(list("ABC"), NB)) for _ in range(NHIST - 1)]
    return h


def market(plant: str, seed: int):
    share, b = r1.PLANTS[plant]
    return synthetic.simulate_market(T=TD, N=N, n_industries=NI, n_style=r1.NS, ou_share=share, b=b, seed=seed)


def returns(m, hist: str) -> np.ndarray:
    f = m.factors.values.copy()
    B0 = m.loadings[0]
    Brot = B0.copy()
    Brot[:, 1:1 + NI] = np.roll(B0[:, 1:1 + NI], 1, axis=1)
    x = f @ B0.T
    for k, typ in enumerate(hist):
        d = slice(BLOCK * k, BLOCK * (k + 1))
        if typ == "B":
            fd = f[d].copy()
            fd[:, 0] *= r1.STRESS
            x[d] = fd @ B0.T
        elif typ == "C":
            x[d] = f[d] @ Brot.T
    return x + m.idio.values


def residuals(m, hist: str) -> np.ndarray:
    """Daily residual moves from the first fit day on (rolling PCA of the 252 days before each day)."""
    x = returns(m, hist)
    rf = float(m.panel.rf.iloc[0])
    t0 = ENDS[0] - M + 1
    dY = np.full((TD, N), np.nan)
    for t in range(t0, TD):
        fit = fit_window(x[t - WIN:t], np.arange(N), K)
        z = (x[t] - fit.m) / fit.s
        dY[t] = np.log1p(x[t] + rf) - np.log1p(rf + fit.m + fit.s * (fit.V @ (fit.V.T @ z)))
    return dY


def rolled(dY: np.ndarray):
    """phi, predicted and realised closure per fit end and stock."""
    out = [rp.closure(dY[e - M + 1:e + 1 + H]) for e in ENDS]
    return tuple(np.array(v, dtype=np.float32) for v in zip(*out))


def rank(a):
    return np.argsort(np.argsort(a, axis=-1), axis=-1).astype(float)


def skill(c, y):
    rc, ry = rank(c), rank(y)
    rc -= rc.mean(-1, keepdims=True); ry -= ry.mean(-1, keepdims=True)
    return (rc * ry).sum(-1) / np.sqrt((rc ** 2).sum(-1) * (ry ** 2).sum(-1))


def run(plant: str, seed: int, hists=None, deadline=None):
    t0 = time.time()
    hists = hists or histories(seed)
    m = market(plant, seed)
    P, C, Y = [], [], []
    for i, h in enumerate(hists):
        f = r1.OUT / "paths_parts" / f"{plant}_{seed}_{i:02d}_{h}.npz"
        if not f.exists():
            if deadline is not None and time.time() > deadline:
                print("stopped for time; run again to resume", flush=True)
                return
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, *rolled(residuals(m, h)))
        d = np.load(f)
        P.append(d["arr_0"]); C.append(d["arr_1"]); Y.append(d["arr_2"])
    P, C, Y = np.array(P), np.array(C), np.array(Y)          # (histories, fit ends, stocks)
    idio = np.full((TD, N), np.nan); idio[ENDS[0] - M + 1:] = m.idio.values[ENDS[0] - M + 1:]
    po, co, yo = rolled(idio)
    r1.OUT.mkdir(parents=True, exist_ok=True)
    np.savez(r1.OUT / f"paths_{plant}_{seed}.npz", phi=P, c=C, y=Y, hist=np.array(hists), ends=ENDS,
             phi_oracle=po, c_oracle=co, y_oracle=yo)
    screen = (-1 / np.log(np.clip(P, 1e-9, 1 - 1e-9)) < 30).astype(float)                 # A&L: mean reversion time under 30 days
    inter = np.einsum("aes,bes->eab", screen, screen); n = screen.sum(-1).T
    jac = inter / (n[:, :, None] + n[:, None, :] - inter)
    iu = np.triu_indices(len(hists), 1)
    sk = skill(C, Y)
    day = ENDS - S1 + 1
    agg = pd.DataFrame({"day": day,
                        "phi_sd_median_stock": np.median(P.std(0), axis=1),
                        "mean_phi_sd": P.mean(2).std(0),
                        "screen_overlap": jac[:, iu[0], iu[1]].mean(1),
                        "skill_oracle": skill(co, yo), "skill_mean": sk.mean(0), "skill_sd": sk.std(0),
                        "skill_p5": np.percentile(sk, 5, 0), "skill_p95": np.percentile(sk, 95, 0)})
    res = r1.ROOT / "results" / "narrative" / "regime_history"
    agg.to_csv(res / f"paths_{plant}_{seed}.csv", index=False)
    order = np.argsort(np.median(po, 0))
    pick = order[np.linspace(N * 0.2, N * 0.8, SHOW).astype(int)]
    rows = [dict(stock=int(s), hist=h, day=int(d), phi=float(P[i, k, s]), phi_oracle=float(po[k, s]))
            for s in pick for i, h in enumerate(hists) for k, d in enumerate(day)]
    pd.DataFrame(rows).to_csv(res / f"paths_stocks_{plant}_{seed}.csv", index=False)
    pd.DataFrame({"hist": hists, **{f"skill_day{d}": sk[:, k] for k, d in enumerate(day) if d in (20, 60, 116, 240, 368)}}
                 ).to_csv(res / f"paths_skill_{plant}_{seed}.csv", index=False)
    print(plant, seed, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        t = time.time(); run("ou", 99, hists=["AAAAAAA", "BCABCAB"]); print("smoke", time.time() - t)
    else:
        budget = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else None
        deadline = time.time() + budget if budget else None
        for plant in ("ou", "rw"):
            run(plant, 0, deadline=deadline)
