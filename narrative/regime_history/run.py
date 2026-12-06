"""R1 and R2 of the regime history design (DESIGN.md), one pass. 5 December 2026. Synthetic only.

  python narrative/regime_history/run.py [--smoke] [--budget S] [--k K]     --k 6 or 50: R1b, the OU fit only

For each plant, seed and history (3^5 = 243 orders of the spell types A, B, C): the residuals of the last 116 days
(the PCA of two_stage_residuals, k = 18), the OU fit of every stock on them, and the B signals of the assessment
design on the last day. One file per plant, seed and block of 27 histories, outputs/narrative/regime_history/h_<plant>_<seed>_<block>.npz;
finished files are skipped, so the run resumes. --budget S: stop cleanly before a block that may not finish in S s.
"""
import importlib.util
import itertools
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "narrative" / "cnn_crsp")]
from residual_reversion import synthetic  # noqa: E402
from residual_reversion.factor_residuals import fit_window  # noqa: E402
import cnn2lib as c2  # noqa: E402

_spec = importlib.util.spec_from_file_location("cnn_assess_features", ROOT / "narrative" / "cnn_assess" / "features.py")
fe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fe)

OUT = ROOT / "outputs" / "narrative" / "regime_history"
N, NI, NS, K, WIN, M = 300, 14, 3, 18, 252, 116
SPELL, NSPELL, STRESS = 50, 5, 3.0
T = WIN + SPELL * NSPELL                     # 502 days: 252 calm, then the five spells
PLANTS = {"rw": (0.0, 0.9), "ou": (0.3, 0.9)}
SEEDS = tuple(range(5))
HIST = ["".join(h) for h in itertools.product("ABC", repeat=NSPELL)]
MKT_NAMES = ["s50_b1", "s50_b2", "s50_b3", "s50_b4", "s50_b5", "top18", "mismatch", "rescorr20"]
STOCK_NAMES = ["r2f", "ldrift", "leak"]


def market(plant: str, seed: int):
    share, b = PLANTS[plant]
    return synthetic.simulate_market(T=T, N=N, n_industries=NI, n_style=NS, ou_share=share, b=b, seed=seed)


def returns(m, hist: str) -> np.ndarray:
    """Excess returns of one history: the same factor shocks and own shocks, the factor part set by the spells."""
    f = m.factors.values.copy()
    B0 = m.loadings[0]
    Brot = B0.copy()
    Brot[:, 1:1 + NI] = np.roll(B0[:, 1:1 + NI], 1, axis=1)          # industry j -> j + 1, the last -> the first
    x = f @ B0.T
    for k, typ in enumerate(hist):
        d = slice(WIN + SPELL * k, WIN + SPELL * (k + 1))
        if typ == "B":
            fd = f[d].copy()
            fd[:, 0] *= STRESS
            x[d] = fd @ B0.T
        elif typ == "C":
            x[d] = f[d] @ Brot.T
    return x + m.idio.values


def ou_phi(dy: np.ndarray) -> np.ndarray:
    """phi of each column's cumulative series, as cnn2lib.window_block (demeaned, no intercept, clipped)."""
    X = np.cumsum(dy, axis=0)
    Y = X - X.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(np.sum(Y[:-1] * Y[1:], 0) / np.sum(Y[:-1] ** 2, 0), *c2.PHI_CLIP)


def one_history(m, hist: str, k_pca: int = K) -> dict:
    """Residuals of the last M days (two_stage_residuals' PCA, all stocks in the core), the OU fit, the B signals.
    With k_pca other than K (R1b) only the OU fit."""
    rf = float(m.panel.rf.iloc[0])
    x = returns(m, hist)
    r = x + rf
    dY = np.full((T, N), np.nan)
    core = np.arange(N)
    fits = {}
    t_last = T - 1
    for t in range(T - M, T):
        fit = fit_window(x[t - WIN:t], core, k_pca)
        zt = (x[t] - fit.m) / fit.s
        fitted = fit.m + fit.s * (fit.V @ (fit.V.T @ zt))
        dY[t] = np.log1p(r[t]) - np.log1p(rf + fitted)
        if t in (T - M, t_last):
            fits[t] = fit
    if k_pca != K:
        return {"phi": ou_phi(dY[T - M:])}
    D = {"x": x, "r": r, "rf": np.full(T, rf), "dY": dY, "elig": np.ones((T, N), bool),
         "counts": np.vstack([np.zeros(N, int), np.cumsum(np.ones((T, N), int), axis=0)])}
    fit = fits[t_last]
    V = fit.V[:, :K]
    f50 = fit_window(x[t_last - 50:t_last], core, K)
    mk = [fe.recent_share(D, t_last - SPELL * (NSPELL - 1 - k), SPELL) for k in range(NSPELL)]
    mk += [fit.lam[:K].sum() / N, fe.distance(fe.ortho(V), fe.ortho(f50.V[:, :K])), fe.rescorr(D, t_last)]
    _, Qa, Qb = fe.common(core, V, core, fits[T - M].V[:, :K])
    cols, leak = fe.leakage(D, t_last, fit)
    lk = np.full(N, np.nan)
    lk[cols] = leak
    stock = np.column_stack([(V ** 2) @ fit.lam[:K], fe.loading_move(Qa, Qb), lk])
    return {"phi": ou_phi(dY[T - M:]), "mkt": np.array(mk), "stock": stock}


def run_file(plant: str, seed: int, hists=HIST, path=None, k_pca: int = K) -> dict:
    t0 = time.time()
    m = market(plant, seed)
    out = {"phi": [], "mkt": [], "stock": []} if k_pca == K else {"phi": []}
    for h in hists:
        r = one_history(m, h, k_pca)
        for k in out:
            out[k].append(r[k])
    B0 = m.loadings[0]
    res = {k: np.array(v) for k, v in out.items()}
    res.update(hist=np.array(hists), phi_oracle=ou_phi(m.idio.values[T - M:]), loadings=B0,
               industry=np.asarray(m.panel.industry)[0].astype(int), mkt_names=MKT_NAMES, stock_names=STOCK_NAMES,
               seconds=time.time() - t0)
    if path is not None:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".part.npz"), **res)
        path.with_suffix(".part.npz").replace(path)
    return res


BLOCK = 27                                   # histories per saved block (9 blocks per plant and seed)


def main():
    smoke = "--smoke" in sys.argv
    deadline = time.time() + float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else None
    if smoke:
        r = run_file("ou", 0, hists=["AAAAA", "BBBBB", "CCCCC", "ABCAB"])
        print(f"smoke: {r['seconds']:.1f} s for 4 histories; mean phi", r["phi"].mean(1).round(4),
              "oracle", round(float(r["phi_oracle"].mean()), 4))
        print("market signals\n", r["mkt"].round(3))
        return
    k_pca = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else K
    plants = PLANTS if k_pca == K else {"ou": PLANTS["ou"]}            # R1b: the planted market only
    tag = "" if k_pca == K else f"_k{k_pca}"
    per_block = 120.0
    for plant in plants:
        for seed in SEEDS:
            for b in range(len(HIST) // BLOCK):
                f = OUT / f"h_{plant}_{seed}_{b}{tag}.npz"
                if f.exists():
                    per_block = max(per_block, float(np.load(f)["seconds"]))
                    continue
                if deadline is not None and time.time() + 1.2 * per_block > deadline:
                    print("BUDGET: stopped cleanly; run again to continue", flush=True)
                    return
                r = run_file(plant, seed, hists=HIST[b * BLOCK:(b + 1) * BLOCK], path=f, k_pca=k_pca)
                per_block = max(per_block, r["seconds"])
                print(f"  {plant} seed {seed} block {b} done ({r['seconds']:.0f} s)", flush=True)
    print("R1 R2 DONE" if k_pca == K else f"R1b k {k_pca} DONE", flush=True)


if __name__ == "__main__":
    main()
