"""R1c of the regime history design (DESIGN.md): the history's effect on OU's performance. 5 December 2026.
Synthetic only.

  python narrative/regime_history/run_perf.py [--smoke]      the runs (resume: finished blocks are skipped)
  python narrative/regime_history/run_perf.py --report       the measures and the reading rule

R1's market with 10 calm days after the five spells. For each plant, seed and history: the residuals of the last 116
spell days and the 10 days after (rolling PCA of two_stage_residuals, k = 18), OU's fit on the 116 days, its predicted
closure over the 10 days after and the realised closure. The same on the true residual (the oracle).
Files outputs/narrative/regime_history/p_<plant>_<seed>_<block>.npz (synthetic); aggregates
results/narrative/regime_history/r1c_summary.csv and r1c_paths.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as r1  # noqa: E402  (also puts the package and cnn_crsp on the path)
from residual_reversion import synthetic  # noqa: E402
from residual_reversion.factor_residuals import fit_window  # noqa: E402
import cnn2lib as c2  # noqa: E402

H = 10
TC = r1.T + H                                    # 512 days: 252 calm, five spells of 50, 10 calm days after
M, N, K, WIN = r1.M, r1.N, r1.K, r1.WIN
RES = r1.ROOT / "results" / "narrative" / "regime_history"
PATHS = ["AAAAA", "BBBBB", "CCCCC", "AABCA", "CABBA", "BCACB"]


def market(plant: str, seed: int):
    share, b = r1.PLANTS[plant]
    return synthetic.simulate_market(T=TC, N=N, n_industries=r1.NI, n_style=r1.NS, ou_share=share, b=b, seed=seed)


def closure(dY: np.ndarray) -> tuple:
    """dY (M + H, N): the fit days' daily residual moves, then the H days after. Returns phi, predicted closure c,
    realised closure y (both in units of the fit days' sd of the moves)."""
    X = np.cumsum(dY, axis=0)
    Y = X - X[:M].mean(0)
    y0, y1 = Y[:M - 1], Y[1:M]
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.clip(np.sum(y0 * y1, 0) / np.sum(y0 ** 2, 0), *c2.PHI_CLIP)
    sig = dY[:M].std(0, ddof=1)
    gap = np.abs(Y[M - 1]) / sig
    c = gap * (1 - np.mean(phi[None, :] ** np.arange(1, H + 1)[:, None], 0))
    y = (np.abs(Y[M - 1]) - np.abs(Y[M:]).mean(0)) / sig
    return phi, c, y


def one_history(m, hist: str, k_pca: int = K) -> tuple:
    rf = float(m.panel.rf.iloc[0])
    x = r1.returns(m, hist)                      # spells at days 252 to 501; days 502 to 511 keep the calm loadings
    r = x + rf
    core = np.arange(N)
    t0 = TC - H - M
    dY = np.full((M + H, N), np.nan)
    for i, t in enumerate(range(t0, TC)):
        fit = fit_window(x[t - WIN:t], core, k_pca)
        zt = (x[t] - fit.m) / fit.s
        fitted = fit.m + fit.s * (fit.V @ (fit.V.T @ zt))
        dY[i] = np.log1p(r[t]) - np.log1p(rf + fitted)
    return closure(dY)


def run_file(plant: str, seed: int, hists, path=None, k_pca: int = K) -> dict:
    t0 = time.time()
    m = market(plant, seed)
    out = {"phi": [], "c": [], "y": []}
    for h in hists:
        for k, v in zip(out, one_history(m, h, k_pca)):
            out[k].append(v)
    res = {k: np.array(v) for k, v in out.items()}
    po, co, yo = closure(m.idio.values[TC - H - M:])
    res.update(hist=np.array(hists), phi_oracle=po, c_oracle=co, y_oracle=yo, seconds=time.time() - t0)
    if path is not None:
        r1.OUT.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".part.npz"), **res)
        path.with_suffix(".part.npz").replace(path)
    return res


def runs():
    if "--smoke" in sys.argv:
        r = run_file("ou", 0, ["AAAAA", "BBBBB", "CCCCC", "AABCA"])
        sk = [rank_rho(r["c"][i], r["y"][i]) for i in range(4)]
        print(f"smoke: {r['seconds']:.1f} s for 4 histories; skill", np.round(sk, 3),
              "oracle", round(rank_rho(r["c_oracle"], r["y_oracle"]), 3))
        return
    k_pca = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else K
    plants = r1.PLANTS if k_pca == K else {"ou": r1.PLANTS["ou"]}          # other k: the planted market only, as R1b
    tag = "" if k_pca == K else f"_k{k_pca}"
    for plant in plants:
        for seed in r1.SEEDS:
            for b in range(len(r1.HIST) // r1.BLOCK):
                f = r1.OUT / f"p_{plant}_{seed}_{b}{tag}.npz"
                if f.exists():
                    continue
                r = run_file(plant, seed, r1.HIST[b * r1.BLOCK:(b + 1) * r1.BLOCK], path=f, k_pca=k_pca)
                print(f"  {plant}{tag} seed {seed} block {b} done ({r['seconds']:.0f} s)", flush=True)
    print(f"R1c{tag} DONE", flush=True)


def rank_rho(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import rankdata
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1]) if ok.sum() > 2 else np.nan


def load(plant: str, seed: int, tag: str = "") -> dict:
    P = [dict(np.load(r1.OUT / f"p_{plant}_{seed}_{b}{tag}.npz")) for b in range(len(r1.HIST) // r1.BLOCK)]
    R = {k: np.concatenate([p[k] for p in P]) for k in ("phi", "c", "y", "hist")}
    R.update({k: P[0][k] for k in ("phi_oracle", "c_oracle", "y_oracle")})
    assert list(R["hist"]) == r1.HIST
    return R


def measures(R: dict, B: int = 200, seed: int = 0) -> dict:
    nh = len(R["hist"])
    a = np.abs(R["y"] - R["c"])
    skill = np.array([rank_rho(R["c"][h], R["y"][h]) for h in range(nh)])
    rng = np.random.default_rng(seed)
    samp = []
    for h in range(nh):
        d = [rank_rho(R["c"][h][i], R["y"][h][i]) for i in (rng.integers(0, N, N) for _ in range(B))]
        samp.append(np.std(d, ddof=1))
    scr = c2.screen(R["phi"], "al")
    skill_scr = np.array([rank_rho(R["c"][h][scr[h]], R["y"][h][scr[h]]) for h in range(nh)])
    y_scr = np.array([R["y"][h][scr[h]].mean() for h in range(nh)])
    hl = c2.half_life(R["phi"])
    hl_o = c2.half_life(R["phi_oracle"])
    hl_spread = (np.percentile(hl, 95, axis=0) - np.percentile(hl, 5, axis=0)) / hl_o
    # spell effects on skill: one hot of B and C by position (A is the base)
    Xs = np.array([[h[p] == t for p in range(r1.NSPELL) for t in "BC"] for h in R["hist"]], float)
    Xs = np.column_stack([np.ones(nh), Xs])
    coef, *_ = np.linalg.lstsq(Xs, skill, rcond=None)
    fitted = Xs @ coef
    r2_spells = 1 - np.sum((skill - fitted) ** 2) / np.sum((skill - skill.mean()) ** 2)
    scr_o = c2.screen(R["phi_oracle"], "al")
    out = {
        "skill_mean": skill.mean(), "skill_sd": skill.std(ddof=1), "skill_p5": np.percentile(skill, 5),
        "skill_p95": np.percentile(skill, 95), "skill_oracle": rank_rho(R["c_oracle"], R["y_oracle"]),
        "skill_sampling_sd": float(np.mean(samp)), "ratio": skill.std(ddof=1) / float(np.mean(samp)),
        "skill_screened_mean": np.nanmean(skill_scr), "skill_screened_p5": np.nanpercentile(skill_scr, 5),
        "skill_screened_p95": np.nanpercentile(skill_scr, 95),
        "skill_screened_oracle": rank_rho(R["c_oracle"][scr_o], R["y_oracle"][scr_o]),
        "closure_screened_mean": y_scr.mean(), "closure_screened_p5": np.percentile(y_scr, 5),
        "closure_screened_p95": np.percentile(y_scr, 95), "closure_screened_oracle": R["y_oracle"][scr_o].mean(),
        "share_screened_p5": np.percentile(scr.mean(1), 5), "share_screened_p95": np.percentile(scr.mean(1), 95),
        "stock_sd_c_over_histories": np.median(R["c"].std(0, ddof=1)), "sd_c_over_stocks": np.median(R["c"].std(1, ddof=1)),
        "stock_sd_a_over_histories": np.median(a.std(0, ddof=1)), "sd_a_over_stocks": np.median(a.std(1, ddof=1)),
        "half_life_spread_rel_oracle": np.nanmedian(hl_spread),
        "spells_r2_on_skill": r2_spells, "spells_max_abs_effect": np.max(np.abs(coef[1:])),
    }
    paths = {p: {"skill": skill[R["hist"] == p][0], "skill_screened": skill_scr[R["hist"] == p][0],
                 "closure_screened": y_scr[R["hist"] == p][0]} for p in PATHS}
    by_hist = pd.DataFrame({"hist": R["hist"], "skill": skill, "skill_screened": skill_scr, "closure_screened": y_scr,
                            "share_screened": scr.mean(1), "median_half_life": np.nanmedian(hl, 1)})
    return out, paths, by_hist


def report():
    rows, prow, hrows = [], [], []
    cases = [(p, "", p) for p in r1.PLANTS] + [("ou", f"_k{k}", f"ou_k{k}") for k in (6, 50)
                                                if (r1.OUT / f"p_ou_{r1.SEEDS[-1]}_8_k{k}.npz").exists()]
    for plant, tag, label in cases:
        for seed in r1.SEEDS:
            out, paths, by_hist = measures(load(plant, seed, tag))
            rows.append({"plant": label, "seed": seed, **out})
            prow += [{"plant": label, "seed": seed, "path": p, **v} for p, v in paths.items()]
            hrows.append(by_hist.assign(plant=label, seed=seed))
    S, P = pd.DataFrame(rows), pd.DataFrame(prow)
    RES.mkdir(parents=True, exist_ok=True)
    S.to_csv(RES / "r1c_summary.csv", index=False)
    P.to_csv(RES / "r1c_paths.csv", index=False)
    pd.concat(hrows).to_csv(RES / "r1c_by_history.csv", index=False)        # synthetic, one row per history
    pd.set_option("display.width", 250)
    print(S.round(4).T.to_string())
    print(P.round(3).to_string(index=False))
    ou = S[S.plant == "ou"]
    holds = bool((ou["ratio"] >= 0.25).all())
    print(f"reading rule (planted, ratio >= 0.25 in every seed): ratio {ou['ratio'].min():.2f} to {ou['ratio'].max():.2f}; holds: {holds}")
    for label in sorted(set(S.plant) - set(r1.PLANTS)):
        q = S[S.plant == label]
        print(f"{label} (same rule): ratio {q['ratio'].min():.2f} to {q['ratio'].max():.2f}; holds: {bool((q['ratio'] >= 0.25).all())}")


if __name__ == "__main__":
    report() if "--report" in sys.argv else runs()
