"""R1d of the regime history design (DESIGN.md): the PCA's memory alone. 6 December 2026. Synthetic only.

  python narrative/regime_history/run_memory.py [--smoke]          the runs (finished plant and seed files are skipped)
  python narrative/regime_history/run_memory.py --report           the measures and the reading rule

R1's market with three spells (27 orders), then 126 calm days that are the same in every history. Each of the last
126 days gets its residual from the rolling PCA of the 252 days before it (k = 18); OU is fitted on the first 116 and
scored on the 10 after, as R1c. Files outputs/narrative/regime_history/m_<plant>_<seed>.npz (synthetic); aggregates
results/narrative/regime_history/r1d_summary.csv and r1d_spells.csv.
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as r1  # noqa: E402  (also puts the package and cnn_crsp on the path)
import run_perf as rp  # noqa: E402
from residual_reversion import synthetic  # noqa: E402
from residual_reversion.factor_residuals import fit_window  # noqa: E402
import cnn2lib as c2  # noqa: E402

NSP = 3
M, H, N, K, WIN, SPELL = rp.M, rp.H, r1.N, r1.K, r1.WIN, r1.SPELL
TAIL = M + H                                     # 126 calm days, the same in every history
TD = WIN + SPELL * NSP + TAIL                    # 528 days
S0, S1 = WIN, WIN + SPELL * NSP                  # the spells: days S0 to S1 - 1 (0 based)
HIST = ["".join(h) for h in itertools.product("ABC", repeat=NSP)]
RULE = 0.15


def market(plant: str, seed: int):
    share, b = r1.PLANTS[plant]
    return synthetic.simulate_market(T=TD, N=N, n_industries=r1.NI, n_style=r1.NS, ou_share=share, b=b, seed=seed)


def reach() -> dict:
    """How many spell days each PCA window holds, for the fit days and the scoring days."""
    t = np.arange(S1, TD)
    n = np.clip(np.minimum(t, S1) - np.maximum(t - WIN, S0), 0, None)
    return {"fit_days_reaching": int((n[:M] > 0).sum()), "fit_spell_days_first": int(n[0]),
            "fit_spell_days_last": int(n[M - 1]), "score_spell_days_first": int(n[M]), "score_spell_days_last": int(n[-1])}


def one_history(m, hist: str, x0=None) -> tuple:
    rf = float(m.panel.rf.iloc[0])
    x = r1.returns(m, hist)                      # spells at days 252 to 401; days 402 on keep the calm loadings
    if x0 is not None:
        assert np.array_equal(x[S1:], x0[S1:]), "the calm tail differs between histories"
    r = x + rf
    core = np.arange(N)
    dY = np.full((TAIL, N), np.nan)
    for i, t in enumerate(range(S1, TD)):
        fit = fit_window(x[t - WIN:t], core, K)
        zt = (x[t] - fit.m) / fit.s
        fitted = fit.m + fit.s * (fit.V @ (fit.V.T @ zt))
        dY[i] = np.log1p(r[t]) - np.log1p(rf + fitted)
    return rp.closure(dY), x


def run_file(plant: str, seed: int, hists=HIST, path=None) -> dict:
    t0 = time.time()
    m = market(plant, seed)
    out = {"phi": [], "c": [], "y": []}
    x0 = None
    for h in hists:
        res, x = one_history(m, h, x0)
        x0 = x if x0 is None else x0
        for k, v in zip(out, res):
            out[k].append(v)
    res = {k: np.array(v) for k, v in out.items()}
    po, co, yo = rp.closure(m.idio.values[S1:TD])
    res.update(hist=np.array(hists), phi_oracle=po, c_oracle=co, y_oracle=yo, seconds=time.time() - t0)
    if path is not None:
        r1.OUT.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".part.npz"), **res)
        path.with_suffix(".part.npz").replace(path)
    return res


def runs():
    print("PCA window reach:", reach(), flush=True)
    if "--smoke" in sys.argv:
        r = run_file("ou", 0, ["AAA", "CCC"])
        print(f"smoke: {r['seconds']:.1f} s for 2 histories; shapes", r["phi"].shape, r["c"].shape, flush=True)
        return
    plants = [a for a in sys.argv[1:] if a in r1.PLANTS] or list(r1.PLANTS)
    for plant in plants:
        for seed in r1.SEEDS:
            f = r1.OUT / f"m_{plant}_{seed}.npz"
            if f.exists():
                continue
            r = run_file(plant, seed, path=f)
            print(f"  {plant} seed {seed} done ({r['seconds']:.0f} s)", flush=True)
    print("R1d runs DONE" if all((r1.OUT / f"m_{p}_{s}.npz").exists() for p in r1.PLANTS for s in r1.SEEDS)
          else "R1d: these plants done", flush=True)


def jaccard(scr: np.ndarray) -> np.ndarray:
    inter = scr.astype(float) @ scr.T.astype(float)
    size = scr.sum(1).astype(float)
    union = size[:, None] + size[None, :] - inter
    iu = np.triu_indices(len(scr), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union[iu] > 0, inter[iu] / union[iu], 1.0)


def measures(R: dict, B: int = 200, seed: int = 0) -> tuple:
    phi, orc, nh = R["phi"], R["phi_oracle"], len(R["hist"])
    hl, hl_o = c2.half_life(phi), c2.half_life(orc)
    scr = c2.screen(phi, "al")
    jac = jaccard(scr)
    lo, hi = np.percentile(hl, [5, 95], axis=0)
    skill = np.array([rp.rank_rho(R["c"][h], R["y"][h]) for h in range(nh)])
    rng = np.random.default_rng(seed)
    samp = [np.std([rp.rank_rho(R["c"][h][i], R["y"][h][i]) for i in (rng.integers(0, N, N) for _ in range(B))], ddof=1)
            for h in range(nh)]
    a = np.abs(R["y"] - R["c"])
    out = {"stock_sd_over_histories": float(phi.std(0, ddof=1).mean()), "fit_sampling_sd": float(orc.std(ddof=1))}
    out["ratio"] = out["stock_sd_over_histories"] / out["fit_sampling_sd"]
    out.update({
        "half_life_p5_p95_over_oracle_median": float(np.nanmedian((hi - lo) / hl_o)),
        "oracle_mean_phi": float(orc.mean()), "mean_phi_min": float(phi.mean(1).min()), "mean_phi_max": float(phi.mean(1).max()),
        "median_half_life_min": float(np.median(hl, 1).min()), "median_half_life_max": float(np.median(hl, 1).max()),
        "oracle_median_half_life": float(np.median(hl_o)),
        "screen_share_min": float(scr.mean(1).min()), "screen_share_max": float(scr.mean(1).max()),
        "oracle_screen_share": float(c2.screen(orc, "al").mean()),
        "screen_jaccard_mean": float(jac.mean()), "screen_jaccard_min": float(jac.min()),
        "skill_mean": float(skill.mean()), "skill_sd": float(skill.std(ddof=1)), "skill_min": float(skill.min()),
        "skill_max": float(skill.max()), "skill_sampling_sd": float(np.mean(samp)),
        "skill_ratio": float(skill.std(ddof=1) / np.mean(samp)),
        "skill_oracle": rp.rank_rho(R["c_oracle"], R["y_oracle"]),
        "stock_sd_c_over_histories": float(np.median(R["c"].std(0, ddof=1))), "sd_c_over_stocks": float(np.median(R["c"].std(1, ddof=1))),
        "stock_sd_a_over_histories": float(np.median(a.std(0, ddof=1))), "sd_a_over_stocks": float(np.median(a.std(1, ddof=1))),
    })
    X = np.column_stack([[h[k] == t for h in R["hist"]] for k in range(NSP) for t in "BC"]).astype(float)
    A = np.column_stack([np.ones(nh), X])
    mp = phi.mean(1)
    coef, *_ = np.linalg.lstsq(A, mp, rcond=None)
    r2 = 1 - np.sum((mp - A @ coef) ** 2) / np.sum((mp - mp.mean()) ** 2)
    spells = {f"spell{k + 1}_{t}": float(c) for (k, t), c in zip(itertools.product(range(NSP), "BC"), coef[1:])}
    return out, {**spells, "r2": float(r2)}


def report():
    rows, srows = [], []
    for plant in r1.PLANTS:
        for seed in r1.SEEDS:
            R = dict(np.load(r1.OUT / f"m_{plant}_{seed}.npz"))
            assert list(R["hist"]) == HIST
            out, sp = measures(R)
            rows.append({"plant": plant, "seed": seed, **out})
            srows.append({"plant": plant, "seed": seed, **sp})
    S, P = pd.DataFrame(rows), pd.DataFrame(srows)
    rp.RES.mkdir(parents=True, exist_ok=True)
    S.to_csv(rp.RES / "r1d_summary.csv", index=False)
    P.to_csv(rp.RES / "r1d_spells.csv", index=False)
    pd.set_option("display.width", 250)
    print("PCA window reach:", reach())
    print(S.round(4).T.to_string())
    print(P.round(4).to_string(index=False))
    ou = S[S.plant == "ou"]
    print(f"reading rule (planted, ratio >= {RULE} in every seed): ratio {ou['ratio'].min():.3f} to {ou['ratio'].max():.3f}; "
          f"holds: {bool((ou['ratio'] >= RULE).all())}")
    rw = S[S.plant == "rw"]
    print(f"no reversion (reported): ratio {rw['ratio'].min():.3f} to {rw['ratio'].max():.3f}")


if __name__ == "__main__":
    report() if "--report" in sys.argv else runs()
