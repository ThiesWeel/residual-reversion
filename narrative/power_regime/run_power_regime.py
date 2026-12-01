"""Power of the per stock OU test against reversion that switches on in stress (design: DESIGN.md). Claude.

Two arms, as in E0:
  true  CRSP size (6,791 days, 370 stocks), true residual; as narrative/power_check.py
  pca   10 years, 300 stocks, 13 true factors, residual from two_stage_residuals(k = 14); as narrative/power_pca.py
Two kinds of planted OU, each in the first 20% of the stocks:
  switching  simulate_market_regime: OU share pi_stress on stress days, 0 on calm days, GARCH variance
  constant   the existing simulator (as power_check.planted_market and power_pca's constant kind) at the
             same time average share, 0.15 * pi_stress
Statistics: power_check's pooled skill and persistence, plus the pooled skill on the forecast days in the
top 15% of market wide residual volatility (trailing 20 days, known at the forecast day). Each is tested
with power_check's sign flip test (19 flips, detected if p <= 0.05).

  python narrative/power_regime/run_power_regime.py --arm true --workers 2
  python narrative/power_regime/run_power_regime.py --summarize
Per simulation rows: results/narrative/power_regime/sims.csv (synthetic, resumable); summary:
results/narrative/power_regime/summary.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(ROOT), str(ROOT / "environment")]
import detrend  # noqa: E402
import envlib  # noqa: E402

KW = dict(w=60, h=5, L=126, trend="local", carry=False)       # power_check's main setting (d1c_d2a)
B, SHARE, STRESS_SHARE = 0.9, 0.2, 0.15
LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8)                           # pi_stress
ARMS = {"true": dict(T=6791, N=370, n_industries=1, n_style=0),
        "pca": dict(T=2520, N=300, n_industries=10, n_style=3)}
VOL_WIN, VOL_TOP = 20, 0.15
STATS = ("pooled", "persistence", "pooled_cond")
OUT = ROOT / "results" / "narrative" / "power_regime"


def stress_mask(dY: np.ndarray, win: int = VOL_WIN, top: float = VOL_TOP) -> np.ndarray:
    """(T,) bool: forecast days whose trailing win day market wide residual volatility is in the top share.

    Volatility on day d: root mean square of all finite residual returns on days d-win+1..d (known at d).
    It uses only |dY|, so it is the same for every sign flip of dY.
    """
    fin = np.isfinite(dY)
    sq = np.where(fin, dY, 0.0) ** 2
    cs = np.r_[0.0, np.cumsum(sq.sum(1))]
    cc = np.r_[0.0, np.cumsum(fin.sum(1))]
    T = len(dY)
    vol = np.full(T, np.nan)
    d = np.arange(win - 1, T)
    n = cc[d + 1] - cc[d + 1 - win]
    vol[d] = np.where(n > 0, np.sqrt((cs[d + 1] - cs[d + 1 - win]) / np.maximum(n, 1)), np.nan)
    thr = np.nanquantile(vol, 1 - top)
    return np.nan_to_num(vol, nan=-np.inf) >= thr


def diagnostics(dY, mask, w=60, h=5, L=126, trend="local", carry=False, chunk=400, step=50) -> dict:
    """power_check.diagnostics (elig=None) plus the pooled skill on the mask rows (tested equal)."""
    T, n = dY.shape
    so = sr = co = cr = 0.0
    now_all, later_all = [], []
    for c0 in range(0, n, chunk):
        x = dY[:, c0:c0 + chunk]
        if trend == "none":
            e_ou, e_rw, _ = envlib.ou_errors(x, w, h)
        else:
            e_ou, e_rw, _ = detrend.ou_errors_detrended(x, w, h, trend=trend, carry=carry)
        m = np.isfinite(e_ou)
        so += e_ou[m].sum()
        sr += e_rw[m].sum()
        mc = m & mask[:, None]
        co += e_ou[mc].sum()
        cr += e_rw[mc].sum()
        S = envlib.skill(e_ou, e_rw, L, h)
        now, later = S[:-(L + h)], S[L + h:]
        ok = np.isfinite(now) & np.isfinite(later)
        idx = np.flatnonzero(ok.ravel())[::step]
        now_all.append(now.ravel()[idx])
        later_all.append(later.ravel()[idx])
    return {"pooled": 1 - so / sr, "persistence": spearmanr(np.concatenate(now_all), np.concatenate(later_all))[0],
            "pooled_cond": 1 - co / cr}


def flip_test(dY, flips: int, seed: int) -> dict:
    mask = stress_mask(dY)
    real = diagnostics(dY, mask, **KW)
    rng = np.random.default_rng(seed)
    null = [diagnostics(dY * np.where(rng.random(dY.shape) < 0.5, -1.0, 1.0), mask, **KW) for _ in range(flips)]
    out = {"mask_share": float(mask.mean())}
    for s in STATS:
        v = np.array([d[s] for d in null])
        out[f"{s}_real"], out[f"{s}_null_mean"], out[f"{s}_null_sd"] = real[s], v.mean(), v.std(ddof=1)
        out[f"{s}_z"] = (real[s] - v.mean()) / v.std(ddof=1)
        out[f"{s}_p"] = (1 + np.sum(v >= real[s])) / (flips + 1)
    return out, mask


def residual(arm: str, kind: str, level: float, seed: int):
    """The residual panel to test, and the regime path (switching only, for the report's checks)."""
    from residual_reversion import synthetic
    a = ARMS[arm]
    stress = None
    if kind == "switching":
        r = synthetic.simulate_market_regime(**a, pi_stress=level, b=B, planted_share=SHARE,
                                             stress_share=STRESS_SHARE, seed=seed)
        idio, panel, stress = r.market.idio.values, r.market.panel, r.stress
        x = panel.ret.values
    else:
        avg = STRESS_SHARE * level
        base = synthetic.simulate_market(ou_share=0.0, b=B, seed=seed, **a)
        idio = base.idio.values
        if avg > 0:
            ou = synthetic.simulate_market(ou_share=avg, b=B, seed=seed, **a).idio.values
            planted = np.arange(a["N"]) < int(round(SHARE * a["N"]))
            idio = np.where(planted[None, :], ou, idio)
        panel = base.panel
        x = panel.ret.values - base.idio.values + idio
    if arm == "true":
        return idio, stress
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.universe import Panel
    p = panel
    pan = Panel(pd.DataFrame(x, p.ret.index, p.ret.columns), p.eligible, p.industry, p.rf, p.market, p.cap)
    est = two_stage_residuals(pan, 1 + a["n_industries"] + a["n_style"])[0].values.astype(np.float64)
    return est, stress


def one_sim(job):
    arm, kind, level, seed, flips = job
    t0 = time.time()
    dY, stress = residual(arm, kind, level, seed)
    r, mask = flip_test(dY, flips, seed + 17)
    if stress is not None:
        r["mask_in_stress"] = float(stress[mask].mean())
    return {"arm": arm, "kind": kind, "pi_stress": level, "avg_share": STRESS_SHARE * level, "seed": seed,
            "seconds": time.time() - t0, **r}


def read_sims(path=None) -> pd.DataFrame:
    """sims.csv with the arm as text (pandas would read the arm "true" as a boolean)."""
    s = pd.read_csv(path or OUT / "sims.csv", dtype={"arm": str})
    s["arm"] = s.arm.str.lower()
    return s


def wilson(k, n, z=1.645):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - hw, c + hw


def summarize(s: pd.DataFrame, alpha=0.05) -> pd.DataFrame:
    rows = []
    for (arm, kind, lev), g in s.groupby(["arm", "kind", "pi_stress"]):
        r = {"arm": arm, "kind": kind, "pi_stress": lev, "avg_share": STRESS_SHARE * lev, "sims": len(g),
             "mask_share": g.mask_share.mean(),
             "mask_in_stress": g["mask_in_stress"].mean() if "mask_in_stress" in g else np.nan}
        for st in STATS:
            k = int((g[f"{st}_p"] <= alpha).sum())
            lo, hi = wilson(k, len(g))
            r.update({f"{st}_detect": k / len(g), f"{st}_lo90": lo, f"{st}_hi90": hi,
                      f"{st}_z_mean": g[f"{st}_z"].mean(), f"{st}_p_mean": g[f"{st}_p"].mean(),
                      f"{st}_excess_mean": (g[f"{st}_real"] - g[f"{st}_null_mean"]).mean()})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--sims", type=int, default=10)
    ap.add_argument("--null-sims", type=int, default=20, help="simulations at pi_stress = 0")
    ap.add_argument("--flips", type=int, default=19)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--trial", action="store_true", help="one simulation per kind, timing only, written to trial.csv")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        s = summarize(read_sims())
        s.to_csv(OUT / "summary.csv", index=False)
        print(s.round(3).to_string(index=False))
        return
    path = OUT / ("trial.csv" if args.trial else "sims.csv")
    if args.trial:
        jobs = [(args.arm, k, 0.4, 99000, args.flips) for k in ("switching", "constant")]
    else:
        jobs = []
        for kind in ("switching", "constant"):
            for lev in LEVELS:
                if kind == "constant" and lev == 0:
                    continue                                      # E0 has the constant no-skill case
                n = args.null_sims if lev == 0 else args.sims
                jobs += [(args.arm, kind, lev, 50000 + s, args.flips) for s in range(n)]
    cols = ["arm", "kind", "pi_stress", "seed"]
    done = pd.read_csv(path) if (path.exists() and not args.trial) else pd.DataFrame(columns=cols)
    have = set(zip(done.arm, done.kind, done.pi_stress.astype(float), done.seed.astype(int)))
    jobs = [j for j in jobs if (j[0], j[1], float(j[2]), j[3]) not in have]
    print(f"{len(jobs)} simulations to run", flush=True)
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        for row in pool.imap_unordered(one_sim, jobs):
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(path, index=False)
            print(f"{row['arm']} {row['kind']} pi={row['pi_stress']} seed={row['seed']} {row['seconds']:.0f}s "
                  f"(total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
