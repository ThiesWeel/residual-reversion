"""Power check: would the real against null comparison have seen per stock OU skill if it existed?

Written by Claude, on your idea (phase 3 of the build). It uses synthetic.simulate_market (Claude)
and the skill diagnostics of environment/e8_skill_diagnostics.py (Claude): the same OU fit, the
same skill S_L = 1 - sum e_ou / sum e_rw over the last L resolved forecasts, the same sign flip null.

Design.
  * Plant OU of known strength in a share of the stocks. simulate_market is called twice with the
    same seed, once with ou_share = pi and once with ou_share = 0. Every random draw is the same, so
    the planted stocks differ from the others only by their OU part. pi is the share of the daily
    residual variance that comes from an AR(1) level with coefficient b (simulate_market's own
    definition). pi = 0 is the no skill case.
  * The residual is the true idiosyncratic return, i.e. a perfect residualization. On CRSP the
    residual is estimated, which can only blur a planted effect, so this is an upper bound on power.
  * Statistics (as in e8, pooled over all periods): pooled skill, persistence (rank correlation of
    a stock's S_L now with its S_L over the next L forecasts), median skill, share of positive skill.
  * The test: a sign flip randomization test. The statistic on the residuals is compared with the
    same statistic on B independent sign flips of the same residuals. p = (1 + #{flip >= real}) /
    (B + 1); detected if p <= alpha. Without reversion the flips are exchangeable with the real
    residuals, so the false positive rate is alpha by construction (tested).
  * Calibration against CRSP. The same test runs on the CRSP residuals (the 1,600 stock subsample
    of e8). Both are put on one scale: the excess of the real statistic over the null, in units of
    the spread of the null, z = (real - mean(flips)) / sd(flips). The raw excess in skill units is
    also reported, with the null spread of each, so the two can be compared directly.

  python narrative/power_check.py crsp  [--trend local --d2 a --flips 19]
  python narrative/power_check.py synthetic [--sims 40 --workers 4 ...]
Writes outputs/crsp/narrative/power_crsp_<fit>_w<W>h<H>.csv (aggregates), power_summary_<...>.csv, results/narrative/power_curve.csv
and results/narrative/power_curve.png (the figure is drawn by narrative/export_results.py).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "environment")]
import detrend
import envlib
from residual_reversion.synthetic import simulate_market

STATS = ("pooled", "persistence", "median_skill", "share_pos")
TESTED = ("pooled", "persistence")


def fit_tag(trend: str, d2: str) -> str:
    return "none" if trend == "none" else detrend.tag_suffix(trend, d2 == "b").lstrip("_")


def diagnostics(dY, elig=None, w=60, h=5, L=126, trend="local", carry=False, chunk=400, step=50) -> dict:
    """The e8 statistics of one residual panel dY (T, n), pooled over all days, in column chunks."""
    T, n = dY.shape
    so = sr = 0.0
    now_all, later_all, S_all = [], [], []
    for c0 in range(0, n, chunk):
        x = dY[:, c0:c0 + chunk]
        if trend == "none":
            e_ou, e_rw, _ = envlib.ou_errors(x, w, h)
        else:
            e_ou, e_rw, _ = detrend.ou_errors_detrended(x, w, h, trend=trend, carry=carry)
        el = np.ones(x.shape, bool) if elig is None else elig[:, c0:c0 + chunk]
        m = el & np.isfinite(e_ou)
        so += e_ou[m].sum()
        sr += e_rw[m].sum()
        S = envlib.skill(e_ou, e_rw, L, h)
        S_all.append(S[el & np.isfinite(S)])
        now, later = S[:-(L + h)], S[L + h:]
        ok = np.isfinite(now) & np.isfinite(later) & el[:-(L + h)]
        idx = np.flatnonzero(ok.ravel())[::step]
        now_all.append(now.ravel()[idx])
        later_all.append(later.ravel()[idx])
    S_all = np.concatenate(S_all)
    return {"pooled": 1 - so / sr,
            "persistence": spearmanr(np.concatenate(now_all), np.concatenate(later_all))[0],
            "median_skill": float(np.median(S_all)),
            "share_pos": float(np.mean(S_all > 0)),
            "stock_days": int(np.isfinite(dY).sum() if elig is None else (elig & np.isfinite(dY)).sum())}


def flip_test(dY, elig, flips: int, seed: int, **kw) -> dict:
    """Real statistics, B sign flip statistics, p values and z scores (one sided: real > null)."""
    real = diagnostics(dY, elig, **kw)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(flips):
        f = np.where(rng.random(dY.shape) < 0.5, -1.0, 1.0)
        null.append(diagnostics(dY * f, elig, **kw))
    out = {"stock_days": real["stock_days"]}
    for s in STATS:
        v = np.array([d[s] for d in null])
        out[f"{s}_real"] = real[s]
        out[f"{s}_null_mean"] = v.mean()
        out[f"{s}_null_sd"] = v.std(ddof=1)
        out[f"{s}_excess"] = real[s] - v.mean()
        out[f"{s}_z"] = (real[s] - v.mean()) / v.std(ddof=1) if v.std(ddof=1) > 0 else np.nan
        out[f"{s}_p"] = (1 + np.sum(v >= real[s])) / (flips + 1)
    return out


def planted_market(T, N, pi, b, share, seed):
    """True residuals (T, N) of a synthetic market with OU of strength pi planted in the first share of stocks."""
    kw = dict(T=T, N=N, n_industries=1, n_style=0, b=b, seed=seed)
    base = simulate_market(ou_share=0.0, **kw).idio.values
    if pi == 0:
        return base, np.zeros(N, bool)
    ou = simulate_market(ou_share=pi, **kw).idio.values
    planted = np.arange(N) < int(round(share * N))
    return np.where(planted[None, :], ou, base), planted


def one_sim(args):
    T, N, pi, b, share, seed, flips, kw = args
    dY, planted = planted_market(T, N, pi, b, share, seed)
    res = flip_test(dY, None, flips, seed + 7919, **kw)
    if planted.any():   # pooled skill of the planted stocks alone, for the calibration
        res["pooled_planted"] = diagnostics(dY[:, planted], None, **kw)["pooled"]
    res.update({"pi": pi, "b": b, "share": share, "seed": seed})
    return res


def run_synthetic(levels, b, share, sims, T, N, flips, alpha, kw, workers=1, seed0=1000):
    jobs = [(T, N, pi, b, share, seed0 + 100 * i + s, flips, kw)
            for i, pi in enumerate(levels) for s in range(sims)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            rows = pool.map(one_sim, jobs, chunksize=1)
    else:
        rows = [one_sim(j) for j in jobs]
    sims_df = pd.DataFrame(rows)
    return sims_df, summarize(sims_df, alpha)


def summarize(sims_df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    out = []
    for pi, g in sims_df.groupby("pi"):
        r = {"pi": pi, "b": g.b.iloc[0], "share": g.share.iloc[0], "sims": len(g),
             "stock_days": int(g.stock_days.mean())}
        for s in TESTED:
            det = (g[f"{s}_p"] <= alpha)
            r[f"{s}_detect_rate"] = det.mean()
            r[f"{s}_detect_se"] = np.sqrt(det.mean() * (1 - det.mean()) / len(g))
            for k in ("excess", "z", "null_sd", "real"):
                r[f"{s}_{k}_mean"] = g[f"{s}_{k}"].mean()
        r["pooled_planted_mean"] = g["pooled_planted"].mean() if "pooled_planted" in g else np.nan
        out.append(r)
    return pd.DataFrame(out)


def run_crsp(flips, kw, seed=20261129):
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    elig = p["eligible"].values
    del p
    dY0 = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"].values.astype(np.float64)
    cols = np.random.default_rng(1).choice(dY0.shape[1], 1600, replace=False)    # e8's subsample
    dY, el = dY0[:, cols], elig[:, cols]
    del dY0
    res = flip_test(dY, el, flips, seed, **kw)
    res["T"], res["N"] = dY.shape
    res["mean_eligible_per_day"] = float(el.sum(1).mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["crsp", "synthetic"])
    ap.add_argument("--trend", choices=["none", "local", "joint"], default="local")
    ap.add_argument("--d2", choices=["a", "b"], default="a")
    ap.add_argument("--w", type=int, default=60)
    ap.add_argument("--h", type=int, default=5)
    ap.add_argument("--L", type=int, default=126)
    ap.add_argument("--flips", type=int, default=19)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--sims", type=int, default=40)
    ap.add_argument("--T", type=int, default=0, help="0: the CRSP number of days")
    ap.add_argument("--N", type=int, default=0, help="0: match the CRSP eligible stock days")
    ap.add_argument("--levels", default="0,0.01,0.02,0.05,0.1,0.2,0.4")
    ap.add_argument("--b", type=float, default=0.9)
    ap.add_argument("--share", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    from residual_reversion.config import OUT_DIR
    out = OUT_DIR / "narrative"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{fit_tag(args.trend, args.d2)}_w{args.w}h{args.h}"
    kw = dict(w=args.w, h=args.h, L=args.L, trend=args.trend, carry=args.d2 == "b")
    t0 = time.time()
    if args.mode == "crsp":
        res = run_crsp(args.flips, kw)
        res.update({"fit": fit_tag(args.trend, args.d2), "W": args.w, "H": args.h, "L": args.L, "flips": args.flips})
        pd.DataFrame([res]).to_csv(out / f"power_crsp_{tag}.csv", index=False)
        print(pd.Series(res).to_string())
    else:
        crsp = pd.read_csv(out / f"power_crsp_{tag}.csv").iloc[0]
        T = args.T or int(crsp["T"])
        N = args.N or int(round(crsp["mean_eligible_per_day"]))
        levels = [float(x) for x in args.levels.split(",")]
        sims_df, summ = run_synthetic(levels, args.b, args.share, args.sims, T, N, args.flips,
                                      args.alpha, kw, args.workers)
        sims_df["fit"] = summ["fit"] = fit_tag(args.trend, args.d2)
        summ["T"], summ["N"], summ["W"], summ["H"], summ["L"] = T, N, args.w, args.h, args.L
        summ["flips"], summ["alpha"] = args.flips, args.alpha
        sims_df.to_csv(out / f"power_sims_{tag}.csv", index=False)
        summ.to_csv(out / f"power_summary_{tag}.csv", index=False)
        print(summ.round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
