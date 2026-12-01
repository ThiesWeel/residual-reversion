"""E2 to E5: daily OU skill, episodes, rows with z scored features, for one residualization (or its null).

  python environment/e2_episodes.py --method pca18 [--null] [--theta-q 0.9]

method: pca18, pca6, pca50 (cached residuals) or market (60 day beta on the CRSP value weighted return).
--null flips the sign of every residual at random (DEFINITION.md, Null).
--detrend local|joint uses the detrended OU fit of narrative/detrend.py (D1 (c) or (a)), with --d2 a|b
(trend not carried forward, or carried forward); the tag gets the suffix _d1c_d2a etc. Default: no
detrending, as before. The flag was added by Claude for the narrative reruns.
Writes outputs/crsp/environment/rows_<tag>.parquet and episodes_<tag>.parquet. Per stock, so private.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from residual_reversion.config import OUT_DIR
import envlib

ENV = OUT_DIR / "environment"
A = ["rv5", "rv21", "range5", "dvol5", "turn5", "spread5", "amihud21", "overnight21", "jump21", "corr21"]
B = ["mkt_rv21", "vix", "disp21", "lam1"]
C = ["resvol21", "idio21", "ou_b"]

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="pca18")
ap.add_argument("--null", action="store_true")
ap.add_argument("--theta-q", type=float, default=0.9)
ap.add_argument("--fail-at", type=float, default=envlib.FAIL_AT)
ap.add_argument("--tag", default="")
ap.add_argument("--detrend", choices=["none", "local", "joint"], default="none")
ap.add_argument("--d2", choices=["a", "b"], default="a")
args = ap.parse_args()
envlib.FAIL_AT = args.fail_at
ou_errors = envlib.ou_errors
suffix = ""
if args.detrend != "none":
    sys.path.insert(0, str(HERE.parent / "narrative"))
    import detrend
    suffix = detrend.tag_suffix(args.detrend, args.d2 == "b")
    ou_errors = lambda x: detrend.ou_errors_detrended(x, trend=args.detrend, carry=args.d2 == "b")
tag = args.tag or (args.method + ("_null" if args.null else "") + suffix)
started = time.time()

p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
ret, elig, market, rf = p["ret"], p["eligible"].values, p["market"], p["rf"]
del p
dates, cols = ret.index, ret.columns
T, N = ret.shape

if args.method.startswith("pca"):
    dY = pd.read_pickle(OUT_DIR / f"residuals_daily_k{args.method[3:]}.pkl")["dY"].values.astype(np.float64)
elif args.method == "market":
    x = ret.values - rf.values[:, None]
    mx = (market - rf).values
    fin = np.isfinite(x)
    xz, w = np.where(fin, x, 0.0), 60
    def roll(a):
        c = np.cumsum(np.vstack([np.zeros((1,) + a.shape[1:]), a]), axis=0)
        o = np.full(a.shape, np.nan); o[w:] = c[w:-1] - c[:-w - 1]     # days t-w..t-1
        return o
    M = np.repeat(mx[:, None], N, 1)
    n = roll(fin.astype(float)); sx, sm = roll(xz), roll(np.where(fin, M, 0))
    sxm, smm = roll(xz * M), roll(np.where(fin, M * M, 0))
    beta = (sxm - sx * sm / n) / (smm - sm * sm / n)
    beta[n < 0.9 * w] = np.nan
    dY = x - beta * mx[:, None]
    del x, xz, M, sx, sm, sxm, smm, n
else:
    raise SystemExit(f"unknown method {args.method}")
if args.null:
    rng = np.random.default_rng(20261126)
    dY = dY * np.where(rng.random(dY.shape) < 0.5, -1.0, 1.0)

# E2: skill, in column chunks
s_lvl = np.full((T, N), np.nan, np.float32)
s_rec = np.full((T, N), np.nan, np.float32)
b_all = np.full((T, N), np.nan, np.float32)
for c0 in range(0, N, 800):
    sl = slice(c0, c0 + 800)
    e_ou, e_rw, b = ou_errors(dY[:, sl])
    s_lvl[:, sl] = envlib.skill(e_ou, e_rw, envlib.L_LEVEL)
    s_rec[:, sl] = envlib.skill(e_ou, e_rw, envlib.L_RECENT)
    b_all[:, sl] = b
print(f"skill done {time.time() - started:.0f}s", flush=True)

train = dates <= pd.Timestamp("2014-12-31")
v = s_lvl[train][elig[train]]
theta = float(np.nanquantile(v, args.theta_q))
print(f"theta (q={args.theta_q}) = {theta:.4f}; median S126 on eligible train days {np.nanmedian(v):.4f}", flush=True)

# E3: episodes
eps = []
for j in range(N):
    for s, e, failed in envlib.episodes(s_lvl[:, j], s_rec[:, j], elig[:, j], theta):
        eps.append((j, s, e, failed))
ep = pd.DataFrame(eps, columns=["j", "s", "e", "failed"])
ep["permno"] = cols[ep.j].values
ep["start"], ep["end"] = dates[ep.s], dates[ep.e]
ep["length"] = ep.e - ep.s
print(f"{len(ep)} episodes, {ep.failed.mean():.1%} fail, median length {ep.length.median():.0f}", flush=True)

# E4: rows and z scores
mkt = pd.read_csv(ENV / "market.csv", index_col=0, parse_dates=True).reindex(dates)
feat = {name: np.load(ENV / f"feat_{name}.npy", mmap_mode="r") for name in A}
dYdf = pd.DataFrame(dY, dates, cols)
rows = []
for c0 in range(0, N, 600):
    sub = ep[(ep.j >= c0) & (ep.j < c0 + 600)]
    if sub.empty:
        continue
    blockA = {name: np.asarray(feat[name][:, c0:c0 + 600], dtype=np.float64) for name in A}
    rv21 = pd.DataFrame(blockA["rv21"], dates, cols[c0:c0 + 600])
    blockC = {k: v.values for k, v in envlib.residual_features(dYdf.iloc[:, c0:c0 + 600], rv21,
                                                               b_all[:, c0:c0 + 600]).items()}
    for r in sub.itertuples():
        rr = envlib.rows_for((r.s, r.e, r.failed))
        if not rr:
            continue
        ts = np.array([t for t, _ in rr])
        jj = r.j - c0
        d = {"permno": r.permno, "s": r.s, "t": ts, "y": [y for _, y in rr], "failed": r.failed,
             "duration": ts - r.s, "s126": s_lvl[ts, r.j], "s21": s_rec[ts, r.j]}
        for name in A:
            d["z_" + name] = envlib.zscore_rows(blockA[name][:, jj], r.s, ts)
        for name in B:
            d["z_" + name] = envlib.zscore_rows(mkt[name].values, r.s, ts)
        for name in C:
            d["z_" + name] = envlib.zscore_rows(blockC[name][:, jj], r.s, ts)
        rows.append(pd.DataFrame(d))
rows = pd.concat(rows, ignore_index=True)
rows["date"] = dates[rows.t]
rows["start"] = dates[rows.s]
for c in rows.columns:
    if rows[c].dtype == np.float64:
        rows[c] = rows[c].astype(np.float32)
rows.to_parquet(ENV / f"rows_{tag}.parquet")
ep.drop(columns="j").to_parquet(ENV / f"episodes_{tag}.parquet")
pd.Series({"theta": theta, "theta_q": args.theta_q, "fail_at": args.fail_at, "episodes": len(ep),
           "rows": len(rows), "y_rate": rows.y.mean()}).to_csv(ENV / f"meta_{tag}.csv")
print(f"{len(rows)} rows, label rate {rows.y.mean():.3f}; done in {time.time() - started:.0f}s")
