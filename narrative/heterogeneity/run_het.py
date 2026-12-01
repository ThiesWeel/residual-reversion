"""Runs the pre-registered heterogeneity tests (DESIGN.md). Written by Claude.

  python narrative/heterogeneity/run_het.py crsp [--passes 20]     real pass 0, sign flip passes 1..19
  python narrative/heterogeneity/run_het.py pairs [--passes 20]    your pair spreads and GMM features
  python narrative/heterogeneity/run_het.py synthetic              H6, the positive control
  python narrative/heterogeneity/run_het.py summarize              comparisons and Holm, to results/

Every pass is saved as soon as it is done (outputs/narrative/heterogeneity/, local), so a stopped run
resumes. Only aggregates go to results/narrative/heterogeneity/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hetlib as hl

ROOT = HERE.parents[1]
PRIV = ROOT / "outputs" / "narrative" / "heterogeneity"
OUT = ROOT / "results" / "narrative" / "heterogeneity"
A = ["rv5", "rv21", "range5", "dvol5", "turn5", "spread5", "amihud21", "overnight21", "jump21", "corr21"]
B = ["mkt_rv21", "vix", "disp21", "lam1"]
SHAPE = ["phi", "half_life", "z_gamma", "resid_vol_w", "adf_p", "kpss_p"]


def save(name: str, res: dict):
    PRIV.mkdir(parents=True, exist_ok=True)
    clean = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
             for k, v in res.items() if not k.startswith("_")}
    (PRIV / f"{name}.json").write_text(json.dumps(clean, indent=1))


# ── CRSP ──────────────────────────────────────────────────────────────────────

def crsp_inputs():
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    dates = p["ret"].index
    cols = np.random.default_rng(1).choice(p["ret"].shape[1], 1600, replace=False)   # e8's subsample
    elig = p["eligible"].values[:, cols]
    industry = np.asarray(p["industry"])[:, cols]
    del p
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"].values[:, cols].astype(np.float64)
    env = OUT_DIR / "environment"
    me = np.flatnonzero(np.r_[dates.month[1:] != dates.month[:-1], True])
    rows = me[(me >= 252 + 60 + 126) & (dates[me] <= "2018-12-31")]
    feats = {}
    for f in A:
        F = np.asarray(np.load(env / f"feat_{f}.npy", mmap_mode="r")[:, cols], dtype=np.float64)
        feats[f] = F[rows]
        feats["z_" + f] = hl.zscore_past(F, rows)
        if f == "rv21":
            rv21 = F
        del F
    mkt = pd.read_csv(env / "market.csv", index_col=0, parse_dates=True).reindex(dates)
    for f in B:
        s = mkt[f].values[:, None]
        feats[f] = np.repeat(s[rows], len(cols), 1)
        feats["z_" + f] = np.repeat(hl.zscore_past(s, rows), len(cols), 1)
    fin = np.isfinite(dY)
    z = np.where(fin, dY, 0.0)
    c = np.vstack([np.zeros((1, len(cols))), np.cumsum(z * z, 0)])
    n = np.vstack([np.zeros((1, len(cols))), np.cumsum(fin, 0)])
    with np.errstate(invalid="ignore", divide="ignore"):
        resvol = np.sqrt((c[21:] - c[:-21]) / np.maximum(n[21:] - n[:-21], 1))
    resvol = np.vstack([np.full((20, len(cols)), np.nan), resvol])
    resvol[np.vstack([np.zeros((20, len(cols))), n[21:] - n[:-21]]) < 17] = np.nan
    idio = resvol ** 2 / np.where(rv21 > 0, rv21 ** 2, np.nan)
    for name, F in (("resvol21", resvol), ("idio21", idio)):
        feats[name] = F[rows]
        feats["z_" + name] = hl.zscore_past(F, rows)
    return dates, cols, elig, industry, dY, rows, feats


def crsp_pass(b: int, inp, fit: str = "local") -> dict:
    dates, cols, elig, industry, dY0, rows, feats = inp
    dY = dY0 if b == 0 else dY0 * np.where(np.random.default_rng(20261130 + b).random(dY0.shape) < 0.5, -1.0, 1.0)
    y = np.hstack([hl.forward_skill(dY[:, c:c + 400], rows, fit) for c in range(0, dY.shape[1], 400)])
    parts = []
    for i, t in enumerate(rows):
        win = dY[t - hl.W + 1:t + 1]
        ok = np.isfinite(win).all(0) & elig[t] & np.isfinite(y[i])
        if ok.sum() < 30:
            continue
        sf = hl.shape_features(win[:, ok], fit)
        d = pd.DataFrame({"date": dates[t], "stock": np.flatnonzero(ok), "sector": industry[t, ok], "y": y[i, ok]})
        for k, F in feats.items():
            d[k] = F[i, ok]
        parts.append(pd.concat([d, sf.reset_index(drop=True)], axis=1))
    df = pd.concat(parts, ignore_index=True)
    df["year"] = df.date.dt.year
    feat_cols = [k for k in feats] + SHAPE
    res = hl.endpoints(df, feat_cols, {"stock": "stock", "sector": "sector", "year": "year"},
                       "2014-12-31", "2018-12-31", "2006-12-31", seed=b, extras=(b == 0))
    res["windows"], res["pass"] = len(df), b
    if b == 0 and fit == "local":
        descriptive_real(df, feat_cols, res, "crsp")
    return res


def descriptive_real(df, feat_cols, res, tag):
    """Real pass only: k-means and HDBSCAN, bootstrap ARI of the GMM, slopes per group type (counts)."""
    from sklearn.cluster import HDBSCAN, KMeans
    from sklearn.metrics import silhouette_score
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    d = df.dropna(subset=["y"])
    tr = d.date <= "2014-12-31"
    va = (d.date > "2014-12-31") & (d.date <= "2018-12-31")
    mu, sd = d.loc[tr, feat_cols].mean(), d.loc[tr, feat_cols].std().replace(0, 1)
    Z = ((d[feat_cols] - mu) / sd).fillna(0).clip(-10, 10).values
    sub = rng.permutation(np.flatnonzero(tr.values))[:20000]
    rows = []
    best = None
    for k in range(2, 11):
        km = KMeans(k, n_init=4, random_state=0).fit(Z[sub])
        s = silhouette_score(Z[sub], km.labels_, sample_size=10000, random_state=0)
        if best is None or s > best[1]:
            best = (k, s, km)
    k, s, km = best
    lab = km.predict(Z)
    for name, labels, sil in (("kmeans", lab, s),):
        rows.append(_cluster_row(name, labels, d, tr, va, sil, rng, extra={"k": k}))
    hd = HDBSCAN(min_cluster_size=max(20, len(sub) // 100)).fit(Z[sub])
    from sklearn.neighbors import KNeighborsClassifier
    lab_h = KNeighborsClassifier(5).fit(Z[sub], hd.labels_).predict(Z)       # extend labels to all windows
    sil_h = silhouette_score(Z[sub], hd.labels_, sample_size=10000, random_state=0) if len(set(hd.labels_)) > 1 else np.nan
    rows.append(_cluster_row("hdbscan", lab_h, d, tr, va, sil_h, rng, extra={"k": len(set(hd.labels_)),
                                                                               "share_noise": float((hd.labels_ == -1).mean())}))
    gl = res["_clusters_train"]
    sil_g = silhouette_score(Z[tr.values], gl, sample_size=10000, random_state=0) if len(set(gl)) > 1 else np.nan
    boot = []
    trZ = Z[tr.values]
    dates_tr = d.date[tr].values
    ud = np.unique(dates_tr)
    for i in range(10):                                    # bootstrap over dates (10 fits, run time)
        pick = np.isin(dates_tr, rng.choice(ud, len(ud)))
        s1 = rng.permutation(np.flatnonzero(pick))[:20000]
        boot.append(hl.ari(hl.gmm_fit_predict(trZ[s1], trZ, seed=i + 1), gl))
    rows.append({"method": "gmm", "k": len(set(gl)), "silhouette": sil_g, "bootstrap_ari_mean": float(np.mean(boot)),
                 "bootstrap_ari_min": float(np.min(boot)), "time_split_ari": res["P1_gmm_time_split_ari"],
                 "r2_oos_val": res["gmm_r2_oos"]})
    pd.DataFrame(rows).to_csv(OUT / f"{tag}_h1_clusters.csv", index=False)
    S = res["_slopes"]
    S.groupby(["gtype", "feature"]).agg(groups=("slope", "size"), discoveries=("bh", "sum"),
                                         mean_slope=("slope", "mean"), sd_slope=("slope", "std"),
                                         mean_se=("se", "mean")).reset_index().to_csv(OUT / f"{tag}_h2_slopes_by_feature.csv", index=False)


def _cluster_row(name, labels, d, tr, va, sil, rng, extra=None):
    ytr, yva = d.y[tr].values, d.y[va].values
    base = ytr.mean()
    cm = pd.Series(ytr).groupby(labels[tr.values]).mean()
    r2 = hl.r2_oos(yva, pd.Series(labels[va.values]).map(cm).fillna(base).values, base)
    half = (d.date[tr] <= "2006-12-31").values
    return {"method": name, "silhouette": sil, "r2_oos_val": r2, **(extra or {})}


# ── pairs ─────────────────────────────────────────────────────────────────────

def pairs_inputs():
    snap = pd.read_parquet(hl.COINT / "snapshots" / "feature_snapshots.parquet")
    snap["date"] = pd.to_datetime(snap.date)
    snap["pair"] = snap.flag_id.str.split("_start").str[0].str.replace("-", "_")
    feats = [c for c in snap.columns if c not in ("date", "flag_id", "timestamp", "pair")]
    snap = snap.sort_values("date").drop_duplicates(["pair", "date"])
    snap = snap[snap.date <= "2018-12-31"]
    snap = snap[snap.date.isin(snap.groupby(snap.date.dt.to_period("M")).date.transform("max"))]   # month ends present
    series = {}
    for pair in snap.pair.unique():
        f = hl.COINT / "data" / "parquets" / "pairs" / f"{pair}.parquet"
        if not f.exists():
            continue
        p = pd.read_parquet(f)
        la, lb = p.log_a, p.log_b
        cov = la.diff().rolling(252, min_periods=200).cov(lb.diff())
        var = lb.diff().rolling(252, min_periods=200).var()
        beta = (cov / var).shift(1)                                # causal hedge ratio
        e = (la.diff() - beta * lb.diff())                         # tradable hedged return
        series[pair] = e
    return snap, feats, series


def pairs_pass(b: int, inp) -> dict:
    snap, feats, series = inp
    rows = []
    for i, (pair, e) in enumerate(series.items()):
        x = e.values[:, None].astype(float)
        if b:
            x = x * np.where(np.random.default_rng(777 + 1000 * b + i).random(x.shape) < 0.5, -1.0, 1.0)
        s = snap[snap.pair == pair]
        idx = e.index.get_indexer(s.date)
        keep = idx >= hl.W
        if keep.sum() == 0:
            continue
        y = hl.forward_skill(x, idx[keep])[:, 0]
        rows.append(pd.DataFrame({"date": s.date.values[keep], "stock": pair, "y": y, **{f: s[f].values[keep] for f in feats}}))
    df = pd.concat(rows, ignore_index=True)
    df["year"] = df.date.dt.year
    res = hl.endpoints(df, feats, {"stock": "stock", "year": "year"}, "2014-12-31", "2018-12-31", "2010-12-31",
                       seed=b, first_test_year=2010, ridge_until="2009-12-31", extras=(b == 0))
    res["windows"], res["pass"] = len(df), b
    if b == 0:
        S = res["_slopes"]
        S.groupby(["gtype", "feature"]).agg(groups=("slope", "size"), discoveries=("bh", "sum")).reset_index().to_csv(
            OUT / "pairs_h2_slopes_by_feature.csv", index=False)
    return res


# ── H6: synthetic positive control ────────────────────────────────────────────

OU_SHARE, OU_B = 1.0, 0.8                 # the strongest planted contrast: pure OU against a pure random walk
DELTAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def synthetic_sim(args) -> dict:
    """One synthetic market with a planted, group dependent relation of strength delta."""
    delta, seed = args
    from residual_reversion import synthetic
    from residual_reversion.factor_residuals import two_stage_residuals
    from residual_reversion.universe import Panel
    T, N, n_ind = 2520, 200, 10
    kw = dict(T=T, N=N, n_industries=n_ind, n_style=2, b=OU_B, seed=seed)
    mA, mB = synthetic.simulate_market(ou_share=OU_SHARE, **kw), synthetic.simulate_market(ou_share=0.0, **kw)
    rng = np.random.default_rng(seed + 5)
    c = np.zeros((T, N))                                           # the observable condition, a slow AR(1)
    e = rng.standard_normal((T, N)) * np.sqrt(1 - 0.98 ** 2)
    for t in range(1, T):
        c[t] = 0.98 * c[t - 1] + e[t]
    ind = np.asarray(mA.panel.industry)[0].astype(int)
    sign = np.where(ind % 2 == 0, 1.0, -1.0)                       # half the industries +, half -
    lam = np.clip(0.5 + sign[None, :] * delta * c, 0, 1)
    idio_mix = mB.idio.values + lam * (mA.idio.values - mB.idio.values)
    x = mB.panel.ret.values - mB.idio.values + idio_mix            # same factor part, mixed residual
    ret = pd.DataFrame(x, mB.panel.ret.index, mB.panel.ret.columns)
    panel = Panel(ret, mB.panel.eligible, mB.panel.industry, mB.panel.rf, mB.panel.market, mB.panel.cap)
    K = 1 + n_ind + 2
    dY = two_stage_residuals(panel, K)[0].values.astype(np.float64)
    dates = ret.index
    me = np.flatnonzero(np.r_[dates.month[1:] != dates.month[:-1], True])
    rows = me[me >= 252 + 60 + 1]
    noise = [rng.standard_normal((T, N)) for _ in range(4)]       # four unrelated features
    for k in range(4):
        for t in range(1, T):
            noise[k][t] = 0.98 * noise[k][t - 1] + noise[k][t] * 0.2
    y = hl.forward_skill(dY, rows)
    parts = []
    for i, t in enumerate(rows):
        win = dY[t - hl.W + 1:t + 1]
        ok = np.isfinite(win).all(0) & np.isfinite(y[i])
        if ok.sum() < 30:
            continue
        sf = hl.shape_features(win[:, ok])
        d = pd.DataFrame({"date": dates[t], "stock": np.flatnonzero(ok), "sector": ind[ok], "y": y[i, ok], "cond": c[t, ok],
                          **{f"noise{k}": noise[k][t, ok] for k in range(4)}})
        parts.append(pd.concat([d, sf.reset_index(drop=True)], axis=1))
    df = pd.concat(parts, ignore_index=True)
    df["year"] = df.date.dt.year
    years = sorted(df.year.unique())
    feats = ["cond", *[f"noise{k}" for k in range(4)], *SHAPE]
    res = hl.endpoints(df, feats, {"stock": "stock", "sector": "sector", "year": "year"},
                       f"{years[6]}-12-31", f"{years[-1]}-12-31", f"{years[3]}-12-31", seed=seed,
                       first_test_year=years[3], ridge_until=f"{years[2]}-12-31")
    pooled = np.corrcoef(df.cond, df.y)[0, 1]
    within = df.groupby(sign[df.stock.values] > 0).apply(lambda g: np.corrcoef(g.cond, g.y)[0, 1]).to_dict()
    per_r2 = np.mean([np.corrcoef(g.cond, g.y)[0, 1] ** 2 for _, g in df.groupby("sector")])
    res.update({"delta": delta, "seed": seed, "pooled_corr_cond_y": pooled, "within_corr_plus": within.get(True),
                "within_corr_minus": within.get(False), "per_group_r2_cond": per_r2, "windows": len(df)})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["crsp", "pairs", "synthetic", "summarize"])
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sims", type=int, default=10)
    ap.add_argument("--fit", choices=["local", "none"], default="local", help="none: the main endpoints without detrending")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.mode in ("crsp", "pairs"):
        inp = crsp_inputs() if args.mode == "crsp" else pairs_inputs()
        print(f"inputs ready ({time.time() - t0:.0f}s)", flush=True)
        for b in range(args.passes):
            tag = args.mode if args.fit == "local" else f"{args.mode}_none"
            name = f"{tag}_pass{b:02d}"
            if (PRIV / f"{name}.json").exists():
                continue
            res = crsp_pass(b, inp, args.fit) if args.mode == "crsp" else pairs_pass(b, inp)
            save(name, res)
            print(f"{name}: " + ", ".join(f"{k}={res[k]:.4f}" for k in hl.PRIMARY if np.isfinite(res.get(k, np.nan)))
                  + f" ({time.time() - t0:.0f}s)", flush=True)
    elif args.mode == "synthetic":
        deltas = DELTAS
        jobs = [(d, 5000 + 100 * i + s) for i, d in enumerate(deltas) for s in range(20 if d == 0 else args.sims)]
        jobs = [j for j in jobs if not (PRIV / f"syn_d{j[0]}_s{j[1]}.json").exists()]
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for res in pool.imap_unordered(synthetic_sim, jobs):
                save(f"syn_d{res['delta']}_s{res['seed']}", res)
                print(f"delta {res['delta']} seed {res['seed']} done ({time.time() - t0:.0f}s)", flush=True)
    else:
        summarize()
    print(f"done in {time.time() - t0:.0f}s")


def summarize():
    for tag, keys in (("crsp", hl.PRIMARY), ("crsp_none", hl.PRIMARY), ("pairs", ["P1_gmm_time_split_ari", "P2_gmm_usefulness", "P3_bh_discoveries",
                                                      "P4_median_I2_stock", "P6_knn200_minus_ridge", "P7_ridge_r2"])):
        files = sorted(PRIV.glob(f"{tag}_pass*.json"))
        if not files:
            continue
        passes = [json.loads(f.read_text()) for f in files]
        real = [p for p in passes if p["pass"] == 0]
        if not real:
            continue
        nulls = [p for p in passes if p["pass"] != 0]
        hl.compare(real[0], nulls, keys).to_csv(OUT / f"{tag}_primary_endpoints.csv", index=False)
        pd.DataFrame(passes).to_csv(OUT / f"{tag}_all_passes.csv", index=False)
    files = sorted(PRIV.glob("syn_*.json"))
    if files:
        s = pd.DataFrame([json.loads(f.read_text()) for f in files])
        s.to_csv(OUT / "synthetic_h6_sims.csv", index=False)
        keys = ["P2_gmm_usefulness", "P3_bh_discoveries", "P4_median_I2_stock", "P6_knn200_minus_ridge",
                "P7_ridge_r2", "P8_transfer_sector", "P9_transfer_cluster"]
        ref = s[s.delta == 0]
        rows = []
        for d, g in s.groupby("delta"):
            r = {"delta": d, "sims": len(g), "per_group_r2_cond": g.per_group_r2_cond.mean(),
                 "pooled_corr_cond_y": g.pooled_corr_cond_y.mean()}
            for k in keys:
                thr = np.nanpercentile(ref[k], 95)
                r[f"{k}_detect"] = float((g[k] > thr).mean())
            rows.append(r)
        pd.DataFrame(rows).to_csv(OUT / "synthetic_h6_detection.csv", index=False)


if __name__ == "__main__":
    main()
