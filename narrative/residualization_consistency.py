"""Is the residualization a consistent instrument? Same conditions today, different history.

Written by Claude, on your idea (narrative section 1, layer 1: no residualization has a ground
truth, and even one method shifts over time). Uses the package unchanged (synthetic.simulate_market,
factor_residuals.two_stage_residuals, dependence.agreement), the cached CRSP residuals of the
pipeline (PCA k = 6, 18, 50) and narrative/detrend.py (the D1 (c) fit). Aggregates only.

R0  existing evidence, collected: counting rules for k over time, the decorrelation curve, and the
    detrended agreement between residualizations (narrative/run_dependence_detrended.py)
R1  matched windows: the same current, observable conditions (OU beat the random walk over the last
    X days, X = 20 and 60; no market stress now), split by the preceding regime (a volatility burst
    one to three months before, or calm). Residual features compared between the two groups.
R2  agreement between residualizations (rank correlation of phi, share of shared signals) after a
    burst against after calm.
R3  the same on a synthetic market with a planted regime change, with an oracle (true residuals).

Definitions (fixed before looking at results, all causal):
  rv21           market realized vol over the last 21 days, annualized
  stress now     rv21 above its median over the last 252 days, or (from 2005, when VIX is
                 available) VIX above its 252 day median
  burst day      rv21 above its 80th percentile over the last 504 days and at least 1.5 times its
                 median over the last 504 days (the percentile alone flags about 20% of days even
                 when volatility is constant, so a calm stretch would never count as calm)
  after burst    at least one burst day between 63 and 21 trading days before the window end
  calm before    no burst day in the 63 trading days up to the window end
  matched        not stress now, and the stock's OU skill over its last X resolved forecasts is
                 positive (S_X = 1 - sum e_ou / sum e_rw > 0, detrended fit, W = 60, H = 5)
  features       at the window end (W = 60): phi (D1 (c)), residual vol (sd of the daily residual),
                 the trend slope in residual sd units (z_gamma), the half life ln 2 / -ln phi
Windows are taken every 5 trading days. Because the regime is a property of the date, every
interval is a bootstrap over dates, and regressions are clustered by date.

  python narrative/residualization_consistency.py r0|crsp|synthetic|all
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "environment")]
import detrend
import envlib
from residual_reversion import synthetic
from residual_reversion.dependence import agreement
from residual_reversion.factor_residuals import two_stage_residuals
from residual_reversion.universe import Panel
from trend_analysis import cluster_ols, flip, rolling_beta

OUT = HERE.parent / "results" / "narrative"
RES = HERE.parent / "results"
W, H, STEP = 60, 5, 5
FEATURES = ("phi", "resid_vol", "z_gamma", "half_life")


# ── R0 ────────────────────────────────────────────────────────────────────────

def r0() -> pd.DataFrame:
    rows = []
    spec = pd.read_csv(RES / "dependence_spectrum.csv", parse_dates=["date"])
    for rule in ("k_mp", "k_gap", "k_ah", "k_bai_ng", "k_onatski"):
        v = spec[rule]
        rows.append({"evidence": f"factor count rule {rule} over time (daily, 2000 to 2025)", "source": "results/dependence_spectrum.csv",
                     "key_number": f"median {v.median():.0f}, 10% to 90% range {v.quantile(.1):.0f} to {v.quantile(.9):.0f}, "
                                   f"min {v.min():.0f}, max {v.max():.0f}"})
    k = pd.read_csv(RES / "k_choice.csv")
    for r in k.itertuples():
        rows.append({"evidence": f"k choice: {r.rule}", "source": "results/k_choice.csv", "key_number": f"k = {r.k} ({r.note})"})
    sc = pd.read_csv(RES / "residualization_scores.csv")
    s = sc[sc.horizon == "daily"].groupby("method").excess_corr2.mean().sort_values()
    rows.append({"evidence": "decorrelation (excess squared correlation of residuals), mean over months, daily",
                 "source": "results/residualization_scores.csv",
                 "key_number": "; ".join(f"{m} {v:.4f}" for m, v in s.items())})
    pairs = OUT / "dependence_pairs_summary.csv"
    if pairs.exists():
        p = pd.read_csv(pairs)
        p = p[(p.period == "all")]
        for W_, g in p.groupby("W"):
            d = g[g.fit == "d1c"]
            same = g[g.fit == "none_vs_d1c"]
            rows.append({"evidence": f"detrended rank correlation of phi between the 16 residualizations, W = {W_}",
                         "source": "results/narrative/dependence_pairs_summary.csv",
                         "key_number": f"median over pairs {d.rank_corr_b.median():.2f} (range {d.rank_corr_b.min():.2f} to {d.rank_corr_b.max():.2f}); "
                                       f"share of signals the same {d.signal_same.median():.2f}, opposite {d.signal_opposite.median():.3f}"})
            rows.append({"evidence": f"same method with and without detrending, W = {W_}",
                         "source": "results/narrative/dependence_pairs_summary.csv",
                         "key_number": f"rank correlation of phi, median over methods {same.rank_corr_b.median():.2f}; "
                                       f"share of signals the same {same.signal_same.median():.2f}"})
    return pd.DataFrame(rows)


# ── regimes ───────────────────────────────────────────────────────────────────

def market_regimes(dates, mkt: np.ndarray, vix: pd.Series | None = None) -> pd.DataFrame:
    m = pd.Series(mkt, dates)
    rv = np.sqrt((m ** 2).rolling(21, min_periods=19).mean() * 252)
    med = rv.rolling(252, min_periods=126).median()
    p80 = rv.rolling(504, min_periods=252).quantile(0.8)
    med504 = rv.rolling(504, min_periods=252).median()
    stress = rv > med
    if vix is not None:
        v = vix.reindex(dates)
        vmed = v.rolling(252, min_periods=126).median()
        stress = stress | (v > vmed).fillna(False)
    burst = ((rv > p80) & (rv > 1.5 * med504)).astype(float)
    b_before = burst.shift(21).rolling(43, min_periods=43).max()         # days tau-63 .. tau-21
    b_recent = burst.rolling(64, min_periods=64).max()                   # days tau-63 .. tau
    out = pd.DataFrame({"rv21": rv, "stress_now": stress, "burst_day": burst.astype(bool),
                        "after_burst": b_before == 1, "calm_before": b_recent == 0}, index=dates)
    out["valid"] = rv.notna() & med.notna() & p80.notna() & b_recent.notna()
    return out


def market_residuals(x: np.ndarray, mkt: np.ndarray, w: int = 60) -> np.ndarray:
    """The non-PCA method: residual on a 60 day market beta, as in environment/e2_episodes.py."""
    fin = np.isfinite(x)
    xz = np.where(fin, x, 0.0)
    M = np.repeat(mkt[:, None], x.shape[1], 1)

    def roll(a):
        c = np.cumsum(np.vstack([np.zeros((1,) + a.shape[1:]), a]), axis=0)
        o = np.full(a.shape, np.nan)
        o[w:] = c[w:-1] - c[:-w - 1]
        return o
    n = roll(fin.astype(float))
    sx, sm, sxm, smm = roll(xz), roll(np.where(fin, M, 0)), roll(xz * M), roll(np.where(fin, M * M, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = (sxm - sx * sm / n) / (smm - sm * sm / n)
    beta[n < 0.9 * w] = np.nan
    return x - beta * mkt[:, None]


# ── R1 ────────────────────────────────────────────────────────────────────────

def window_features(dY: np.ndarray, idx: np.ndarray, Xs=(20, 60), chunk: int = 800) -> dict:
    """Features and the matching skill at the sample days idx, for every stock: arrays (len(idx), N)."""
    T, N = dY.shape
    out = {k: np.full((len(idx), N), np.nan, np.float32) for k in ("phi", "resid_vol", "z_gamma", "half_life",
                                                                    *[f"skill{X}" for X in Xs])}
    fin = np.isfinite(dY)
    for c0 in range(0, N, chunk):
        sl = slice(c0, c0 + chunk)
        f = detrend.fit_rolling(dY[:, sl], W, H, "local")
        z = np.where(fin[:, sl], dY[:, sl], 0.0)
        cnt = envlib._roll(fin[:, sl].astype(float), W)
        s1, s2 = envlib._roll(z, W), envlib._roll(z * z, W)
        with np.errstate(invalid="ignore", divide="ignore"):
            sd = np.sqrt(np.maximum(s2 - s1 * s1 / cnt, 0) / (cnt - 1))
        sd = np.where(cnt == W, sd, np.nan)
        phi = np.where(f["window_ok"], f["phi"], np.nan)
        ok = (phi > 0) & (phi < 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            hl = np.where(ok, np.log(2) / -np.log(np.where(ok, phi, 0.5)), np.nan)
            zg = f["trend"] / sd
        out["phi"][:, sl], out["resid_vol"][:, sl] = phi[idx], sd[idx]
        out["z_gamma"][:, sl], out["half_life"][:, sl] = zg[idx], hl[idx]
        for X in Xs:
            out[f"skill{X}"][:, sl] = envlib.skill(f["err_ou"], f["err_rw"], X, H)[idx]
    return out


def boot_dates(values: pd.DataFrame, col: str, group: str, n: int = 500, seed: int = 0, stat="mean"):
    """Group means (or medians) and their difference, with a bootstrap over dates."""
    agg = "median" if stat == "median" else "mean"
    per = values.groupby(["date", group])[col].agg(["sum", "size", "median"]).reset_index()
    dates = per.date.unique()
    rng = np.random.default_rng(seed)

    def est(sub):
        r = {}
        for gname, g in sub.groupby(group):
            r[gname] = (g["sum"].sum() / g["size"].sum()) if agg == "mean" else np.average(g["median"], weights=g["size"])
        return r.get(True, np.nan), r.get(False, np.nan)
    a, b = est(per)
    boot = []
    pos = {d: per.index[per.date == d].values for d in dates}
    for _ in range(n):
        pick = np.concatenate([pos[d] for d in rng.choice(dates, len(dates))])
        x, y = est(per.loc[pick])
        boot.append(x - y)
    return a, b, a - b, np.nanpercentile(boot, 5), np.nanpercentile(boot, 95)


def r1(feat: dict, reg: pd.DataFrame, idx: np.ndarray, dates, controls: dict | None = None, label: str = "",
       Xs=(20, 60)) -> pd.DataFrame:
    rows = []
    rg = reg.iloc[idx]
    use_date = (rg.valid & ~rg.stress_now & (rg.after_burst | rg.calm_before)).values
    for X in Xs:
        matched = (feat[f"skill{X}"] > 0) & np.isfinite(feat["phi"]) & use_date[:, None]
        ii, jj = np.nonzero(matched)
        d = pd.DataFrame({"date": np.asarray(dates)[idx][ii], "after_burst": rg.after_burst.values[ii],
                          **{k: feat[k][ii, jj].astype(float) for k in FEATURES}})
        if controls:                                   # arrays at the sample days (len(idx), N)
            for k, v in controls.items():
                d[k] = np.asarray(v)[ii, jj]
        for k in FEATURES:
            sub = d[np.isfinite(d[k])]
            stat = "median" if k == "half_life" else "mean"
            a, b, diff, lo, hi = boot_dates(sub, k, "after_burst", stat=stat)
            r = {"data": label, "X": X, "feature": k, "stat": stat, "windows_after_burst": int(sub.after_burst.sum()),
                 "windows_calm_before": int((~sub.after_burst).sum()), "dates_after_burst": sub[sub.after_burst].date.nunique(),
                 "dates_calm_before": sub[~sub.after_burst].date.nunique(), "after_burst": a, "calm_before": b,
                 "diff": diff, "lo90": lo, "hi90": hi,
                 **{f"after_burst_q{q}": np.quantile(sub[sub.after_burst][k], q / 100) for q in (10, 50, 90)},
                 **{f"calm_before_q{q}": np.quantile(sub[~sub.after_burst][k], q / 100) for q in (10, 50, 90)}}
            if controls and k != "half_life":
                c = sub.dropna(subset=list(controls))
                cols = [np.ones(len(c)), c.after_burst.astype(float).values]
                for name in controls:
                    if name == "industry":
                        for v in sorted(c[name].unique())[1:]:
                            cols.append((c[name] == v).astype(float).values)
                    else:
                        cols.append(c[name].values)
                X_ = np.column_stack(cols)
                bb, se = cluster_ols(c[k].values, X_, pd.factorize(c.date)[0])
                r.update({"diff_controlled": bb[1], "diff_controlled_lo95": bb[1] - 1.96 * se[1],
                          "diff_controlled_hi95": bb[1] + 1.96 * se[1]})
            rows.append(r)
    return pd.DataFrame(rows)


# ── R2 ────────────────────────────────────────────────────────────────────────

def r2(methods: dict, reg: pd.DataFrame, idx: np.ndarray, dates, label: str, flip_seed: int | None = None,
       reference: str | None = None) -> tuple:
    """Per sample date: agreement between every pair of methods (and with `reference`, e.g. the oracle)."""
    names = list(methods)
    rg = reg.iloc[idx]
    rows = []
    for n_, t in enumerate(idx):
        r = rg.iloc[n_]
        if not (r.valid and not r.stress_now and (r.after_burst or r.calm_before)) or t - W + 1 < 0:
            continue
        blocks = {m: methods[m][t - W + 1:t + 1] for m in names}
        ok = np.all([np.isfinite(b).all(0) for b in blocks.values()], axis=0)
        if ok.sum() < 30:
            continue
        sign = 1.0
        if flip_seed is not None:
            sign = np.where(np.random.default_rng(flip_seed + int(t)).random((W, ok.sum())) < 0.5, -1.0, 1.0)
        fits = {m: detrend.window_ou_detrended(b[:, ok] * sign, trend="local") for m, b in blocks.items()}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ag = agreement(fits[a], fits[b])
                rows.append({"date": np.asarray(dates)[t], "a": a, "b": b, "after_burst": bool(r.after_burst),
                             "rank_corr_phi": ag["rank_corr_b"], "signal_same": ag["signal_same"], "stocks": int(ok.sum())})
    per = pd.DataFrame(rows)
    out = []
    for (a, b), g in per.groupby(["a", "b"]):
        for col in ("rank_corr_phi", "signal_same"):
            s = g.dropna(subset=[col])
            x, y, diff, lo, hi = boot_dates(s, col, "after_burst")     # mean over dates, bootstrap over dates
            out.append({"data": label, "a": a, "b": b, "stat": col, "after_burst": x, "calm_before": y, "diff": diff,
                        "lo90": lo, "hi90": hi, "dates_after_burst": int(s.after_burst.sum()),
                        "dates_calm_before": int((~s.after_burst).sum())})
    return pd.DataFrame(out), per


# ── R3: the synthetic market with a regime change ─────────────────────────────

def simulate_regimes(T=3000, N=300, n_industries=6, n_style=2, bursts=(600, 1100, 1600, 2100, 2600), burst_len=40,
                     vol_mult=3.0, shift_sd=0.3, ou_share=0.3, b=0.9, seed=0):
    """simulate_market, then a regime change during each burst: factor vol times vol_mult and every
    nonzero loading shifted by N(0, shift_sd), both back to normal after the burst. Returns
    (panel, true residual u, factor returns, loadings, burst mask)."""
    m = synthetic.simulate_market(T=T, N=N, n_industries=n_industries, n_style=n_style, ou_share=ou_share, b=b, seed=seed)
    rng = np.random.default_rng(seed + 1)
    f = m.factors.values.copy()
    B = m.loadings.copy()
    u = m.idio.values
    mask = np.zeros(T, bool)
    for s in bursts:
        e = min(s + burst_len, T)
        mask[s:e] = True
        f[s:e] *= vol_mult
        B[s:e] += rng.normal(0, shift_sd, B.shape[1:])[None] * (B[s] != 0)
    x = np.einsum("tnk,tk->tn", B, f) + u
    rf = m.panel.rf
    ret = pd.DataFrame(x + rf.values[:, None], m.panel.ret.index, m.panel.ret.columns)
    market = pd.Series(f[:, 0] + rf.values, ret.index)
    return Panel(ret, m.panel.eligible, m.panel.industry, rf, market, m.panel.cap), u, f, B, mask


def run_synthetic(seed=0) -> tuple:
    panel, u, f, B, mask = simulate_regimes(seed=seed)
    K = f.shape[1]
    x = panel.ret.values - panel.rf.values[:, None]
    mkt = f[:, 0]
    methods = {"oracle": np.where(np.arange(len(u))[:, None] >= 252, u, np.nan),
               f"pca{K}": two_stage_residuals(panel, K)[0].values.astype(np.float64),
               f"pca{max(K // 2, 1)}": two_stage_residuals(panel, max(K // 2, 1))[0].values.astype(np.float64),
               f"pca{2 * K}": two_stage_residuals(panel, 2 * K)[0].values.astype(np.float64),
               "market": market_residuals(x, mkt)}
    dates = panel.ret.index
    reg = market_regimes(dates, mkt)
    idx = np.arange(320, len(dates), STEP)
    r1_rows = []
    for name, e in methods.items():
        for kind in ("real", "sign_flip"):
            ee = e if kind == "real" else flip(e, 99)
            r1_rows.append(r1(window_features(ee, idx), reg, idx, dates, label=f"synthetic {name} {kind}"))
    r2_real, _ = r2(methods, reg, idx, dates, "synthetic real")
    r2_null, _ = r2(methods, reg, idx, dates, "synthetic sign_flip", flip_seed=7)
    counts = reg.iloc[idx][["after_burst", "calm_before", "stress_now"]].mean().to_frame("share_of_dates").T.assign(data="synthetic")
    return pd.concat(r1_rows, ignore_index=True), pd.concat([r2_real, r2_null], ignore_index=True), counts


# ── CRSP ──────────────────────────────────────────────────────────────────────

def run_crsp() -> tuple:
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    dates = p["ret"].index
    x = (p["ret"].values - p["rf"].values[:, None]).astype(np.float32)
    mkt = (p["market"] - p["rf"]).values
    cap = p["cap"].values
    industry = p["industry"]
    industry = industry.values if hasattr(industry, "values") else industry
    del p
    vix = pd.read_csv(HERE.parent / "data" / "public" / "vix_daily.csv", index_col=0, parse_dates=True).iloc[:, 0]
    reg = market_regimes(dates, mkt, vix)
    idx = np.arange(320, len(dates), STEP)
    beta = np.full((len(idx), x.shape[1]), np.nan, np.float32)
    for c0 in range(0, x.shape[1], 800):
        b_, _ = rolling_beta(x[:, c0:c0 + 800].astype(np.float64), mkt)
        beta[:, c0:c0 + 800] = b_[idx]
    controls = {"log_cap": np.log(np.where(cap[idx] > 0, cap[idx], np.nan)), "beta": beta,
                "industry": industry[idx].astype(float)}
    methods = {}
    for k in (18, 6, 50):
        methods[f"pca{k}"] = pd.read_pickle(OUT_DIR / f"residuals_daily_k{k}.pkl")["dY"].values.astype(np.float32)
    methods["market"] = market_residuals(x.astype(np.float64), mkt).astype(np.float32)
    del x
    r1_rows = []
    for kind in ("real", "sign_flip"):
        e = methods["pca18"].astype(np.float64)
        e = e if kind == "real" else flip(e, 20261129)
        feat = window_features(e, idx)
        r1_rows.append(r1(feat, reg, idx, dates, controls=controls, label=f"crsp pca18 {kind}"))
        del e, feat
    r2_real, _ = r2(methods, reg, idx, dates, "crsp real")
    r2_null, _ = r2(methods, reg, idx, dates, "crsp sign_flip", flip_seed=11)
    counts = reg.iloc[idx][["after_burst", "calm_before", "stress_now"]].mean().to_frame("share_of_dates").T.assign(data="crsp")
    return pd.concat(r1_rows, ignore_index=True), pd.concat([r2_real, r2_null], ignore_index=True), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["r0", "crsp", "synthetic", "all"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.part in ("r0", "all"):
        r = r0()
        r.to_csv(OUT / "resid_r0_summary.csv", index=False)
        print(r.to_string(index=False))
    if args.part in ("synthetic", "all"):
        a, b, c = run_synthetic()
        a.to_csv(OUT / "resid_r3_r1_synthetic.csv", index=False)
        b.to_csv(OUT / "resid_r3_r2_synthetic.csv", index=False)
        c.to_csv(OUT / "resid_r3_regime_counts.csv", index=False)
        print(a.round(4).to_string(index=False)); print(b.round(4).to_string(index=False))
    if args.part in ("crsp", "all"):
        a, b, c = run_crsp()
        a.to_csv(OUT / "resid_r1_crsp.csv", index=False)
        b.to_csv(OUT / "resid_r2_crsp.csv", index=False)
        c.to_csv(OUT / "resid_regime_counts_crsp.csv", index=False)
        print(a.round(4).to_string(index=False)); print(b.round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
