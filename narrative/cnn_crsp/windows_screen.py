"""Which spread windows would a desk consider for an OU trade, and among those, how should the trend be handled?
Computations for make_windows_notebook.py (Claude, 1 December 2026). No model, no training.

Windows: 126 days every 10 days from each stretch's first day, ending by 2018-12-31, train and validation stocks
only. For a horizon H the fit uses days 1 to 126 - H, the target (CRPS skill of the one step OU forecast over the
random walk, as cnn_oos) is scored on the last H days.
Base set: windows with a jump filter pass (no daily move on the fit days above 8 sigma_pre, sigma_pre the sd of the
stock's daily residual over the up to 252 days before the window, at least 126) and 756 days of history in the
stretch (V3 needs them; so every option is compared on the same windows).
Screens on the fit days' phi: tau = -1/ln(phi) trading days, half life tau ln 2.
Detrending options: none (demean), v1 (in-window line, extended), v3 (pre-window drift of 756 days).
Mode "own": each option screens with its own phi. Mode "common": the screen uses the None fit's phi for all options.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cnnlib as cl  # noqa: E402
import windows_inspect as wi  # noqa: E402

N, STEP, HS = 126, 10, (5, 10)
OPTS = ("none", "v1", "v3")
ONAME = {"none": "None (demean)", "v1": "V1 (in-window line)", "v3": "V3 (pre-window drift)"}
JUMP_K, SIG_MAX, SIG_MIN, HIST = 8.0, 252, 126, 756
MODES = ("own", "common")
MNAME = {"own": "screened by the option's own fit", "common": "screened by the None fit"}
# (key, label, function of tau) in order of strictness; the 1 day lower bound applies to every screen but the first
SCREENS = [
    ("all", "no screen", lambda tau: np.ones(len(tau), bool)),
    ("hl1", "half life >= 1 day", lambda tau: tau * np.log(2) >= 1),
    ("al", "A&L: tau < 30 days", lambda tau: (tau < 30) & (tau * np.log(2) >= 1)),
    ("hl10", "half life < 10 days", lambda tau: (tau * np.log(2) < 10) & (tau * np.log(2) >= 1)),
    ("hl5", "half life < 5 days", lambda tau: (tau * np.log(2) < 5) & (tau * np.log(2) >= 1)),
]
SNAME = {k: lab for k, lab, _ in SCREENS}
SFUN = {k: f for k, _, f in SCREENS}


def tau_of(phi) -> np.ndarray:
    phi = np.asarray(phi, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((phi > 0) & (phi < 1), -1.0 / np.log(phi), np.inf)


def passes(phi, screen: str) -> np.ndarray:
    return SFUN[screen](tau_of(phi))


def sigma_pre(x: np.ndarray, starts: np.ndarray):
    """sd of the daily moves x[start - n .. start - 1], n = min(252, start); NaN if n < 126."""
    cs, cq = np.r_[0.0, np.cumsum(x)], np.r_[0.0, np.cumsum(x * x)]
    n = np.minimum(starts, SIG_MAX)
    s1, s2 = cs[starts] - cs[starts - n], cq[starts] - cq[starts - n]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (s2 - s1 * s1 / np.maximum(n, 1)) / np.maximum(n - 1, 1)
    return np.where(n >= SIG_MIN, np.sqrt(np.maximum(v, 0)), np.nan)


def stretch_rows(x: np.ndarray, d: np.ndarray, H: int) -> dict:
    """Every window of one stretch's daily moves x (dates d)."""
    M = N - H
    X = np.cumsum(x)
    starts = np.arange(0, len(x) - N + 1, STEP)
    starts = starts[d[starts + N - 1] <= wi.LAST_DAY]
    if not len(starts):
        return {}
    W = X[starts[:, None] + np.arange(N)[None, :]]
    mu3, _ = wi.drifts(X, starts)
    sig = sigma_pre(x, starts)
    mv = np.abs(x[starts[:, None] + np.arange(M)[None, :]]).max(1)          # the fit days' moves
    sdf = x[starts[:, None] + np.arange(M)[None, :]].std(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        jr = mv / sig
    f = {o: wi.fit(W, H, o, mu3) for o in OPTS}
    out = {"start": starts, "d1": d[starts], "sig_ok": np.isfinite(sig), "jump_ok": jr <= JUMP_K,
           "hist756": starts >= HIST, "jump_ratio": jr.astype(np.float32), "vol_ratio": (sdf / sig).astype(np.float32),
           "tabs": np.abs(f["v1"]["tstat"]).astype(np.float32)}
    ok = np.ones(len(starts), bool)
    for o in OPTS:
        ok &= f[o]["ok"]
        out[f"ok_{o}"] = f[o]["ok"]
        for q in ("phi", "crps", "mae"):
            out[f"{q}_{o}"] = f[o][q].astype(np.float32)
    out["fits_ok"] = ok
    return out


def all_rows(data: dict, stocks) -> pd.DataFrame:
    parts = []
    for sample in ("real", "sign_flip"):
        for H in HS:
            for p in stocks:
                inc = data["series"][p]
                for s, L in cl.stretches(np.isfinite(inc)):
                    x = cl.transform(inc[s:s + L], sample, (p, int(s)))
                    r = stretch_rows(x, data["dates"][s:s + L], H)
                    if r:
                        parts.append(pd.DataFrame({"sid": np.int32(p), "s0": np.int32(s), "sample": sample, "H": np.int8(H), **r}))
    df = pd.concat(parts, ignore_index=True)
    df["sample"] = df["sample"].astype("category")
    df["base"] = df.sig_ok & df.jump_ok & df.hist756 & df.fits_ok
    return df


def counts(df: pd.DataFrame) -> pd.DataFrame:
    """How the filters thin the windows, per sample and H."""
    rows = []
    for (smp, H), g in df.groupby(["sample", "H"], observed=True):
        rows.append({"sample": smp, "H": H, "windows": len(g), "stocks": g.sid.nunique(),
                     "with sigma_pre (126 days before)": int(g.sig_ok.sum()),
                     "and no jump > 8 sigma_pre": int((g.sig_ok & g.jump_ok).sum()),
                     "jump filter drop share": 1 - (g.sig_ok & g.jump_ok).sum() / g.sig_ok.sum(),
                     "and 756 days history (base set)": int(g.base.sum()), "base stocks": g.sid[g.base].nunique()})
    return pd.DataFrame(rows)


def boot_counts(stocks: np.ndarray, B: int = 1000, seed: int = 0) -> np.ndarray:
    """(B, S) how often each stock is drawn in each bootstrap draw (one draw set shared by every comparison)."""
    rng = np.random.default_rng(seed)
    S = len(stocks)
    return np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(B)]).astype(float)


def _r2(y, t):
    if len(y) < 10:
        return np.nan
    A = np.c_[np.ones_like(t), t, t * t]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return 1 - (y - A @ coef).var() / y.var()


def summarize(df: pd.DataFrame, B: int = 1000):
    """Per H, option, mode, screen and sample: pass rate, windows, stocks, target statistics, trend R^2; and
    real minus null with 90% intervals from a bootstrap over stocks."""
    base = df[df.base]
    stocks = np.sort(base.sid.unique())
    C = boot_counts(stocks, B)
    rows, diffs = [], []
    for H in HS:
        gH = base[base.H == H]
        for o in OPTS:
            lo, hi = np.nanpercentile(gH[f"crps_{o}"].values, [1, 99])
            for mode in MODES:
                phicol = f"phi_{o}" if mode == "own" else "phi_none"
                for sc, _, _ in SCREENS:
                    per = {}
                    for smp in ("real", "sign_flip"):
                        g = gH[gH["sample"] == smp]
                        m = passes(g[phicol].values, sc)
                        y = g[f"crps_{o}"].values[m].astype(float)
                        yw = np.clip(y, lo, hi)
                        mae = g[f"mae_{o}"].values[m].astype(float)
                        sidx = np.searchsorted(stocks, g.sid.values[m])
                        rows.append({"H": H, "option": o, "mode": mode, "screen": sc, "sample": smp,
                                     "base_windows": len(g), "pass_rate": m.mean(), "windows": int(m.sum()),
                                     "stocks": len(np.unique(sidx)), "crps_mean": y.mean() if len(y) else np.nan,
                                     "crps_mean_w": yw.mean() if len(y) else np.nan,
                                     "crps_median": np.median(y) if len(y) else np.nan,
                                     "crps_pos": (y > 0).mean() if len(y) else np.nan,
                                     "mae_pos": (mae > 0).mean() if len(y) else np.nan,
                                     "r2_trend": _r2(yw, g.tabs.values[m].astype(float))})
                        S = len(stocks)
                        per[smp] = {"n": np.bincount(sidx, minlength=S).astype(float),
                                    "crps_mean_w": np.bincount(sidx, yw, minlength=S),
                                    "crps_pos": np.bincount(sidx, (y > 0).astype(float), minlength=S),
                                    "mae_pos": np.bincount(sidx, (mae > 0).astype(float), minlength=S)}
                    for stat in ("crps_mean_w", "crps_pos", "mae_pos"):
                        a, b = per["real"], per["sign_flip"]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            full = a[stat].sum() / a["n"].sum() - b[stat].sum() / b["n"].sum()
                            bs = (C @ a[stat]) / (C @ a["n"]) - (C @ b[stat]) / (C @ b["n"])
                        bs = bs[np.isfinite(bs)]
                        lo90, hi90 = np.quantile(bs, [0.05, 0.95]) if len(bs) else (np.nan, np.nan)
                        diffs.append({"H": H, "option": o, "mode": mode, "screen": sc, "stat": stat,
                                      "real_minus_null": full, "lo90": lo90, "hi90": hi90})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def overlap(df: pd.DataFrame) -> pd.DataFrame:
    """Mode own: windows passing per option, and the overlap of the options' passing sets."""
    rows = []
    base = df[df.base]
    for (smp, H), g in base.groupby(["sample", "H"], observed=True):
        for sc, _, _ in SCREENS:
            P = {o: passes(g[f"phi_{o}"].values, sc) for o in OPTS}
            r = {"sample": smp, "H": H, "screen": sc, "base": len(g)}
            for o in OPTS:
                r[f"pass_{o}"] = int(P[o].sum())
            for a, b in (("none", "v1"), ("none", "v3"), ("v1", "v3")):
                u = (P[a] | P[b]).sum()
                r[f"jaccard_{a}_{b}"] = (P[a] & P[b]).sum() / u if u else np.nan
            r["all_three"] = int((P["none"] & P["v1"] & P["v3"]).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def describe(df: pd.DataFrame) -> pd.DataFrame:
    """What the windows passing each screen (None fit, H = 5) look like, real and null."""
    rows = []
    g0 = df[df.base & (df.H == 5)]
    for smp in ("real", "sign_flip"):
        g = g0[g0["sample"] == smp]
        for sc, _, _ in SCREENS:
            q = g[passes(g.phi_none.values, sc)]
            rows.append({"sample": smp, "screen": sc, "windows": len(q),
                         "median half life (None fit)": float(np.median(tau_of(q.phi_none.values)) * np.log(2)),
                         "median |t_b|": float(q.tabs.median()), "share |t_b| > 5": float((q.tabs > 5).mean()),
                         "median largest move / sigma_pre": float(q.jump_ratio.median()),
                         "share largest move > 4 sigma_pre": float((q.jump_ratio > 4).mean()),
                         "median sd of moves / sigma_pre": float(q.vol_ratio.median())})
    return pd.DataFrame(rows)


def candidates(summ: pd.DataFrame, diff: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """One row per setup (screen x option x mode; None's two modes are the same setup)."""
    out = []
    jf = df[df.sig_ok & df.jump_ok & df.ok_none & df.ok_v1 & (df["sample"] == "real")]      # no 756 day requirement
    for sc, _, _ in SCREENS:
        for o in OPTS:
            for mode in MODES:
                if o == "none" and mode == "common":
                    continue
                r = {"screen": SNAME[sc], "detrending": ONAME[o], "screened by": "own fit" if mode == "own" else "None fit"}
                for H in HS:
                    s = summ[(summ.H == H) & (summ.option == o) & (summ["mode"] == mode) & (summ.screen == sc)].set_index("sample")
                    dd = diff[(diff.H == H) & (diff.option == o) & (diff["mode"] == mode) & (diff.screen == sc)].set_index("stat")
                    r[f"H{H} windows"] = int(s.loc["real", "windows"])
                    if H == 5:
                        r["H5 stocks"] = int(s.loc["real", "stocks"])
                        r["H5 pass real / null"] = f"{s.loc['real', 'pass_rate']:.1%} / {s.loc['sign_flip', 'pass_rate']:.1%}"
                        r["H5 mean CRPS skill (real)"] = round(s.loc["real", "crps_mean_w"], 4)
                        r["H5 share > 0 (real)"] = f"{s.loc['real', 'crps_pos']:.1%}"
                        r["H5 trend R2 (real)"] = f"{s.loc['real', 'r2_trend']:.1%}"
                    m = dd.loc["crps_mean_w"]
                    r[f"H{H} real minus null, mean"] = f"{m.real_minus_null:+.4f} ({m.lo90:+.4f}, {m.hi90:+.4f})"
                    p = dd.loc["crps_pos"]
                    r[f"H{H} real minus null, share > 0"] = f"{p.real_minus_null * 100:+.1f} ({p.lo90 * 100:+.1f}, {p.hi90 * 100:+.1f}) pts"
                if o in ("none", "v1"):
                    q = jf[jf.H == 5]
                    r["H5 windows without the 756 day history"] = int(passes(q[f"phi_{o}" if mode == "own" else "phi_none"].values, sc).sum())
                else:
                    r["H5 windows without the 756 day history"] = np.nan
                out.append(r)
    return pd.DataFrame(out)


def window_detail(data: dict, sid: int, s0: int, start: int, sample: str, H: int = 5) -> dict:
    inc = data["series"][sid]
    L = next(L for s, L in cl.stretches(np.isfinite(inc)) if s == s0)
    x = cl.transform(inc[s0:s0 + L], sample, (sid, int(s0)))
    X = np.cumsum(x)
    W = X[start:start + N][None, :]
    mu3, _ = wi.drifts(X, np.array([start]))
    return {"sid": sid, "sample": sample, "dates": data["dates"][s0 + start:s0 + start + N], "W": W[0], "H": H,
            "fits": {o: wi.fit(W, H, o, mu3) for o in OPTS}}


def draw(ax, D: dict, o: str, fs, title_head: str = "", inset: bool = True, small: bool = False):
    """One window under option o: the window (rebased to 0), the fitted level or line, the scored days, the one
    step OU and random walk forecasts with their errors."""
    H = D["H"]
    M = N - H
    k, ks = np.arange(1, N + 1), np.arange(M, N)
    W0 = D["W"][0]
    W = D["W"] - W0
    f = D["fits"][o]
    base, Y, phi = f["base"][0] - W0, f["Y"][0], f["phi"][0]
    ou, rw = base[ks] + phi * Y[ks - 1], W[ks - 1] + base[ks] - base[ks - 1]
    axes = [ax, ax.inset_axes([0.60, 0.04, 0.38, 0.40])] if inset else [ax]
    for a in axes:
        a.axvspan(M + 0.5, N + 0.5, color=fs.NULL, alpha=0.10, linewidth=0)
        a.plot(k, W, color=fs.REAL, linewidth=0.9, label="window")
        a.plot(k[:M], base[:M], color=fs.FOURTH, linewidth=1.2, label="window mean or fitted line")
        a.plot(k[M - 1:], base[M - 1:], color=fs.FOURTH, linewidth=1.2, linestyle="--")
        a.plot(k[ks], ou, "o", color=fs.THIRD, markersize=3.5, label="OU forecast")
        a.plot(k[ks], rw, "x", color=fs.NULL, markersize=4.5, label="random walk forecast")
        for kk, u, v, y in zip(k[ks], ou, rw, W[ks]):
            a.plot([kk - 0.15] * 2, [u, y], color=fs.THIRD, linewidth=0.9)
            a.plot([kk + 0.15] * 2, [v, y], color=fs.NULL, linewidth=0.9)
    if inset:
        ins = axes[1]
        vals = np.r_[W[M - 6:], ou, rw]
        pad = 0.15 * (vals.max() - vals.min() + 1e-9)
        ins.set_xlim(M - 5.5, N + 0.5)
        ins.set_ylim(vals.min() - pad, vals.max() + pad)
        ins.set_xticks([M - 4, M, N])
        ins.tick_params(labelsize=5)
        ins.grid(False)
    hl = np.log(2) * tau_of([phi])[0]
    ax.set_title(f"{title_head}phi {phi:.3f}, half life {hl:.1f} d\nCRPS skill {f['crps'][0]:+.3f}, MAE gain {f['mae'][0]:+.3f}",
                 loc="left", fontsize=6.5 if small else 7.5)
    ax.tick_params(labelsize=6 if small else 8)
