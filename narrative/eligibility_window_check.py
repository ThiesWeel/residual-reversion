"""Windows lost because the stock must stay in the universe through the scored days (audit item I2; CRSP, aggregates
only).

Residuals exist only while a stock is in the universe (top 25% at the previous close), and a window needs 126
consecutive residual days, so a window is kept only if its stock stays in the universe through the 10 scored days.
Whether it stays depends on prices after the forecast origin. This script measures how many screened windows that rule
drops, and reruns OU's closure gap (real minus null, the statistic of README section 4) with the universe required only
through the last fit day.

Method. Windows sit on the published grid (every 20 days within a stretch of residual days, at least 252 days in, as
explore_t2.build with the A&L screen, the jump filter and the same development and test definitions). A window whose
116 fit days lie in the stretch but whose scored days run past its end is dropped by the published rule. For those
windows we compute the residual on the scored days the way the pipeline treats a stock outside the core
(factor_residuals.two_stage_residuals): the day's PCA factors from the core stocks' previous 252 days, and an OLS of the
stock's own previous 252 days on them, with its intercept. The sign flip null draws its signs per stock and stretch with
the published seeds, so the published windows keep their signs and the recovered days get new ones. Checks before
anything is reported: the regression path reproduces published residuals on core stock days, and the windows the
published rule keeps reproduce the stored windows of explore_t2 (outputs/narrative/cnn_crsp/v2/explore/
N126_H10_al_*.npz) in count and in closure gap, on development windows (flag dev, pooled gap +0.014; notebook 2's
+0.013 is a mean over folds) and on test windows (+0.059). Windows whose scored days would run past the last data day
are left out under both rules.

Decision rule, fixed before the run: the condition is judged to matter if, on the development or the test windows,
the pooled closure gap with the universe required only through the last fit day differs from the pooled gap under the
published rule by more than 0.010, or more than 5% of the screened windows are lost to the condition. Intervals:
2,000 draws of months, and for the test windows also of stocks and of stocks and months.

  python narrative/eligibility_window_check.py
Writes results/narrative/eligibility_window_check.csv (aggregates only).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(HERE / "cnn_crsp"), str(ROOT)]
import explore_t2 as ex  # noqa: E402  (sets the published window step of 20)
import build2 as b2  # noqa: E402
import cnn2lib as c2  # noqa: E402
import cnnlib as cl  # noqa: E402
from judge_vs_df_filter import WSpearman  # noqa: E402

OUT = ROOT / "results" / "narrative" / "eligibility_window_check.csv"
K, WINDOW, MIN_OBS, H = 18, 252, 126, 10
B = 2000
STORED = ROOT / "outputs" / "narrative" / "cnn_crsp" / "v2" / "explore"


def stop(msg):
    print("CHECK FAILED:", msg)
    sys.exit(1)


def extension_residuals(D, panel_x, rf, elig):
    """Residuals on up to H days after the end of every stretch of published residual days, by the regression path."""
    from residual_reversion.factor_residuals import fit_window, regress_on_factors
    V = D["V"]
    T, N = V.shape
    finite = np.isfinite(panel_x)
    counts = np.vstack([np.zeros(N, dtype=np.int32), np.cumsum(finite, axis=0, dtype=np.int32)])
    req = {}
    for j in range(N):
        for s0, L in cl.stretches(np.isfinite(V[:, j])):
            if L < c2.PRE + c2.N - H:
                continue
            for t in range(s0 + L, min(s0 + L + H, T)):
                req.setdefault(t, []).append(j)
    ext = {}
    check = []
    t0 = time.time()
    for n_day, t in enumerate(sorted(req)):
        in_window = counts[t] - counts[t - WINDOW]
        core = np.flatnonzero(elig[t] & (in_window == WINDOW))
        if len(core) <= K + 1:
            continue
        fit = fit_window(panel_x[t - WINDOW:t], core, K)
        Ft = fit.V.T @ np.nan_to_num((panel_x[t, core] - fit.m) / fit.s)
        js = np.array([j for j in req[t] if finite[t, j] and in_window[j] >= MIN_OBS])
        if n_day % 50 == 0:   # check the regression path on 3 core stocks with published residuals
            probe = [j for j in core[:: max(1, len(core) // 3)][:3] if np.isfinite(V[t, j])]
            js_all = np.r_[js, probe].astype(int) if len(js) else np.array(probe, dtype=int)
        else:
            probe, js_all = [], js
        if not len(js_all):
            continue
        coef = regress_on_factors(panel_x[t - WINDOW:t, js_all], fit.Z @ fit.V, finite[t - WINDOW:t, js_all])
        fitted = coef[:, 0] + coef[:, 1:] @ Ft
        r_t = panel_x[t, js_all] + rf[t]
        res = np.log1p(np.maximum(r_t, -0.99)) - np.log1p(np.maximum(rf[t] + fitted, -0.99))
        for j, v in zip(js_all[:len(js)], res[:len(js)]):
            ext[(t, int(j))] = v
        for j, v in zip(js_all[len(js):], res[len(js):]):
            check.append(abs(v - V[t, j]))
    if not check or max(check) > 1e-5:
        stop(f"regression path does not reproduce published core residuals (max diff {max(check) if check else 'none'})")
    print(f"extension residuals: {len(ext)} stock days on {len(req)} days; regression path matches published residuals "
          f"on {len(check)} core stock days (max diff {max(check):.1e}); {time.time() - t0:.0f}s", flush=True)
    return ext


def windows(D, ext, sample):
    V, dates, perm = D["V"], D["dates"], D["perm"]
    sp = b2.split_stocks(V, perm)
    N, M = c2.N, c2.N - H
    rows = []
    for j, p in enumerate(perm):
        p = int(p)
        if p not in sp:
            continue
        inc = V[:, j].astype(np.float64)
        for s0, L in cl.stretches(np.isfinite(inc)):
            e = []
            for t in range(s0 + L, min(s0 + L + H, len(dates))):
                if (t, j) not in ext:
                    break
                e.append(ext[(t, j)])
            x = cl.transform(np.r_[inc[s0:s0 + L], e], sample, (p, int(s0)))
            x = np.r_[x, np.zeros(H - len(e))]                            # padding only, never scored
            st = np.arange(0, len(x) - N + 1, c2.STEP)
            st = st[(st >= c2.PRE) & (st + M <= L) & (s0 + st + N <= len(dates))]
            if not len(st):
                continue
            w = c2.window_block(x, st, H)
            Y = np.cumsum(x)[st[:, None] + np.arange(N)[None, :]]
            Y = Y - Y[:, :M].mean(1)[:, None]
            y = (np.abs(Y[:, M - 1]) - np.abs(Y[:, M:]).mean(1)) / w["sig_pre"]
            keep = w["ok"] & np.isfinite(y) & w["jump_ok"] & ex.screen_of(w["phi"], "al")
            g0 = s0 + st
            dlast = dates[g0 + N - 1]
            dev = (sp[p] != "test") & (dlast <= c2.VAL_END)
            test = (sp[p] == "test") & (dates[g0 + M] >= c2.TEST_START)
            keep &= dev | test
            kind = np.where(st + N <= L, "published", np.where(st + N <= L + len(e), "recovered", "lost"))
            gap = np.abs(Y[:, M - 1]) / w["sig_pre"]
            phi = w["phi"]
            clo = gap * (1 - np.mean(phi[:, None] ** np.arange(1, H + 1)[None, :], 1))
            for i in np.flatnonzero(keep):
                rows.append((p, "test" if test[i] else "dev", kind[i], y[i], clo[i], dates[g0[i] + M]))
    return pd.DataFrame(rows, columns=["sid", "part", "kind", "y", "closure", "dscore"])


def gap_and_intervals(R, Nl, how, rng):
    def arms(df):
        month = pd.to_datetime(df.dscore).dt.to_period("M").astype(str).to_numpy()
        return {"x": df.closure.to_numpy(), "y": df.y.to_numpy(), "sid": df.sid.to_numpy(), "month": month}
    a, b = arms(R), arms(Nl)
    point = spearmanr(a["x"], a["y"])[0] - spearmanr(b["x"], b["y"])[0]
    stocks, months = np.union1d(a["sid"], b["sid"]), np.union1d(a["month"], b["month"])
    fa, fb = WSpearman(a["x"], a["y"]), WSpearman(b["x"], b["y"])
    ia = (np.searchsorted(stocks, a["sid"]), np.searchsorted(months, a["month"]))
    ib = (np.searchsorted(stocks, b["sid"]), np.searchsorted(months, b["month"]))
    out = {}
    for name in how:
        v = []
        for _ in range(B):
            cs = np.bincount(rng.integers(0, len(stocks), len(stocks)), minlength=len(stocks)).astype(float)
            cm = np.bincount(rng.integers(0, len(months), len(months)), minlength=len(months)).astype(float)
            wa = (cs[ia[0]] if "stocks" in name else 1.0) * (cm[ia[1]] if "months" in name else 1.0)
            wb = (cs[ib[0]] if "stocks" in name else 1.0) * (cm[ib[1]] if "months" in name else 1.0)
            wa, wb = np.broadcast_to(wa, a["x"].shape).copy(), np.broadcast_to(wb, b["x"].shape).copy()
            v.append(fa(wa) - fb(wb))
        out[name] = (np.percentile(v, 5), np.percentile(v, 95))
    return point, out


def main():
    from residual_reversion.config import OUT_DIR
    import gc
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    cols = np.asarray(p["ret"].columns).astype(np.int64)
    rf = p["rf"].values.astype(np.float64)
    x = p["ret"].values.astype(np.float64) - rf[:, None]
    elig = p["eligible"].values.astype(bool)
    del p
    gc.collect()
    d = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"]    # the inputs of b2.load_inputs, without the context
    ax = np.load(c2.PRIVATE / "axes.npz")
    if not (np.array_equal(ax["permnos"], np.asarray(d.columns).astype(np.int64)) and np.array_equal(ax["permnos"], cols)):
        stop("panel, residual and axes columns differ")
    D = {"V": d.values, "dates": ax["dates"], "perm": ax["permnos"]}
    del d
    gc.collect()
    ext = extension_residuals(D, x, rf, elig)
    del x, elig
    gc.collect()
    W = {s: windows(D, ext, s) for s in ("real", "sign_flip")}
    rng = np.random.default_rng(0)
    rows = []
    for part in ("dev", "test"):
        R, Nl = W["real"][W["real"].part == part], W["sign_flip"][W["sign_flip"].part == part]
        for arm, df in (("real", R), ("null", Nl)):
            n = df.kind.value_counts()
            rows.append({"part": part, "what": f"windows, {arm}", "published": n.get("published", 0),
                         "recovered": n.get("recovered", 0), "lost_unrecoverable": n.get("lost", 0),
                         "share_lost_to_rule": (n.get("recovered", 0) + n.get("lost", 0)) / len(df)})
        Rp, Np = R[R.kind == "published"], Nl[Nl.kind == "published"]
        g_pub = spearmanr(Rp.closure, Rp.y)[0] - spearmanr(Np.closure, Np.y)[0]
        ref = []
        for tag, mine in (("real", Rp), ("sign_flip", Np)):
            d = np.load(STORED / f"N126_H10_al_{tag}.npz", allow_pickle=True)
            m = d["dev"] if part == "dev" else d["part"] == "test"
            if m.sum() != len(mine):
                stop(f"{part} {tag}: {len(mine)} windows under the published rule, {int(m.sum())} stored")
            ref.append(spearmanr(d["closure"][m], d["y"][m])[0])
        if abs(g_pub - (ref[0] - ref[1])) > 1e-6:
            stop(f"{part}: published windows give {g_pub:+.5f}, the stored windows {ref[0] - ref[1]:+.5f}")
        print(f"{part}: published rule reproduces the stored windows ({len(Rp)} real, {len(Np)} null, gap {g_pub:+.4f})")
        how = ("months", "stocks", "stocks and months") if part == "test" else ("months",)
        for name, (Rr, Nr) in (("published rule", (Rp, Np)),
                               ("universe through the last fit day", (R[R.kind != "lost"], Nl[Nl.kind != "lost"]))):
            g, iv = gap_and_intervals(Rr, Nr, how, rng)
            for b_name, (lo, hi) in iv.items():
                rows.append({"part": part, "what": f"closure gap, {name}", "bootstrap": b_name, "gap": g,
                             "lo90": lo, "hi90": hi, "windows_real": len(Rr), "windows_null": len(Nr)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, float_format="%.5f")
    print(out.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    verdict = []
    for part in ("dev", "test"):
        g0 = out[(out.part == part) & (out.what == "closure gap, published rule")].gap.iloc[0]
        g1 = out[(out.part == part) & (out.what == "closure gap, universe through the last fit day")].gap.iloc[0]
        lost = out[(out.part == part) & out.what.str.startswith("windows")].share_lost_to_rule.max()
        verdict.append(abs(g1 - g0) > 0.010 or lost > 0.05)
        print(f"{part}: gap {g0:+.4f} published rule, {g1:+.4f} relaxed; up to {lost:.1%} of windows lost to the rule")
    print("\nDecision: the eligibility condition", "matters" if any(verdict) else "does not matter", "by the rule.")


if __name__ == "__main__":
    main()
