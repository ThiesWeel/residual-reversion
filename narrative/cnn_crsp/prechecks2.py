"""Prechecks 3 to 5 of the second CNN design (DESIGN.md) and PRECHECKS.md. Written by Claude, 1 December 2026.

  python narrative/cnn_crsp/prechecks2.py shuffled | smoke | pos_a | pos_b | pytest | write
Each check writes results/narrative/cnn_crsp/v2/prechecks/<check>.json (aggregates only); `write` composes
narrative/cnn_crsp/PRECHECKS.md from them and prints whether every precheck passed (exit 0) or not (exit 1).
Positive controls are synthetic (E0's OU construction), with the same windows, filters, screen, inputs, training
settings and split rules as the CRSP runs.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import cnn2lib as c2  # noqa: E402
import cnnlib as cl  # noqa: E402
import train2 as t2  # noqa: E402

OUT = c2.RES / "prechecks"
ROOT = HERE.parents[1]


def save(name, d):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(d, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in d.items() if k != "history"}, default=float, indent=1)[:3000], flush=True)


# ---------------------------------------------------------------- 1, 2: pytest
def check_pytest():
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(HERE / "test_cnn2.py")], capture_output=True, text=True,
                       cwd=str(ROOT))
    last = [l for l in r.stdout.strip().splitlines() if l.strip()][-1]
    save("pytest", {"returncode": r.returncode, "summary": last, "passes": r.returncode == 0, "seconds": round(time.time() - t0)})


# ---------------------------------------------------------------- 3: shuffled labels
def check_shuffled():
    info = t2.run("r1", "real", frac=0.2, epochs=5, shuffle=True, tag="_shuffled")
    n = info["counts"]["val"]["windows"]
    bound = 3 / np.sqrt(n)
    save("shuffled", {"val_spearman": info["val_spearman"], "n_val": n, "bound": bound,
                      "passes": abs(info["val_spearman"]) <= bound, "train_windows": info["counts"]["train"]["windows"],
                      "seconds": info["seconds"]})


# ---------------------------------------------------------------- 5: smoke
def check_smoke():
    out = {}
    for s in ("real", "sign_flip"):
        info = t2.run("r1", s, frac=0.05, epochs=3, tag="_smoke", overfit=(s == "real"))
        out[s] = {k: info[k] for k in ("counts", "seconds", "peak_gb", "free_gb_end", "val_spearman", "overfit")}
    ov = out["real"]["overfit"]
    out["passes"] = bool(ov["passes"] and min(out[s]["free_gb_end"] for s in out if s != "passes") >= 1.0)
    save("smoke", out)


# ---------------------------------------------------------------- 4: positive controls (synthetic)
def synthetic_windows(U: np.ndarray, dates: np.ndarray, H: int = 5):
    """Windows of a synthetic residual panel U (T, N): one stretch per stock, the same construction as build2."""
    T, Nst = U.shape
    sq = np.r_[0.0, np.cumsum((U ** 2).sum(1))]
    t = np.arange(19, T)
    mvol = np.full(T, np.nan)
    mvol[t] = np.sqrt((sq[t + 1] - sq[t - 19]) / (20 * Nst))
    M = c2.N - H
    sp = c2.stock_split(np.arange(Nst))
    rows = {k: [] for k in ("sid", "Wf", "mvr", "sig", "y", "hl10", "keep", "dscore", "dlast", "d1")}
    for j in range(Nst):
        x = U[:, j]
        st = c2.starts_of(T)
        w = c2.window_block(x, st, H)
        cx = c2.context_block(st, M, mvol, None, None, None)
        keep = w["ok"] & w["jump_ok"] & c2.screen(w["phi"], "hl10")
        rows["sid"].append(np.full(keep.sum(), j))
        rows["Wf"].append(w["Wf"][keep])
        rows["mvr"].append(np.nan_to_num(cx["mvr"][keep], nan=1.0))
        rows["sig"].append(w["sig_pre"][keep].astype(np.float32))
        rows["y"].append(w["y"][keep])
        rows["d1"].append(dates[st[keep]])
        rows["dscore"].append(dates[st[keep] + M])
        rows["dlast"].append(dates[st[keep] + c2.N - 1])
    R = {k: np.concatenate(v) for k, v in rows.items() if v and k not in ("hl10", "keep")}
    part = c2.part_of(np.array([sp[int(s)] for s in R["sid"]]), R["d1"], R["dscore"], R["dlast"])
    return R, part


def fit_predict(R, part, kind):
    lo, hi = np.percentile(R["y"][part == "train"], [1, 99])
    take = lambda p, clip: {"Wf": R["Wf"][part == p], "sig": R["sig"][part == p], "mvr": R["mvr"][part == p],
                            "y": np.clip(R["y"][part == p], lo, hi) if clip else R["y"][part == p], "ctx": None}
    model, hist, predict = t2.train_model(take("train", True), take("val", True), kind, 0, verbose=False)
    te = take("test", False)
    pred = predict(te)
    import torch
    del model
    torch.cuda.empty_cache()
    return pred, te["y"], R["sid"][part == "test"], len(hist)


def boot_rho(preds: dict, B=1000, seed=0):
    """Spearman per entry and 90% intervals from a bootstrap over test stocks (the same stocks for every entry)."""
    from scipy.stats import rankdata
    def rho(a, b):
        return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    keys = list(preds)
    sids = np.unique(np.concatenate([preds[k][2] for k in keys]))
    by = {k: {s: np.flatnonzero(preds[k][2] == s) for s in sids} for k in keys}
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in keys}
    for _ in range(B):
        d = rng.choice(sids, len(sids))
        for k in keys:
            i = np.concatenate([by[k][s] for s in d])
            draws[k].append(rho(preds[k][0][i], preds[k][1][i]))
    point = {k: rho(preds[k][0], preds[k][1]) for k in keys}
    return point, {k: np.array(v) for k, v in draws.items()}


def ci(v):
    return [float(np.percentile(v, 5)), float(np.percentile(v, 95))]


def segments_panel(T, Nst, seed=11, seg=252):
    """(a) OU with per window strength: 252 day segments, each with its own OU share pi ~ U(0, 0.8) and speed
    b ~ U(0.80, 0.97); E0's construction u = sqrt(1 - pi) s z + o_t - o_{t-1}, o_t = b o_{t-1} + sqrt(pi (1 + b)/2) s eta."""
    rng = np.random.default_rng(seed)
    U = np.empty((T, Nst))
    for j in range(Nst):
        s = 0.015 * rng.uniform(0.6, 1.4)
        z, eta = rng.standard_normal(T), rng.standard_normal(T)
        nseg = T // seg + 1
        pi = np.repeat(rng.uniform(0, 0.8, nseg), seg)[:T]
        b = np.repeat(rng.uniform(0.80, 0.97, nseg), seg)[:T]
        o = np.zeros(T)
        for t in range(1, T):
            o[t] = b[t] * o[t - 1] + np.sqrt(pi[t] * (1 + b[t]) / 2) * s * eta[t]
        U[:, j] = np.sqrt(1 - pi) * s * z + np.diff(o, prepend=0.0)
    return U


def flip(U):
    return np.column_stack([cl.transform(U[:, j], "sign_flip", (j, 0)) for j in range(U.shape[1])])


def check_pos_a(Nst=400):
    t0 = time.time()
    dates = np.load(c2.PRIVATE / "axes.npz")["dates"]
    U = segments_panel(len(dates), Nst)
    out, preds = {}, {}
    for name, panel in (("real", U), ("sign_flip", flip(U))):
        R, part = synthetic_windows(panel, dates)
        p, y, sid, ep = fit_predict(R, part, "vol")
        preds[name] = (p, y, sid)
        out[f"{name}_counts"] = {q: int((part == q).sum()) for q in ("train", "val", "test")}
        out[f"{name}_epochs"] = ep
        del R
    point, draws = boot_rho(preds)
    d = draws["real"] - draws["sign_flip"]
    out.update({"rho_real": point["real"], "rho_real_ci": ci(draws["real"]), "rho_null": point["sign_flip"],
                "rho_null_ci": ci(draws["sign_flip"]), "real_minus_null": point["real"] - point["sign_flip"],
                "real_minus_null_ci": ci(d), "seconds": round(time.time() - t0)})
    out["passes"] = bool(out["rho_real"] >= 0.10 and out["rho_real_ci"][0] > 0 and out["real_minus_null_ci"][0] > 0)
    out["null_alone_clearly_positive"] = bool(out["rho_null"] >= 0.10 and out["rho_null_ci"][0] > 0)
    save("pos_a", out)


def check_pos_b(Nst=300):
    t0 = time.time()
    from residual_reversion import synthetic
    dates = np.load(c2.PRIVATE / "axes.npz")["dates"]
    r = synthetic.simulate_market_regime(T=len(dates), N=Nst, n_industries=1, n_style=0, pi_stress=0.8, b=0.9,
                                         planted_share=1.0, seed=7)
    U = r.market.idio.values.astype(float)
    del r
    R, part = synthetic_windows(U, dates)
    out, preds = {"counts": {q: int((part == q).sum()) for q in ("train", "val", "test")}}, {}
    for kind in ("vol", "shape"):
        p, y, sid, ep = fit_predict(R, part, kind)
        preds[kind] = (p, y, sid)
        out[f"{kind}_epochs"] = ep
    point, draws = boot_rho(preds)
    d = draws["vol"] - draws["shape"]
    out.update({"rho_vol": point["vol"], "rho_vol_ci": ci(draws["vol"]), "rho_shape": point["shape"],
                "rho_shape_ci": ci(draws["shape"]), "vol_minus_shape": point["vol"] - point["shape"],
                "vol_minus_shape_ci": ci(d), "seconds": round(time.time() - t0)})
    out["passes"] = bool(out["vol_minus_shape_ci"][0] > 0)
    save("pos_b", out)


# ---------------------------------------------------------------- PRECHECKS.md
def write():
    J = {k: json.loads((OUT / f"{k}.json").read_text(encoding="utf-8")) for k in ("pytest", "shuffled", "pos_a", "pos_b", "smoke")
         if (OUT / f"{k}.json").exists()}
    ok = {k: bool(v.get("passes")) for k, v in J.items()}
    allpass = len(ok) == 5 and all(ok.values())
    f = lambda x: f"{x:+.3f}"
    L = ["# CNN on CRSP, second design: prechecks", "",
         f"*Written by `prechecks2.py write` (Claude), {time.strftime('%d %B %Y %H:%M')}, before any full CNN training. "
         "Criteria fixed in `DESIGN.md` (Prechecks). Results: `results/narrative/cnn_crsp/v2/prechecks/*.json`.*", "",
         f"**Overall: {'all prechecks pass; the CNN run goes ahead.' if allpass else 'NOT all prechecks pass; the CNN run is skipped.'}**", "",
         "| Precheck | Result | Passes |", "|---|---|---|"]
    if "pytest" in J:
        L.append(f"| 1, 2. Leakage, target and null tests (`test_cnn2.py`) | {J['pytest']['summary']} | {ok['pytest']} |")
    if "shuffled" in J:
        s = J["shuffled"]
        L.append(f"| 3. Shuffled labels (20% of training stocks, 5 epochs) | validation rank correlation {f(s['val_spearman'])}, "
                 f"bound $\\pm${s['bound']:.3f} ({s['n_val']:,} windows) | {ok['shuffled']} |")
    if "pos_a" in J:
        a = J["pos_a"]
        L.append(f"| 4a. Positive control, OU with per window strength | test rank correlation real {f(a['rho_real'])} "
                 f"({f(a['rho_real_ci'][0])}, {f(a['rho_real_ci'][1])}); sign flip {f(a['rho_null'])} "
                 f"({f(a['rho_null_ci'][0])}, {f(a['rho_null_ci'][1])}); real minus null {f(a['real_minus_null'])} "
                 f"({f(a['real_minus_null_ci'][0])}, {f(a['real_minus_null_ci'][1])}) | {ok['pos_a']} |")
    if "pos_b" in J:
        b = J["pos_b"]
        L.append(f"| 4b. Positive control, reversion only in high market volatility | volatility aware {f(b['rho_vol'])} "
                 f"({f(b['rho_vol_ci'][0])}, {f(b['rho_vol_ci'][1])}); shape only {f(b['rho_shape'])} "
                 f"({f(b['rho_shape_ci'][0])}, {f(b['rho_shape_ci'][1])}); difference {f(b['vol_minus_shape'])} "
                 f"({f(b['vol_minus_shape_ci'][0])}, {f(b['vol_minus_shape_ci'][1])}) | {ok['pos_b']} |")
    if "smoke" in J:
        m = J["smoke"]
        L.append(f"| 5. Smoke run (5% of training stocks, 3 epochs) | real: {m['real']['seconds']} s, peak "
                 f"{m['real']['peak_gb']} GB, {m['real']['free_gb_end']} GB free at the end; null: {m['sign_flip']['seconds']} s, "
                 f"peak {m['sign_flip']['peak_gb']} GB; one batch overfit: loss {m['real']['overfit']['first_loss']:.5f} to "
                 f"{m['real']['overfit']['last_loss']:.6f} ({m['real']['overfit']['ratio']:.1%}) | {ok['smoke']} |")
    L += ["", "## The CNN's power check (positive controls, synthetic)", ""]
    if "pos_a" in J:
        a = J["pos_a"]
        L.append(f"* **(a) OU with per window strength** (400 synthetic stocks on CRSP's 6,791 trading days, 252 day segments with "
                 f"OU share $\\pi \\sim U(0, 0.8)$ and $b \\sim U(0.80, 0.97)$; windows {a['real_counts']}): the CNN reaches a test rank "
                 f"correlation of {a['rho_real']:.3f} on real and {a['rho_null']:.3f} on the sign flip; real minus null "
                 f"{a['real_minus_null']:.3f} ({a['real_minus_null_ci'][0]:.3f} to {a['real_minus_null_ci'][1]:.3f}). "
                 + ("The null alone is clearly positive, as `DESIGN.md` expects: under a random walk the demeaned OU forecast "
                    "predictably loses when the last fit day is far from the window mean, so the measure of reversion is real minus null."
                    if a["null_alone_clearly_positive"] else "The null alone is not clearly positive."))
    if "pos_b" in J:
        b = J["pos_b"]
        L.append(f"* **(b) Reversion only when market volatility is high** (`simulate_market_regime`, 300 stocks, OU share 0.8 on "
                 f"stress days in every stock; windows {b['counts']}): volatility aware {b['rho_vol']:.3f}, shape only "
                 f"{b['rho_shape']:.3f}, difference {b['vol_minus_shape']:.3f} ({b['vol_minus_shape_ci'][0]:.3f} to "
                 f"{b['vol_minus_shape_ci'][1]:.3f}).")
    L += ["", "Intervals: 90%, bootstrap over test stocks (1,000 draws); synthetic splits use the CRSP rules (stocks 80/10/10 with "
          "seed 42, training to 2014, validation 2015 to 2018, test from 2019) on CRSP's trading day calendar."]
    (HERE / "PRECHECKS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    sys.exit(0 if allpass else 1)


if __name__ == "__main__":
    {"pytest": check_pytest, "shuffled": check_shuffled, "smoke": check_smoke, "pos_a": check_pos_a,
     "pos_b": check_pos_b, "write": write}[sys.argv[1]]()
