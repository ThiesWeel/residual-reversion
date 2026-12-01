"""Target 2 (DESIGN.md, "Target 2"), step 1: positive controls 4a and 4b with the closure target. Claude, 1 Dec 2026.

  python narrative/cnn_crsp/prechecks_t2.py pos_a | pos_b | write
Synthetic only (no CRSP data). Writes results/narrative/cnn_crsp/v2/prechecks/t2_pos_a.json, t2_pos_b.json (aggregates)
and `write` appends the "Target 2" section to narrative/cnn_crsp/PRECHECKS.md; exit 0 if both pass, 1 otherwise.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import cnn2lib as c2  # noqa: E402
import prechecks2 as p2  # noqa: E402
import train2 as t2  # noqa: E402

H, STEP2 = 10, 20
M = c2.N - H
t2.PATIENCE = 3          # DESIGN.md, Target 2
t2.HUBER_D = 1.0         # on the target divided by its training sd
OUT = p2.OUT


def starts2(L: int) -> np.ndarray:
    s = np.arange(0, L - c2.N + 1, STEP2)
    return s[s >= c2.PRE]


def target2(Wfull: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """(n, N) raw spread windows -> closure over the H days after the last fit day, in sigma_pre units."""
    Y = Wfull - Wfull[:, :M].mean(1)[:, None]
    return (np.abs(Y[:, M - 1]) - np.abs(Y[:, M:]).mean(1)) / sig


def closure_baseline(Wf: np.ndarray, sig: np.ndarray, phi: np.ndarray) -> np.ndarray:
    gap = np.abs(Wf[:, M - 1] - Wf.mean(1)) / sig
    return gap * (1 - np.mean(phi[:, None] ** np.arange(1, H + 1)[None, :], 1))


def windows(U: np.ndarray, dates: np.ndarray):
    """As prechecks2.synthetic_windows, with windows every 20 days, H = 10 and target 2."""
    T, Nst = U.shape
    sq = np.r_[0.0, np.cumsum((U ** 2).sum(1))]
    t = np.arange(19, T)
    mvol = np.full(T, np.nan)
    mvol[t] = np.sqrt((sq[t + 1] - sq[t - 19]) / (20 * Nst))
    sp = c2.stock_split(np.arange(Nst))
    st = starts2(T)
    rows = {k: [] for k in ("sid", "Wf", "mvr", "sig", "y", "dscore", "dlast", "d1", "b1")}
    n_all = n_jump = 0
    for j in range(Nst):
        x = U[:, j]
        w = c2.window_block(x, st, H)
        Wfull = np.cumsum(x)[st[:, None] + np.arange(c2.N)[None, :]]
        y = target2(Wfull, w["sig_pre"])
        ok = w["ok"] & np.isfinite(y)
        keep = ok & w["jump_ok"] & c2.screen(w["phi"], "hl10")
        n_all += int(ok.sum())
        n_jump += int((ok & w["jump_ok"]).sum())
        cx = c2.context_block(st, M, mvol, None, None, None)
        rows["sid"].append(np.full(keep.sum(), j))
        rows["Wf"].append(w["Wf"][keep])
        rows["mvr"].append(np.nan_to_num(cx["mvr"][keep], nan=1.0))
        rows["sig"].append(w["sig_pre"][keep].astype(np.float32))
        rows["y"].append(y[keep])
        rows["b1"].append(closure_baseline(w["Wf"][keep].astype(float), w["sig_pre"][keep], w["phi"][keep]))
        rows["d1"].append(dates[st[keep]])
        rows["dscore"].append(dates[st[keep] + M])
        rows["dlast"].append(dates[st[keep] + c2.N - 1])
    R = {k: np.concatenate(v) for k, v in rows.items()}
    part = c2.part_of(np.array([sp[int(s)] for s in R["sid"]]), R["d1"], R["dscore"], R["dlast"])
    counts = {"windows": n_all, "pass_jump": n_jump, "pass_jump_and_screen": int(len(R["y"])),
              **{q: int((part == q).sum()) for q in ("train", "val", "test")}}
    return R, part, counts


def fit_predict(R, part, kind):
    tr = part == "train"
    lo, hi = np.percentile(R["y"][tr], [1, 99])
    sd = float(np.clip(R["y"][tr], lo, hi).std())
    take = lambda p, clip: {"Wf": R["Wf"][part == p], "sig": R["sig"][part == p], "mvr": R["mvr"][part == p],
                            "y": (np.clip(R["y"][part == p], lo, hi) / sd) if clip else R["y"][part == p], "ctx": None}
    model, hist, predict = t2.train_model(take("train", True), take("val", True), kind, 0, verbose=False)
    te = take("test", False)
    pred = predict(te)
    import torch
    del model
    torch.cuda.empty_cache()
    best = int(np.argmin([h["val_loss"] for h in hist])) + 1
    return pred, te["y"], R["sid"][part == "test"], {"epochs_run": len(hist), "best_epoch": best}


def pos_a(Nst=400):
    t0 = time.time()
    dates = np.load(c2.PRIVATE / "axes.npz")["dates"]
    U = p2.segments_panel(len(dates), Nst)
    out, preds = {}, {}
    for name, panel in (("real", U), ("sign_flip", p2.flip(U))):
        R, part, cnt = windows(panel, dates)
        p, y, sid, ep = fit_predict(R, part, "vol")
        preds[name] = (p, y, sid)
        te = part == "test"
        preds[f"b1_{name}"] = (R["b1"][te], R["y"][te], R["sid"][te])
        out[f"{name}_counts"], out[f"{name}_epochs"] = cnt, ep
        out[f"{name}_mean_y_test"], out[f"{name}_share_y_pos_test"] = float(y.mean()), float((y > 0).mean())
        del R
    point, draws = p2.boot_rho(preds)
    d = draws["real"] - draws["sign_flip"]
    db = draws["b1_real"] - draws["b1_sign_flip"]
    out.update({"rho_real": point["real"], "rho_real_ci": p2.ci(draws["real"]), "rho_null": point["sign_flip"],
                "rho_null_ci": p2.ci(draws["sign_flip"]), "real_minus_null": point["real"] - point["sign_flip"],
                "real_minus_null_ci": p2.ci(d),
                "closure_baseline_rho_real": point["b1_real"], "closure_baseline_rho_null": point["b1_sign_flip"],
                "closure_baseline_real_minus_null": point["b1_real"] - point["b1_sign_flip"],
                "closure_baseline_real_minus_null_ci": p2.ci(db), "seconds": round(time.time() - t0)})
    out["passes"] = bool(out["rho_real"] >= 0.10 and out["rho_real_ci"][0] > 0 and out["real_minus_null_ci"][0] > 0)
    p2.save("t2_pos_a", out)


def pos_b(Nst=300):
    t0 = time.time()
    from residual_reversion import synthetic
    dates = np.load(c2.PRIVATE / "axes.npz")["dates"]
    r = synthetic.simulate_market_regime(T=len(dates), N=Nst, n_industries=1, n_style=0, pi_stress=0.8, b=0.9,
                                         planted_share=1.0, seed=7)
    U = r.market.idio.values.astype(float)
    del r
    R, part, cnt = windows(U, dates)
    out, preds = {"counts": cnt}, {}
    for kind in ("vol", "shape"):
        p, y, sid, ep = fit_predict(R, part, kind)
        preds[kind] = (p, y, sid)
        out[f"{kind}_epochs"] = ep
    te = part == "test"
    preds["b1"] = (R["b1"][te], R["y"][te], R["sid"][te])
    point, draws = p2.boot_rho(preds)
    d = draws["vol"] - draws["shape"]
    out.update({"rho_vol": point["vol"], "rho_vol_ci": p2.ci(draws["vol"]), "rho_shape": point["shape"],
                "rho_shape_ci": p2.ci(draws["shape"]), "vol_minus_shape": point["vol"] - point["shape"],
                "vol_minus_shape_ci": p2.ci(d), "closure_baseline_rho": point["b1"],
                "mean_y_test": float(R["y"][te].mean()), "seconds": round(time.time() - t0)})
    out["passes"] = bool(out["vol_minus_shape_ci"][0] > 0)
    p2.save("t2_pos_b", out)


def write():
    J = {k: json.loads((OUT / f"t2_{k}.json").read_text(encoding="utf-8")) for k in ("pos_a", "pos_b")
         if (OUT / f"t2_{k}.json").exists()}
    a, b = J.get("pos_a"), J.get("pos_b")
    allpass = bool(a and b and a["passes"] and b["passes"])
    f = lambda x: f"{x:+.3f}"
    iv = lambda v: f"({f(v[0])} to {f(v[1])})"
    L = ["", "## Target 2", "",
         f"*Written by `prechecks_t2.py write` (Claude), {time.strftime('%d %B %Y %H:%M')}. Design: `DESIGN.md`, \"Target 2\" "
         "(closure over 10 days in $\\sigma_{\\text{pre}}$ units, windows every 20 days, half life under 10 days, Huber on the "
         "target scaled by its training sd, patience 3). Same synthetic setups and pass criteria as 4a and 4b above. Results: "
         "`results/narrative/cnn_crsp/v2/prechecks/t2_*.json`.*", "",
         f"**Overall: {'both pass; step 2 (CRSP training) may go ahead.' if allpass else 'NOT both pass; no CRSP training.'}**", "",
         "| Precheck | Result | Passes |", "|---|---|---|"]
    if a:
        L.append(f"| 4a. OU with per window strength (volatility aware) | real {f(a['rho_real'])} {iv(a['rho_real_ci'])}; sign flip "
                 f"{f(a['rho_null'])} {iv(a['rho_null_ci'])}; real minus null {f(a['real_minus_null'])} {iv(a['real_minus_null_ci'])} "
                 f"| {a['passes']} |")
    if b:
        L.append(f"| 4b. Reversion only in high market volatility | volatility aware {f(b['rho_vol'])} {iv(b['rho_vol_ci'])}; "
                 f"shape only {f(b['rho_shape'])} {iv(b['rho_shape_ci'])}; difference {f(b['vol_minus_shape'])} "
                 f"{iv(b['vol_minus_shape_ci'])} | {b['passes']} |")
    L.append("")
    if a:
        c = a["real_counts"]
        L.append(f"* **4a counts (real):** {c['windows']:,} windows, {c['pass_jump']:,} pass the jump filter, "
                 f"{c['pass_jump_and_screen']:,} also the screen; train {c['train']:,}, validation {c['val']:,}, test {c['test']:,}. "
                 f"Sign flip: {a['sign_flip_counts']['pass_jump_and_screen']:,} after filter and screen, test {a['sign_flip_counts']['test']:,}.")
        L.append(f"* **4a epochs:** real stopped after {a['real_epochs']['epochs_run']} (best {a['real_epochs']['best_epoch']}); "
                 f"sign flip after {a['sign_flip_epochs']['epochs_run']} (best {a['sign_flip_epochs']['best_epoch']}).")
        L.append(f"* **4a target on the test windows:** mean {a['real_mean_y_test']:.3f} real, {a['sign_flip_mean_y_test']:.3f} sign flip; "
                 f"share positive {a['real_share_y_pos_test']:.3f} and {a['sign_flip_share_y_pos_test']:.3f}.")
        L.append(f"* **4a, the closure baseline** (no training; reported, not a criterion): rank correlation {a['closure_baseline_rho_real']:.3f} "
                 f"real, {a['closure_baseline_rho_null']:.3f} sign flip; real minus null {f(a['closure_baseline_real_minus_null'])} "
                 f"{iv(a['closure_baseline_real_minus_null_ci'])}.")
    if b:
        c = b["counts"]
        L.append(f"* **4b counts:** {c['pass_jump_and_screen']:,} windows after filter and screen; train {c['train']:,}, validation "
                 f"{c['val']:,}, test {c['test']:,}. Epochs: volatility aware {b['vol_epochs']['epochs_run']} (best "
                 f"{b['vol_epochs']['best_epoch']}), shape only {b['shape_epochs']['epochs_run']} (best {b['shape_epochs']['best_epoch']}). "
                 f"Closure baseline: {b['closure_baseline_rho']:.3f}.")
    L += ["", "Intervals: 90%, bootstrap over test stocks (1,000 draws)."]
    with open(HERE / "PRECHECKS.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if allpass else 1)


if __name__ == "__main__":
    {"pos_a": pos_a, "pos_b": pos_b, "write": write}[sys.argv[1]]()
