"""Part 5 of the follow up (DESIGN.md): a positive control for the judge, synthetic. 5 December 2026.

  python narrative/cnn_assess/poscontrol.py [share | half]      part 5c: another target in place of a

Precheck 4a's synthetic market (prechecks2.segments_panel, 400 stocks, per segment OU strength) and its sign flip;
the assessment windows (126 days every 20, jump filter, A&L screen) and target a = |y - closure|; the CNN and the
TCN with the base inputs, trained on the training windows and stopped on the validation windows; rank correlation
with a on the test windows, 90% intervals from 1,000 draws of test stocks.
Writes results/narrative/cnn_assess/poscontrol.json (aggregates; no CRSP data, only its trading day calendar).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]
import cnn2lib as c2  # noqa: E402
import prechecks2 as p2  # noqa: E402
import run  # noqa: E402

H, STEP = 10, 20
M = c2.N - H


def windows(U: np.ndarray, dates: np.ndarray) -> tuple:
    """prechecks_t2.windows with the A&L screen, plus OU's predicted closure and the target a."""
    T, Nst = U.shape
    sq = np.r_[0.0, np.cumsum((U ** 2).sum(1))]
    t = np.arange(19, T)
    mvol = np.full(T, np.nan)
    mvol[t] = np.sqrt((sq[t + 1] - sq[t - 19]) / (20 * Nst))
    sp = c2.stock_split(np.arange(Nst))
    st = np.arange(0, T - c2.N + 1, STEP)
    st = st[st >= c2.PRE]
    rows = {k: [] for k in ("sid", "Wf", "mvr", "sig", "y", "closure", "d1", "dscore", "dlast")}
    for j in range(Nst):
        x = U[:, j]
        w = c2.window_block(x, st, H)
        Y = np.cumsum(x)[st[:, None] + np.arange(c2.N)[None, :]]
        Y = Y - Y[:, :M].mean(1)[:, None]
        y = (np.abs(Y[:, M - 1]) - np.abs(Y[:, M:]).mean(1)) / w["sig_pre"]
        keep = w["ok"] & np.isfinite(y) & w["jump_ok"] & c2.screen(w["phi"], "al")
        gap = np.abs(Y[keep, M - 1]) / w["sig_pre"][keep]
        phi = w["phi"][keep]
        cx = c2.context_block(st, M, mvol, None, None, None)
        rows["sid"].append(np.full(keep.sum(), j))
        rows["Wf"].append(w["Wf"][keep])
        rows["mvr"].append(np.nan_to_num(cx["mvr"][keep], nan=1.0))
        rows["sig"].append(w["sig_pre"][keep].astype(np.float32))
        rows["y"].append(y[keep])
        rows["closure"].append(gap * (1 - np.mean(phi[:, None] ** np.arange(1, H + 1)[None, :], 1)))
        rows["d1"].append(dates[st[keep]])
        rows["dscore"].append(dates[st[keep] + M])
        rows["dlast"].append(dates[st[keep] + c2.N - 1])
    R = {k: np.concatenate(v) for k, v in rows.items()}
    R["a"] = np.abs(R["y"] - R["closure"])
    part = c2.part_of(np.array([sp[int(s)] for s in R["sid"]]), R["d1"], R["dscore"], R["dlast"])
    return R, part


def selection_gain(keep: dict, B: int = 1000, seed: int = 0, high_is_good: bool = False) -> dict:
    """Part 5b: OU's closure skill (rank correlation of closure with y) on the half of the test windows with the lowest
    predicted error, minus on all test windows; real minus null with 1,000 draws of test stocks."""
    from scipy.stats import rankdata

    def rho(a, b):
        return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])

    def gain(pred, c, y):
        best = pred >= np.median(pred) if high_is_good else pred <= np.median(pred)
        return rho(c[best], y[best]) - rho(c, y)

    out = {}
    rng = np.random.default_rng(seed)
    by = {s: {q: np.flatnonzero(keep[f"sid_{s}"] == q) for q in np.unique(keep[f"sid_{s}"])} for s in ("real", "sign_flip")}
    sids = np.unique(np.concatenate([keep["sid_real"], keep["sid_sign_flip"]]))
    draws = {k: [] for k in ("cnn", "tcn")}
    for _ in range(B):
        d = rng.choice(sids, len(sids))
        idx = {s: np.concatenate([by[s].get(q, np.zeros(0, int)) for q in d]) for s in ("real", "sign_flip")}
        for k in draws:
            g = [gain(keep[f"{k}_{s}"][i], keep[f"closure_{s}"][i], keep[f"y_{s}"][i]) for s, i in idx.items()]
            draws[k].append(g[0] - g[1])
    for k in draws:
        g = {s: gain(keep[f"{k}_{s}"], keep[f"closure_{s}"], keep[f"y_{s}"]) for s in ("real", "sign_flip")}
        out[k] = {"gain_real": g["real"], "gain_null": g["sign_flip"], "real_minus_null": g["real"] - g["sign_flip"],
                  "real_minus_null_ci90": p2.ci(np.array(draws[k]))}
    return out


def target_of(R: dict, name: str) -> np.ndarray:
    """Part 5c: a (OU's closure error), share (y / closure) or half (1 if y >= closure / 2)."""
    if name == "a":
        return R["a"]
    with np.errstate(divide="ignore", invalid="ignore"):
        if name == "share":
            return np.where(R["closure"] > 0, R["y"] / R["closure"], 0.0)
        return (R["y"] >= R["closure"] / 2).astype(float)


def main():
    tname = sys.argv[1] if len(sys.argv) > 1 else "a"
    assert tname in ("a", "share", "half"), tname
    suf = "" if tname == "a" else f"_{tname}"
    t0 = time.time()
    dates = np.load(c2.PRIVATE / "axes.npz")["dates"]
    U = p2.segments_panel(len(dates), 400)
    preds, out, keep = {}, {}, {}
    for name, panel in (("real", U), ("sign_flip", p2.flip(U))):
        R, part = windows(panel, dates)
        R["target"] = target_of(R, tname)
        W = {"a": R["target"], "X": c2.channels(R["Wf"], R["sig"], R["mvr"], "vol").astype(np.float32)}
        tr, es, ev = (np.flatnonzero(part == q) for q in ("train", "val", "test"))
        out[f"{name}_counts"] = {"train": int(len(tr)), "val": int(len(es)), "test": int(len(ev))}
        for arch in ("cnn", "tcn"):
            p, ep = run.fit_eval(W, arch, "base", tr, es, ev, f"pos_{arch}_{name}{suf}")
            (run.PRIV / f"ckpt_pos_{arch}_{name}{suf}.pt").unlink(missing_ok=True)
            preds[f"{arch}_{name}"] = (p, R["target"][ev], R["sid"][ev])
            keep[f"{arch}_{name}"] = p
            out[f"{arch}_{name}_epochs"] = ep
            print(f"  {arch} {name} done", flush=True)
        preds[f"closure_{name}"] = (R["closure"][ev], R["target"][ev], R["sid"][ev])
        keep.update({f"closure_{name}": R["closure"][ev], f"y_{name}": R["y"][ev], f"sid_{name}": R["sid"][ev]})
        out[f"{name}_mean_target_test"] = float(R["target"][ev].mean())
    point, draws = p2.boot_rho(preds)
    for k in ("cnn", "tcn", "closure"):
        d = draws[f"{k}_real"] - draws[f"{k}_sign_flip"]
        out[k] = {"rho_real": point[f"{k}_real"], "rho_null": point[f"{k}_sign_flip"],
                  "real_minus_null": point[f"{k}_real"] - point[f"{k}_sign_flip"], "real_minus_null_ci90": p2.ci(d)}
    out["has_power"] = bool(out["cnn"]["real_minus_null_ci90"][0] > 0)
    out["target"] = tname
    out["selection_gain"] = selection_gain(keep, high_is_good=tname != "a")                   # part 5b
    out["selection_gain_shows_power"] = bool(out["selection_gain"]["cnn"]["real_minus_null_ci90"][0] > 0)
    np.savez(run.PRIV / f"poscontrol_test_predictions{suf}.npz", **keep)    # synthetic
    out["seconds"] = round(time.time() - t0)
    run.RES.mkdir(parents=True, exist_ok=True)
    (run.RES / f"poscontrol{suf}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("cnn", "tcn", "closure", "has_power", "selection_gain",
                                          "selection_gain_shows_power")}, indent=1))


if __name__ == "__main__":
    main()
