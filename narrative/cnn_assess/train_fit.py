"""Part 6 of the follow up (DESIGN.md): how well the judge fits its own training windows. 5 December 2026.

  python narrative/cnn_assess/train_fit.py synthetic
  python narrative/cnn_assess/train_fit.py crsp [--budget SECONDS]

Trains as R3's test period run (train on the training windows, stop on the validation windows) and keeps the
predictions on all three parts. Rank correlation with OU's error a per part, real minus null with 90% intervals from
1,000 draws of months (CRSP) or stocks (synthetic); OU's predicted closure as the reference; the validation loss of
every epoch. Writes results/narrative/cnn_assess/train_fit_<what>.csv and train_fit_<what>_val_loss.json
(aggregates only).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]
import run  # noqa: E402

PARTS, SAMPLES, B = ("train", "val", "test"), ("real", "sign_flip"), 1000


def rho(a, b):
    from scipy.stats import rankdata
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def fit_parts(W, arch, set_name, key):
    """Train on train, stop on val, predict train, val and test. Returns {part: pred} and the validation losses."""
    import torch
    idx = {q: np.flatnonzero(W["part"] == q) for q in PARTS}
    ev = np.concatenate([idx[q] for q in PARTS])
    p, ep = run.fit_eval(W, arch, set_name, idx["train"], idx["val"], ev, key)
    ck = run.PRIV / f"ckpt_{key}.pt"
    hist = [float(v) for v in torch.load(ck, map_location="cpu", weights_only=False)["hist"]]
    ck.unlink()
    out, k = {}, 0
    for q in PARTS:
        out[q] = p[k:k + len(idx[q])]
        k += len(idx[q])
    return out, idx, {**ep, "val_loss": hist}


def summarize(P, groups, label):
    """P[(name, sample, part)] = (pred, a). groups[(sample, part)] = group id per row for the bootstrap.
    Point rank correlations, and real minus null with 90% intervals from B draws of groups."""
    rng = np.random.default_rng(0)
    names = sorted({k[0] for k in P})
    rows = []
    for q in PARTS:
        g = {s: groups[(s, q)] for s in SAMPLES}
        ug = np.unique(np.concatenate([g["real"], g["sign_flip"]]))
        by = {s: {u: np.flatnonzero(g[s] == u) for u in ug} for s in SAMPLES}
        draws = {n: [] for n in names}
        for _ in range(B):
            d = rng.choice(ug, len(ug))
            ii = {s: np.concatenate([by[s][u] for u in d]) for s in SAMPLES}
            for n in names:
                r = [rho(P[(n, s, q)][0][ii[s]], P[(n, s, q)][1][ii[s]]) for s in SAMPLES]
                draws[n].append(r[0] - r[1])
        for n in names:
            r = {s: rho(*P[(n, s, q)]) for s in SAMPLES}
            lo, hi = np.percentile(draws[n], [5, 95])
            rows.append({"data": label, "model": n, "part": q, "n_real": len(P[(n, "real", q)][0]),
                         "n_null": len(P[(n, "sign_flip", q)][0]), "real_rho": r["real"], "null_rho": r["sign_flip"],
                         "real_minus_null": r["real"] - r["sign_flip"], "lo90": lo, "hi90": hi})
    return pd.DataFrame(rows)


def synthetic():
    import cnn2lib as c2
    import prechecks2 as p2
    import poscontrol as pc
    dates = np.load(c2.PRIVATE / "axes.npz")["dates"]
    U = p2.segments_panel(len(dates), 400)
    P, groups, losses = {}, {}, {}
    for s, panel in (("real", U), ("sign_flip", p2.flip(U))):
        R, part = pc.windows(panel, dates)
        W = {"a": R["a"], "part": part, "X": c2.channels(R["Wf"], R["sig"], R["mvr"], "vol").astype(np.float32)}
        for arch in ("cnn", "tcn"):
            pred, idx, ep = fit_parts(W, arch, "base", f"fit_{arch}_{s}")
            losses[f"{arch}_{s}"] = ep
            for q in PARTS:
                P[(f"{arch}_base", s, q)] = (pred[q], R["a"][idx[q]])
            print(f"  {arch} {s} done", flush=True)
        for q in PARTS:
            i = np.flatnonzero(part == q)
            P[("closure", s, q)] = (R["closure"][i], R["a"][i])
            groups[(s, q)] = R["sid"][i]
    return summarize(P, groups, "synthetic"), losses


def crsp():
    P, groups, losses, Wc = {}, {}, {}, {}
    for s in SAMPLES:
        Z = np.load(run.PRIV / f"win_{s}.npz", allow_pickle=True)
        Wc[s] = {"closure": Z["closure"], "part": Z["part"], "a": Z["a"],
                 "month": pd.to_datetime(Z["dscore"]).to_period("M").astype(str).to_numpy()}
    for arch in ("cnn", "tcn"):
        for set_name in ("base", "all"):
            for s in SAMPLES:
                key = f"fit_{arch}_{set_name}_{s}"
                f = run.PRIV / f"train_fit_{arch}_{set_name}_{s}.npz"
                if not f.exists():
                    run.check_budget(arch)
                    run.wait_for_memory()
                    W = run.load(s, run.SETS[set_name]["bch"])
                    t0 = time.time()
                    pred, idx, ep = fit_parts(W, arch, set_name, key)
                    np.savez(f, **{q: pred[q] for q in PARTS}, ep=json.dumps(ep))   # CRSP derived, private
                    del W
                    print(f"  {arch} {set_name} {s} done ({time.time() - t0:.0f} s)", flush=True)
                Z = np.load(f, allow_pickle=True)
                losses[f"{arch}_{set_name}_{s}"] = json.loads(str(Z["ep"]))
                for q in PARTS:
                    i = np.flatnonzero(Wc[s]["part"] == q)
                    P[(f"{arch}_{set_name}", s, q)] = (Z[q], Wc[s]["a"][i])
    for s in SAMPLES:
        for q in PARTS:
            i = np.flatnonzero(Wc[s]["part"] == q)
            P[("closure", s, q)] = (Wc[s]["closure"][i], Wc[s]["a"][i])
            groups[(s, q)] = Wc[s]["month"][i]
    return summarize(P, groups, "crsp"), losses


def main():
    what = sys.argv[1]
    if "--budget" in sys.argv:
        run.DEADLINE = time.time() + float(sys.argv[sys.argv.index("--budget") + 1])
    try:
        T, losses = synthetic() if what == "synthetic" else crsp()
    except run.Budget:
        print("BUDGET: stopped cleanly before the next training; run again to continue", flush=True)
        return
    run.RES.mkdir(parents=True, exist_ok=True)
    T.to_csv(run.RES / f"train_fit_{what}.csv", index=False)
    (run.RES / f"train_fit_{what}_val_loss.json").write_text(json.dumps(losses, indent=1))
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))
    print({k: (v["epochs_run"], v["best_epoch"]) for k, v in losses.items()})


if __name__ == "__main__":
    main()
