"""Train the CNN and the baselines of the second design (DESIGN.md) for one run and sample. Claude, 1 Dec 2026.

  python narrative/cnn_crsp/train2.py RUN SAMPLE [--frac F] [--epochs E] [--shuffle] [--tag T]
RUN: r1 (H 5, volatility aware; primary), r2 (H 5, shape only), r3 (H 5, without market), r4 (H 5, plus context),
r5 (H 10, volatility aware). SAMPLE: real | sign_flip.
Trains on the training windows passing the jump filter and the primary screen (half life under 10 days), stops
early on the validation windows (same filters), predicts every test window passing the jump filter and the A&L
screen (a superset; the primary's are flagged). Writes outputs/narrative/cnn_crsp/v2/pred_<RUN>_<SAMPLE><TAG>.parquet
(private) and results/narrative/cnn_crsp/v2/train_<RUN>_<SAMPLE><TAG>.json (counts, clip, history; aggregates).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cnn2lib as c2  # noqa: E402

RUNS = {"r1": dict(H=5, inputs="vol", ctx=False), "r2": dict(H=5, inputs="shape", ctx=False),
        "r3": dict(H=5, inputs="nomkt", ctx=False), "r4": dict(H=5, inputs="vol", ctx=True),
        "r5": dict(H=10, inputs="vol", ctx=False)}
BATCH, MAX_EPOCHS, PATIENCE, LR_INIT, LR_MIN, HUBER_D = 512, 30, 5, 1e-3, 1e-5, 0.02
CLIP_PCT, SEED, THREADS, MIN_FREE_GB = (1, 99), 0, 2, 2.0


def free_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def peak_gb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2 ** 30


def train_model(tr: dict, va: dict, kind: str, n_ctx: int, epochs: int = MAX_EPOCHS, seed: int = SEED, verbose=True):
    """tr / va: dicts of numpy arrays Wf (n, M), sig (n,), mvr (n, M), y (n,), ctx (n, k) or None.
    Returns the best model (by validation loss), the history and a predict function."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = c2.make_cnn(c2.INPUTS[kind], n_ctx).to(dev)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    tW, ts, tm, ty = T(tr["Wf"]), T(tr["sig"]), T(tr["mvr"]), T(tr["y"])
    tc = T(tr["ctx"]) if n_ctx else None
    crit = nn.HuberLoss(delta=HUBER_D)
    opt = torch.optim.Adam(model.parameters(), lr=LR_INIT)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=LR_MIN)
    gen = torch.Generator().manual_seed(seed)

    def fwd(W, s, m, c):
        x = c2.channels(W.to(dev), s.to(dev), m.to(dev), kind)
        return model(x, c.to(dev) if c is not None else None)

    def predict(d: dict) -> np.ndarray:
        model.eval()
        W, s, m = T(d["Wf"]), T(d["sig"]), T(d["mvr"])
        c = T(d["ctx"]) if n_ctx else None
        out = []
        with torch.no_grad():
            for i in range(0, len(W), 4096):
                out.append(fwd(W[i:i + 4096], s[i:i + 4096], m[i:i + 4096], c[i:i + 4096] if c is not None else None).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    best, best_state, no_imp, hist = np.inf, None, 0, []
    vy = torch.from_numpy(va["y"].astype(np.float32))
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(ty), generator=gen)
        tl, n = 0.0, 0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:
                continue
            loss = crit(fwd(tW[b], ts[b], tm[b], tc[b] if tc is not None else None), ty[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += float(loss.item()) * len(b)
            n += len(b)
        sched.step()
        vl = float(crit(torch.from_numpy(predict(va)), vy).item())
        hist.append({"epoch": ep, "train_loss": tl / max(n, 1), "val_loss": vl, "seconds": round(time.time() - t0, 1)})
        if verbose:
            print(f"  ep{ep:2d} train {tl / max(n, 1):.6f} val {vl:.6f} ({time.time() - t0:.0f}s)", flush=True)
        if vl < best:
            best, no_imp = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, hist, predict


def overfit_check(tr: dict, kind: str, n: int = 256, steps: int = 500) -> dict:
    """Can the model drive the Huber loss on one fixed batch of n windows below 10% of its start?"""
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = c2.make_cnn(c2.INPUTS[kind], 0).to(dev)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a[:n], dtype=np.float32)).to(dev)
    x = c2.channels(T(tr["Wf"]), T(tr["sig"]), T(tr["mvr"]), kind)
    y = T(tr["y"])
    crit, opt = nn.HuberLoss(delta=HUBER_D), torch.optim.Adam(model.parameters(), lr=LR_INIT)
    model.train()
    first = None
    for _ in range(steps):
        loss = crit(model(x), y)
        first = float(loss.item()) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        last = float(crit(model(x), y).item())
    return {"first_loss": first, "last_loss": last, "ratio": last / first, "passes": last < 0.1 * first}


def load_set(sample: str, H: int):
    meta = dict(np.load(c2.PRIVATE / f"meta_{sample}_H{H}.npz", allow_pickle=True))
    Wf = np.load(c2.PRIVATE / f"Wf_{sample}_H{H}.npy", mmap_mode="r")
    mvr = np.load(c2.PRIVATE / f"mvr_{sample}_H{H}.npy", mmap_mode="r")
    return meta, Wf, mvr


def rows_of(meta, part: str, scr: str) -> np.ndarray:
    return np.flatnonzero((meta["part"] == part) & meta["ok"] & meta["jump_ok"] & meta[scr] & (meta["row"] >= 0))


def arrays(meta, Wf, mvr, idx, y_clip=None, ctx=None) -> dict:
    r = meta["row"][idx]
    order = np.argsort(r)                                 # read the memory map in file order, then restore
    W, M = np.empty((len(r), Wf.shape[1]), np.float32), np.empty((len(r), mvr.shape[1]), np.float32)
    W[order], M[order] = Wf[r[order]], mvr[r[order]]
    y = meta["y"][idx].astype(np.float32)
    return {"Wf": W, "sig": meta["sig_pre"][idx].astype(np.float32), "mvr": np.nan_to_num(M, nan=1.0),
            "y": np.clip(y, *y_clip) if y_clip is not None else y, "ctx": ctx}


def run(name: str, sample: str, frac: float = 1.0, epochs: int = MAX_EPOCHS, shuffle: bool = False, tag: str = "",
        overfit: bool = False) -> dict:
    from scipy.stats import spearmanr
    from sklearn.linear_model import LinearRegression, LogisticRegression
    t0 = time.time()
    cfg = RUNS[name]
    meta, Wf, mvr = load_set(sample, cfg["H"])
    idx = {"train": rows_of(meta, "train", "hl10"), "val": rows_of(meta, "val", "hl10"), "test": rows_of(meta, "test", "al")}
    if frac < 1:
        st = np.unique(meta["sid"][idx["train"]])
        keep = np.random.default_rng(1).choice(st, max(1, int(round(frac * len(st)))), replace=False)
        idx["train"] = idx["train"][np.isin(meta["sid"][idx["train"]], keep)]
    y = meta["y"]
    lo, hi = np.percentile(y[idx["train"]], list(CLIP_PCT))
    ctx = {}
    miss = None
    if cfg["ctx"]:
        allr = np.concatenate([idx["train"], idx["val"], idx["test"]])
        C = np.column_stack([meta[k][allr] for k in c2.CTX]).astype(float)
        miss = float((~np.isfinite(C)).any(1).mean())
        Z, mu, sd = c2.standardize(C, np.arange(len(idx["train"])))
        a, b = len(idx["train"]), len(idx["train"]) + len(idx["val"])
        ctx = {"train": Z[:a], "val": Z[a:b], "test": Z[b:]}
    tr = arrays(meta, Wf, mvr, idx["train"], (lo, hi), ctx.get("train"))
    va = arrays(meta, Wf, mvr, idx["val"], (lo, hi), ctx.get("val"))
    if shuffle:
        rng = np.random.default_rng(2)
        tr["y"], va["y"] = rng.permutation(tr["y"]), rng.permutation(va["y"])
    counts = {p: {"windows": int(len(i)), "stocks": int(len(np.unique(meta["sid"][i])))} for p, i in idx.items()}
    counts["test_hl10"] = {"windows": int(meta["hl10"][idx["test"]].sum()),
                           "stocks": int(len(np.unique(meta["sid"][idx["test"]][meta["hl10"][idx["test"]]])))}
    print(f"{name} {sample}{tag}: {counts}; clip [{lo:.3f}, {hi:.3f}]", flush=True)
    ov = overfit_check(tr, cfg["inputs"]) if overfit else None
    model, hist, predict = train_model(tr, va, cfg["inputs"], 3 if cfg["ctx"] else 0, epochs=epochs)
    val_pred = predict(va)
    val_rho = float(spearmanr(val_pred, va["y"])[0]) if len(va["y"]) > 2 else np.nan
    del tr["Wf"], tr["mvr"]
    te = arrays(meta, Wf, mvr, idx["test"], None, ctx.get("test"))
    cnn = predict(te)
    F = np.nan_to_num(np.column_stack([meta[f] for f in c2.FEATS]).astype(float))
    trr, ter = idx["train"], idx["test"]
    ytr = np.clip(y[trr], lo, hi)
    lin = LinearRegression().fit(F[trr], ytr)
    log = LogisticRegression(max_iter=1000, class_weight="balanced").fit(F[trr], (y[trr] > 0).astype(int))
    pred = pd.DataFrame({"sid": meta["sid"][ter], "dscore": meta["dscore"][ter], "target": y[ter], "cnn": cnn,
                         "baseline1": meta["b1"][ter], "baseline2_linear": lin.predict(F[ter]),
                         "baseline2_logistic": log.predict_proba(F[ter])[:, 1], "tabs": meta["tabs"][ter],
                         "drift_sd": meta["drift_sd"][ter], "hl10": meta["hl10"][ter], "al": meta["al"][ter],
                         "run": name, "sample": sample})
    info = {"run": name, "sample": sample, "tag": tag, **cfg, "frac": frac, "epochs_max": epochs, "shuffle": shuffle,
            "counts": counts, "clip": [float(lo), float(hi)], "history": hist, "val_spearman": val_rho,
            "ctx_missing_share": miss, "seconds": round(time.time() - t0), "peak_gb": round(peak_gb(), 2),
            "free_gb_end": round(free_gb(), 2), "overfit": ov}
    c2.RES.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(c2.PRIVATE / f"pred_{name}_{sample}{tag}.parquet")
    (c2.RES / f"train_{name}_{sample}{tag}.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s; val rho {val_rho:.4f}; peak {info['peak_gb']} GB", flush=True)
    import torch
    del model
    torch.cuda.empty_cache()
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=list(RUNS))
    ap.add_argument("sample", choices=["real", "sign_flip"])
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if (c2.PRIVATE / f"pred_{a.run}_{a.sample}{a.tag}.parquet").exists():
        print("done before")
        sys.exit(0)
    if free_gb() < MIN_FREE_GB:
        print(f"paused: {free_gb():.1f} GB free", flush=True)
        sys.exit(3)
    run(a.run, a.sample, a.frac, a.epochs, a.shuffle, a.tag, a.overfit)
