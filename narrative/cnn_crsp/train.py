"""Train the CNN and the baselines on residual spreads, per source, variant and sample (DESIGN.md). Claude, 30 Nov 2026.

The training loop is cnn_oos/train.train_cnn's (same settings, seed, early stopping), with one memory change:
the channels (z, dz, dz^2) are computed per batch on the GPU instead of for the whole array (same values).

  python narrative/cnn_crsp/train.py SOURCE VARIANT SAMPLE
Writes outputs/narrative/cnn_crsp/<SOURCE>/pred_<VARIANT>_<SAMPLE>.parquet (test windows: target, predictions,
trend measures; private) and results/narrative/cnn_crsp/<SOURCE>/train_<VARIANT>_<SAMPLE>.json (counts, clip, history).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cnnlib as cl  # noqa: E402
import poc_lib as pl  # noqa: E402

BATCH, MAX_EPOCHS, PATIENCE, LR_INIT, LR_MIN, HUBER_D = 512, 30, 5, 1e-3, 1e-5, 0.02
CLIP_PCT, SEED, THREADS, MIN_FREE_GB = (1, 99), 0, 2, 2.0


def free_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def channels_t(x):
    import torch
    d = torch.zeros_like(x)
    d[:, 1:] = x[:, 1:] - x[:, :-1]
    return torch.stack([x, d, d * d], dim=1)


def train_cnn(Xtr, ytr, Xva, yva, Xte):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = pl.train_defs()["Phase3CNN"]().to(dev)
    tl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))),
                    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    vx, vy = torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32))
    crit = nn.HuberLoss(delta=HUBER_D)
    opt = torch.optim.Adam(model.parameters(), lr=LR_INIT)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=LR_MIN)

    def predict(X):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 4096):
                out.append(model(channels_t(X[i:i + 4096].to(dev))).cpu().numpy())
        return np.concatenate(out)

    best, best_state, no_imp, hist = np.inf, None, 0, []
    for ep in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        tr_loss, n = 0.0, 0
        for xb, yb in tl:
            xb, yb = channels_t(xb.to(dev)), yb.to(dev)
            loss = crit(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(yb)
            n += len(yb)
        sched.step()
        pv = predict(vx)
        vl = float(crit(torch.from_numpy(pv), vy).item())
        hist.append({"epoch": ep, "train_loss": tr_loss / max(n, 1), "val_loss": vl, "seconds": round(time.time() - t0, 1)})
        print(f"  ep{ep:2d} val_loss={vl:.6f} ({time.time() - t0:.0f}s)", flush=True)
        if vl < best:
            best, no_imp = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break
    model.load_state_dict(best_state)
    out = predict(torch.from_numpy(Xte))
    del model, opt, tl
    torch.cuda.empty_cache()
    return out, hist


def run(source: str, variant: str, sample: str):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    t0 = time.time()
    d = cl.PRIVATE / source
    D = dict(np.load(d / f"meta_{sample}.npz"))
    ok = D[f"{variant}_ok"] & np.isfinite(D[f"{variant}_mae"])
    y, b1 = D[f"{variant}_mae"], D[f"{variant}_inwin"]
    sp = cl.split_of(D["sid"], D["d107"], D["d126"])
    idx = {s: np.flatnonzero(ok & (sp == s)) for s in ("train", "val", "test")}
    lo, hi = np.percentile(y[idx["train"]], list(CLIP_PCT))
    clip = lambda v: np.clip(v, lo, hi)
    Xm = np.load(d / f"X_{sample}.npy", mmap_mode="r")
    take = lambda rows: np.ascontiguousarray(Xm[rows], dtype=np.float32)
    counts = {s: {"windows": len(i), "stocks": int(len(np.unique(D["sid"][i])))} for s, i in idx.items()}
    print(f"{source} {variant} {sample}: {counts}; clip [{lo:.3f}, {hi:.3f}]", flush=True)
    cnn, hist = train_cnn(take(idx["train"]), clip(y[idx["train"]]), take(idx["val"]), clip(y[idx["val"]]), take(idx["test"]))
    del Xm
    F = np.nan_to_num(np.column_stack([D[f] for f in cl.FEATS]).astype(float))
    tr, te = idx["train"], idx["test"]
    lin = LinearRegression().fit(F[tr], y[tr])
    log = LogisticRegression(max_iter=1000, class_weight="balanced").fit(F[tr], (y[tr] > 0).astype(int))
    pred = pd.DataFrame({"sid": D["sid"][te], "d107": D["d107"][te], "target": y[te], "cnn": cnn, "baseline1": b1[te],
                         "baseline2_linear": lin.predict(F[te]), "baseline2_logistic": log.predict_proba(F[te])[:, 1],
                         "trend_tstat_abs": D["trend_tstat_abs"][te], "drift_sd": D["drift_sd"][te],
                         "variant": variant, "sample": sample})
    info = {"source": source, "variant": variant, "sample": sample, "counts": counts, "eligible": int(ok.sum()),
            "windows": int(len(ok)), "clip": [float(lo), float(hi)], "history": hist, "seconds": round(time.time() - t0)}
    (cl.RES / source).mkdir(parents=True, exist_ok=True)
    pred.to_parquet(d / f"pred_{variant}_{sample}.parquet")
    (cl.RES / source / f"train_{variant}_{sample}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    source, variant, sample = sys.argv[1:4]
    if (cl.PRIVATE / source / f"pred_{variant}_{sample}.parquet").exists():
        print("done before")
        sys.exit(0)
    gb = free_gb()
    if gb < MIN_FREE_GB:
        print(f"paused: {gb:.1f} GB free", flush=True)
        sys.exit(3)
    run(source, variant, sample)
