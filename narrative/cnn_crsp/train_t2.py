"""Target 2 (DESIGN.md, "Target 2"), step 2: train the volatility aware CNN on CRSP for one sample. Claude, 1 Dec 2026.

  python narrative/cnn_crsp/train_t2.py SAMPLE        SAMPLE: real | sign_flip
Training and validation windows: jump filter and half life screen (all stored windows). Target clipped to the
training 1st to 99th percentiles and divided by the clipped training sd; Huber delta 1; patience 3; at most 30 epochs.
Baseline 2: linear regression of the clipped target on the four window features, fitted on the training windows.
Writes outputs/narrative/cnn_crsp/v2/t2_pred_<SAMPLE>.parquet (private, per window) and
results/narrative/cnn_crsp/v2/t2_train_<SAMPLE>.json (counts, clip, history, stopping epoch; aggregates).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import cnn2lib as c2  # noqa: E402
import prechecks_t2 as pt  # noqa: E402  (sets train2.PATIENCE = 3, train2.HUBER_D = 1)
import train2 as t2  # noqa: E402


def run(sample: str):
    from sklearn.linear_model import LinearRegression
    from scipy.stats import spearmanr
    t0 = time.time()
    meta = dict(np.load(c2.PRIVATE / f"t2_meta_{sample}.npz", allow_pickle=True))
    Wf = np.load(c2.PRIVATE / f"t2_Wf_{sample}.npy", mmap_mode="r")
    mvr = np.load(c2.PRIVATE / f"t2_mvr_{sample}.npy", mmap_mode="r")
    idx = {p: np.flatnonzero(meta["part"] == p) for p in ("train", "val", "test")}
    y = meta["y"]
    lo, hi = np.percentile(y[idx["train"]], [1, 99])
    sd = float(np.clip(y[idx["train"]], lo, hi).std())

    def take(p, scale):
        i = idx[p]
        yy = np.clip(y[i], lo, hi) / sd if scale else y[i]
        return {"Wf": np.asarray(Wf[i], np.float32), "sig": meta["sig_pre"][i].astype(np.float32),
                "mvr": np.nan_to_num(np.asarray(mvr[i], np.float32), nan=1.0), "y": yy.astype(np.float32), "ctx": None}

    counts = {p: {"windows": int(len(i)), "stocks": int(len(np.unique(meta["sid"][i])))} for p, i in idx.items()}
    c = meta["counts"]
    counts["all"] = {"windows": int(c[0]), "pass_jump": int(c[1]), "pass_jump_and_screen": int(c[2]),
                     "stocks": int(len(np.unique(meta["sid"])))}
    print(f"t2 {sample}: {counts}; clip [{lo:.3f}, {hi:.3f}], sd {sd:.3f}", flush=True)
    tr, va = take("train", True), take("val", True)
    model, hist, predict = t2.train_model(tr, va, "vol", 0)
    del tr
    te = take("test", False)
    cnn = predict(te)
    F = np.nan_to_num(np.column_stack([meta[f] for f in c2.FEATS]).astype(float))
    lin = LinearRegression().fit(F[idx["train"]], np.clip(y[idx["train"]], lo, hi))
    ter = idx["test"]
    pred = pd.DataFrame({"sid": meta["sid"][ter], "dscore": meta["dscore"][ter], "target": y[ter], "cnn": cnn,
                         "closure": meta["closure"][ter], "baseline2_linear": lin.predict(F[ter]), "tabs": meta["tabs"][ter],
                         "drift_sd": meta["drift_sd"][ter], "sample": sample})
    best = int(np.argmin([h["val_loss"] for h in hist])) + 1
    info = {"sample": sample, "counts": counts, "clip": [float(lo), float(hi)], "train_sd": sd, "history": hist,
            "epochs_run": len(hist), "best_epoch": best, "patience": t2.PATIENCE, "huber_delta": t2.HUBER_D,
            "val_spearman": float(spearmanr(predict(va), va["y"])[0]), "seconds": round(time.time() - t0),
            "peak_gb": round(t2.peak_gb(), 2), "free_gb_end": round(t2.free_gb(), 2),
            "baseline2_coef": dict(zip(c2.FEATS, map(float, lin.coef_)))}
    pred.to_parquet(c2.PRIVATE / f"t2_pred_{sample}.parquet")
    c2.RES.mkdir(parents=True, exist_ok=True)
    (c2.RES / f"t2_train_{sample}.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    print(f"done in {info['seconds']}s; epochs {len(hist)} (best {best}); val rho {info['val_spearman']:.4f}; "
          f"peak {info['peak_gb']} GB", flush=True)


if __name__ == "__main__":
    s = sys.argv[1]
    if (c2.PRIVATE / f"t2_pred_{s}.parquet").exists():
        print("done before")
        sys.exit(0)
    if t2.free_gb() < t2.MIN_FREE_GB:
        print(f"paused: {t2.free_gb():.1f} GB free", flush=True)
        sys.exit(3)
    run(s)
