"""The CNN on an out-of-sample target: split, the CNN and both baselines, per variant and sample (DESIGN.md).

Written by Claude. Every setting comes from the config (cnn_config.yaml; run 1: cnn_config_run1.yaml):
the split, your Phase3CNN (train_phase3_C.py, loaded unchanged through poc_lib), the training settings
(batch, Adam, cosine schedule, Huber loss, early stopping on the validation tickers), the target clip,
the seed, the baselines and the variants. Module defaults are run 1's.

  python narrative/cnn_oos/train.py [v1|v2|v3] [real|null] [--config FILE] [--name NAME]
Writes pred_<variant>_<sample>.parquet (test windows: targets and every model's prediction) to the run's
private folder and train_<variant>_<sample>.json (sizes, clip, history) to its results folder.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import poc_lib as pl  # noqa: E402

PRIVATE = HERE.parents[1] / "outputs" / "narrative" / "cnn_oos"
RES = HERE.parents[1] / "results" / "narrative" / "cnn_oos"
WINDOWS = PRIVATE                            # where windows_<sample>.npz are read from
CUTOFF = np.datetime64("2020-01-01")
BATCH, MAX_EPOCHS, PATIENCE, LR_INIT, LR_MIN, HUBER_D = 512, 30, 5, 1e-3, 1e-5, 0.02
FEATS = ["phi_clipped", "hit_rate", "zero_crossings", "trend_tstat_abs"]
CLIP_PCT, SEED, THREADS, DETERMINISTIC = (1, 99), 0, 2, False
VARIANTS = ["v1", "v2", "v3"]
MIN_FREE_GB = 2.0


def apply_config(cfg: dict):
    global CUTOFF, BATCH, MAX_EPOCHS, PATIENCE, LR_INIT, LR_MIN, HUBER_D, FEATS, CLIP_PCT, SEED, THREADS, DETERMINISTIC, VARIANTS
    fixed = {"ticker_split": "poc_seed42_80_10_10", "split_dates": "target_days", "architecture": "poc_phase3cnn",
             "loss": "huber", "optimizer": "adam", "schedule": "cosine", "early_stopping_on": "validation_tickers",
             "baseline1": "in_window_gain", "baseline2_models": ["linear_regression", "logistic_balanced"],
             "input_channels": ["zscore", "diff", "diff_squared"]}
    for k, v in fixed.items():
        if cfg[k] != v:
            raise ValueError(f"{k} = {cfg[k]} is not implemented (only {v})")
    CUTOFF = np.datetime64(cfg["cutoff"])
    BATCH, MAX_EPOCHS, PATIENCE = cfg["batch_size"], cfg["max_epochs"], cfg["patience"]
    LR_INIT, LR_MIN, HUBER_D = cfg["lr_init"], cfg["lr_min"], cfg["huber_delta"]
    FEATS = list(cfg["baseline2_features"])
    CLIP_PCT, SEED, THREADS = tuple(cfg["target_clip_percentiles"]), cfg["torch_seed"], cfg["cpu_threads"]
    DETERMINISTIC, VARIANTS = cfg["deterministic"], list(cfg["variants"])


def needed():
    return ["ticker", "kind", "d107", "d126", "v1_ok", "v1_mae", "v1_crps", "v1_inwin", "v2_pass", "v3_ok", "v3_mae",
            "v3_crps", "v3_inwin"] + FEATS


def free_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def load(sample: str) -> dict:
    """Everything except the inputs; the inputs are read per variant (memory guard)."""
    z = np.load(WINDOWS / f"windows_{sample}.npz", allow_pickle=True)
    return {k: z[k] for k in needed()}


def inputs(sample: str, rows: np.ndarray) -> np.ndarray:
    z = np.load(WINDOWS / f"windows_{sample}.npz", allow_pickle=True)
    X = z["X"]
    out = np.ascontiguousarray(X[rows], dtype=np.float32)
    del X
    return out


def variant_rows(D: dict, variant: str):
    """Which windows the variant uses, and its targets and Baseline 1."""
    if variant == "v3":
        ok = D["v3_ok"] & np.isfinite(D["v3_mae"]) & np.isfinite(D["v3_crps"])
        return ok, D["v3_mae"], D["v3_crps"], D["v3_inwin"]
    ok = D["v1_ok"] & np.isfinite(D["v1_mae"]) & np.isfinite(D["v1_crps"])
    if variant == "v2":
        ok &= D["v2_pass"]
    return ok, D["v1_mae"], D["v1_crps"], D["v1_inwin"]


def split(D: dict) -> np.ndarray:
    tr, va, te = pl.poc_split_sets()
    tk = D["ticker"]
    before = D["d126"].astype("datetime64[D]") < CUTOFF
    after = D["d107"].astype("datetime64[D]") >= CUTOFF
    out = np.full(len(tk), "unused", dtype=object)
    out[np.isin(tk, list(tr)) & before] = "train"
    out[np.isin(tk, list(va)) & before] = "val"
    out[np.isin(tk, list(te)) & after] = "test"
    return out


def channels(X: np.ndarray) -> np.ndarray:
    d = np.zeros_like(X)
    d[:, 1:] = np.diff(X, axis=1)
    return np.stack([X, d, d ** 2], axis=1)


def train_cnn(Xtr, ytr, Xva, yva, Xte, seed=None, max_epochs=None):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    seed = SEED if seed is None else seed
    max_epochs = MAX_EPOCHS if max_epochs is None else max_epochs
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if DETERMINISTIC:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = pl.train_defs()["Phase3CNN"]().to(dev)
    tl = DataLoader(TensorDataset(torch.from_numpy(channels(Xtr)), torch.from_numpy(ytr.astype(np.float32))),
                    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed))
    vx, vy = torch.from_numpy(channels(Xva)), torch.from_numpy(yva.astype(np.float32))
    crit = nn.HuberLoss(delta=HUBER_D)
    opt = torch.optim.Adam(model.parameters(), lr=LR_INIT)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=LR_MIN)

    def predict(X):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 4096):
                out.append(model(X[i:i + 4096].to(dev)).cpu().numpy())
        return np.concatenate(out)

    best, best_state, no_imp, hist = np.inf, None, 0, []
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, n = 0.0, 0
        for xb, yb in tl:
            xb, yb = xb.to(dev), yb.to(dev)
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
    return predict(torch.from_numpy(channels(Xte))), hist


def run(variant: str, sample: str, private: Path = PRIVATE, res: Path = RES, train_frac=None, max_epochs=None, write=True,
        frac_seed=0):
    """One variant and sample. train_frac (and max_epochs) give the notebook's quick retrain: a share of the
    training tickers (drawn with frac_seed), the same validation and test windows."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    t0 = time.time()
    D = load(sample)
    ok, y, y2, b1 = variant_rows(D, variant)
    sp = split(D)
    if train_frac is not None:
        tickers = np.unique(D["ticker"][sp == "train"])
        keep = np.random.default_rng(frac_seed).choice(tickers, max(1, int(round(train_frac * len(tickers)))), replace=False)
        sp = np.where((sp == "train") & ~np.isin(D["ticker"], keep), "unused", sp)
    idx = {s: np.flatnonzero(ok & (sp == s)) for s in ("train", "val", "test")}
    lo, hi = np.percentile(y[idx["train"]], list(CLIP_PCT))
    clip = lambda v: np.clip(v, lo, hi)
    print(f"{variant} {sample}: train {len(idx['train']):,}, val {len(idx['val']):,}, test {len(idx['test']):,}; "
          f"clip [{lo:.3f}, {hi:.3f}]", flush=True)
    cnn, hist = train_cnn(inputs(sample, idx["train"]), clip(y[idx["train"]]), inputs(sample, idx["val"]),
                          clip(y[idx["val"]]), inputs(sample, idx["test"]), max_epochs=max_epochs)
    F = np.nan_to_num(np.column_stack([D[f] for f in FEATS]).astype(float))
    tr, te = idx["train"], idx["test"]
    lin = LinearRegression().fit(F[tr], y[tr])
    log = LogisticRegression(max_iter=1000, class_weight="balanced").fit(F[tr], (y[tr] > 0).astype(int))
    pred = pd.DataFrame({"ticker": D["ticker"][te], "kind": D["kind"][te], "d107": D["d107"][te], "target": y[te],
                         "target_crps": y2[te], "cnn": cnn, "baseline1": b1[te], "baseline2_linear": lin.predict(F[te]),
                         "baseline2_logistic": log.predict_proba(F[te])[:, 1], "variant": variant, "sample": sample})
    info = {"variant": variant, "sample": sample, "train": len(tr), "val": len(idx["val"]), "test": len(te),
            "eligible": int(ok.sum()), "windows": int(len(ok)), "clip": [float(lo), float(hi)], "history": hist,
            "seconds": round(time.time() - t0)}
    if write:
        private.mkdir(parents=True, exist_ok=True)
        res.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(private / f"pred_{variant}_{sample}.parquet")
        (res / f"train_{variant}_{sample}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return pred, info


def note_pause(variant, sample, gb):
    f = HERE.parent / "OVERNIGHT.md"
    with open(f, "a", encoding="utf-8") as h:
        h.write(chr(10) + f"* CNN paused before {variant} {sample}: only {gb:.1f} GB free (guard: {MIN_FREE_GB} GB). "
                "Resume after the HMM run ends." + chr(10))


if __name__ == "__main__":
    import argparse
    import gc
    import cnn_cfg
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", nargs="?", default="")
    ap.add_argument("sample", nargs="?", default="")
    ap.add_argument("--config", default=str(cnn_cfg.BASE))
    ap.add_argument("--name", default="")
    ap.add_argument("--windows-from", default="", help="read windows from this run's private folder (default: its own)")
    a = ap.parse_args()
    cfg, _ = cnn_cfg.load(a.config)
    cnn_cfg.check_locked(cfg)
    apply_config(cfg)
    name, priv, res = cnn_cfg.paths(a.config)
    if a.name:
        priv, res = PRIVATE / a.name, RES / a.name
    WINDOWS = PRIVATE / a.windows_from if a.windows_from else priv
    order = [(v, s) for v in VARIANTS for s in ("real", "null")]
    order = [o for o in order if (not a.variant or o[0] == a.variant) and (not a.sample or o[1] == a.sample)]
    for v, s in order:
        if (priv / f"pred_{v}_{s}.parquet").exists():
            print(f"{v} {s} done before", flush=True)
            continue
        gb = free_gb()
        if gb < MIN_FREE_GB:
            note_pause(v, s, gb)
            print(f"paused: {gb:.1f} GB free", flush=True)
            sys.exit(3)
        run(v, s, priv, res)
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
