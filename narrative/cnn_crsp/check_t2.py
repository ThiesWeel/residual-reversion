"""Checks on the target 2 exploration (Thies, 1 December 2026): skip day 1, demean by date, attribution by lag.
Claude, 1 December 2026. Development data only (the exploration's folds).

  python narrative/cnn_crsp/check_t2.py fit ARCH VARIANT     retrain the row's 5 folds, real and null, saving the
                                                             per window predictions and the fold 0 models (private)
  python narrative/cnn_crsp/check_t2.py analyse ROW [ROW]    ROW = ARCH:VARIANT; writes aggregates to
                                                             results/narrative/cnn_crsp/v2/checks/
The exploration did not save fold models or predictions, so the two rows are retrained with the same folds, the same
early stopping stocks and the same seeds; the reproduced fold results are reported next to the exploration's.
Attribution: integrated gradients (32 steps, Riemann midpoint), baseline: a flat window (spread at its mean, no moves)
and, for the market channel, a ratio of 1; shape only: all zeros. Absolute attributions summed over channels, per lag
(lag 0 = the last fit day), averaged over the held out fold 0 windows (at most 4,000), shares of the total.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import explore_t2 as e  # noqa: E402
import cnn2lib as c2  # noqa: E402
import build2 as b2  # noqa: E402
import train2 as t2  # noqa: E402

OUT = c2.RES / "checks"
PRIV = e.PRIV / "checks"


def cfg_of(arch, variant):
    change = dict(e.VARIANTS[[v[0] for v in e.VARIANTS].index(variant)][2])
    return {**e.BASE, **change, "arch": arch}


def fit_one(W, tr, es, ev, cfg):
    """e.train_eval, keeping the model; returns predictions, epochs, the model and the evaluation inputs."""
    import torch
    y = W["y"]
    lo, hi = np.percentile(y[tr], [1, 99])
    sd = float(np.clip(y[tr], lo, hi).std())
    C = e.scalars_of(W, cfg["scalars"])
    Z = None
    if C is not None:
        rows = np.concatenate([tr, es, ev])
        Zall, _, _ = c2.standardize(C[rows], np.arange(len(tr)))
        Z = {"tr": Zall[:len(tr)], "es": Zall[len(tr):len(tr) + len(es)], "ev": Zall[len(tr) + len(es):]}
    take = lambda i, z: {"Wf": W["Wf"][i], "sig": W["sig_pre"][i].astype(np.float32),
                         "mvr": np.nan_to_num(W["mvr"][i], nan=1.0).astype(np.float32),
                         "y": (np.clip(y[i], lo, hi) / sd).astype(np.float32), "ctx": z}
    n_ctx = 0 if Z is None else 3
    c2.make_cnn = e.make_tcn if cfg["arch"] == "tcn" else e._MAKE_CNN
    try:
        model, hist, predict = t2.train_model(take(tr, Z and Z["tr"]), take(es, Z and Z["es"]), cfg["inputs"], n_ctx,
                                              verbose=False)
    finally:
        c2.make_cnn = e._MAKE_CNN
    d = take(ev, Z and Z["ev"])
    return predict(d), {"epochs_run": len(hist)}, model, d


def fit(arch, variant):
    t0 = time.time()
    import torch
    cfg = cfg_of(arch, variant)
    D = b2.load_inputs()
    Ws = {s: e.build(cfg, s, D, extra=True) for s in ("real", "sign_flip")}
    del D
    fold = e.folds_of(Ws)
    PRIV.mkdir(parents=True, exist_ok=True)
    rep = []
    for s, W in Ws.items():
        rows = []
        for k in range(e.KFOLD):
            dev = np.flatnonzero(W["dev"])
            fk = np.array([fold.get(int(x), -1) for x in W["sid"][dev]])
            ev = dev[fk == k]
            trall = dev[(fk != k) & (fk >= 0)]
            st = np.unique(W["sid"][trall])
            es_st = np.random.default_rng(1 + k).choice(st, max(1, len(st) // 10), replace=False)
            m = np.isin(W["sid"][trall], es_st)
            p, ep, model, d = fit_one(W, trall[~m], trall[m], ev, cfg)
            rows.append(pd.DataFrame({"fold": k, "sid": W["sid"][ev], "dscore": W["dscore"][ev], "pred": p,
                                      **{c: W[c][ev] for c in ("y", "y_skip1", "y_from1", "closure", "closure_skip1",
                                                               "closure_from1")}}))
            rep.append({"sample": s, "fold": k, "rho": e.rho(p, W["y"][ev]), **ep})
            if k == 0:
                torch.save({"state": model.state_dict(), "cfg": cfg}, PRIV / f"model_{arch}_{variant}_{s}_f0.pt")
                np.savez(PRIV / f"ig_inputs_{arch}_{variant}_{s}.npz", **{q: (v if v is not None else np.zeros(0))
                                                                         for q, v in d.items() if q != "y"})
            del model
            torch.cuda.empty_cache()
            print(f"  {arch} {variant} {s} fold {k}: rho {rep[-1]['rho']:.4f}", flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(PRIV / f"pred_{arch}_{variant}_{s}.parquet")
    st = json.loads(e.STATE.read_text(encoding="utf-8"))[arch][variant]
    out = {"row": f"{arch}:{variant}", "reproduced": rep, "exploration": [{"sample": s, "fold": f["fold"], "rho": f[f"{s}_cnn"]}
                                                                         for f in st["folds"] for s in ("real", "sign_flip")],
           "seconds": round(time.time() - t0)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"fit_{arch}_{variant}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"done in {out['seconds']} s", flush=True)


# ------------------------------------------------------------------ the analyses
def summ(x):
    return e.summ(np.asarray(x, float))


def per_fold(P: dict, pred_col: str, target_col: str, transform=None):
    """Rank correlation per fold for real and null, and real minus null."""
    out = {}
    for s, df in P.items():
        out[s] = [e.rho(g[pred_col], transform(g, target_col) if transform else g[target_col]) for _, g in df.groupby("fold")]
    out["real_minus_null"] = list(np.subtract(out["real"], out["sign_flip"]))
    return out


def date_groups(df):
    """Group key for demeaning by date: the first scored day; ISO week if the median day has fewer than 5 windows."""
    n = df.groupby("dscore").size().median()
    if n >= 5:
        return df["dscore"], "first scored day", float(n)
    d = pd.to_datetime(df["dscore"])
    key = d.dt.isocalendar().year.astype(str) + "-" + d.dt.isocalendar().week.astype(str)
    return key, "ISO week of the first scored day", float(df.groupby(key).size().median())


def demeaned(df, col):
    key, _, _ = date_groups(df)
    g = df.groupby(key)[col]
    keep = g.transform("size") >= 2
    v = df[col] - g.transform("mean")
    return np.where(keep, v, np.nan)


def rho_nan(a, b):
    m = np.isfinite(b)
    return e.rho(np.asarray(a)[m], np.asarray(b)[m])


def checks_12(rows):
    res = {}
    for row in rows:
        arch, variant = row.split(":")
        P = {s: pd.read_parquet(PRIV / f"pred_{arch}_{variant}_{s}.parquet") for s in ("real", "sign_flip")}
        r = {}
        for label, tcol, ccol in (("original", "y", "closure"), ("skip day 1, as asked (|Y_M| to days M+2..M+H)", "y_skip1", "closure_skip1"),
                                  ("from day M+1 (day 1 move left out)", "y_from1", "closure_from1")):
            r[label] = {"model": per_fold(P, "pred", tcol), "closure": per_fold(P, ccol, tcol)}
        dm = {}
        for who, pc in (("model", "pred"), ("closure", "closure")):
            dm[who] = {s: [rho_nan(g[pc].values, demeaned(g, "y")) for _, g in df.groupby("fold")] for s, df in P.items()}
            dm[who]["real_minus_null"] = list(np.subtract(dm[who]["real"], dm[who]["sign_flip"]))
        r["demeaned by date"] = dm
        _, how, med = date_groups(P["real"])
        res[row] = {"checks": {k: {w: {q: summ(v) for q, v in d.items()} for w, d in x.items()} for k, x in r.items()},
                    "date_grouping": how, "median_windows_per_group": med,
                    "folds": {k: {w: d for w, d in x.items()} for k, x in r.items()}}
        for k, x in r.items():
            d = np.subtract(x["model"]["real"], x["closure"]["real"])
            dn = np.subtract(x["model"]["sign_flip"], x["closure"]["sign_flip"])
            res[row]["checks"][k]["model_minus_closure"] = {"real": summ(d), "sign_flip": summ(dn)}
    return res


def ig_profile(arch, variant, s, n_max=4000, steps=32):
    import torch
    blob = torch.load(PRIV / f"model_{arch}_{variant}_{s}_f0.pt", weights_only=False)
    cfg = blob["cfg"]
    d = dict(np.load(PRIV / f"ig_inputs_{arch}_{variant}_{s}.npz"))
    n_ctx = 3 if cfg["scalars"] != "none" else 0
    model = (e.make_tcn if arch == "tcn" else e._MAKE_CNN)(c2.INPUTS[cfg["inputs"]], n_ctx)
    model.load_state_dict(blob["state"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    idx = np.random.default_rng(0).permutation(len(d["Wf"]))[:n_max]
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a[idx], dtype=np.float32)).to(dev)
    x = c2.channels(T(d["Wf"]), T(d["sig"]), T(d["mvr"]), cfg["inputs"]).detach()
    ctx = T(d["ctx"]) if n_ctx else None
    base = torch.zeros_like(x)
    if cfg["inputs"] == "vol":
        base[:, 2, :] = 1.0
    tot = torch.zeros_like(x)
    for a in (np.arange(steps) + 0.5) / steps:
        for i in range(0, len(x), 512):
            xi = (base[i:i + 512] + a * (x[i:i + 512] - base[i:i + 512])).requires_grad_(True)
            out = model(xi, ctx[i:i + 512] if ctx is not None else None).sum()
            g, = torch.autograd.grad(out, xi)
            tot[i:i + 512] += g / steps
    A = ((x - base) * tot).abs().detach().cpu().numpy()            # (n, C, L)
    by_lag = A.sum(1).mean(0)[::-1]                                 # lag 0 = last fit day
    by_ch = A.sum(2).mean(0)
    return by_lag / by_lag.sum(), by_ch / by_ch.sum(), cfg["inputs"]


def analyse(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    res = checks_12(rows)
    prof = {}
    for row in rows:
        arch, variant = row.split(":")
        for s in ("real", "sign_flip"):
            lag, ch, kind = ig_profile(arch, variant, s)
            prof[f"{row}:{s}"] = {"by_lag": lag.tolist(), "by_channel": ch.tolist(), "inputs": kind,
                                  "last1": float(lag[:1].sum()), "last5": float(lag[:5].sum()), "last20": float(lag[:20].sum())}
    keys = list(prof)
    L = min(len(prof[k]["by_lag"]) for k in keys)
    corr = {f"{a} vs {b}": float(np.corrcoef(prof[a]["by_lag"][:L], prof[b]["by_lag"][:L])[0, 1])
            for i, a in enumerate(keys) for b in keys[i + 1:]}
    out = {"rows": rows, "checks_12": res, "attribution": prof, "profile_correlations": corr,
           "method": "integrated gradients, 32 steps, flat window baseline (market ratio 1), fold 0 held out windows (at most 4,000)"}
    (OUT / "checks.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for row in rows:
        print(row)
        for k, x in res[row]["checks"].items():
            print("  ", k, {w: {q: round(v["mean"], 4) for q, v in d.items()} for w, d in x.items()})
    for k, v in prof.items():
        print(k, "last1 %.3f last5 %.3f last20 %.3f" % (v["last1"], v["last5"], v["last20"]), np.round(v["by_channel"], 3))
    print(json.dumps(corr, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3])
    else:
        analyse(sys.argv[2:])
