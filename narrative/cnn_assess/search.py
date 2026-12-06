"""The search for a judge that works (SEARCH.md). 5 December 2026.

  python narrative/cnn_assess/search.py TRY_NAME          one logged try (TRIES below), 5 fold CV on the search set
  python narrative/cnn_assess/search.py inside            look inside the trained CNN (try 0)
  python narrative/cnn_assess/search.py confirm TRY_NAME  train on all search windows, score once on the holdout

Writes results/narrative/cnn_assess/search/<TRY>.json (per fold rank correlations and intervals; aggregates only).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import run  # noqa: E402
from power import rho  # noqa: E402

OUT = run.RES / "search"

# name: arch, input set, target, window filter, seeds
TRIES = {
    "t1_res_bet": dict(arch="cnn", set="base", target="a_res", filter="none", seeds=[0]),
    "t2_scaled": dict(arch="cnn", set="base", target="a_scaled", filter="none", seeds=[0]),
    "t3_res_known": dict(arch="cnn", set="base", target="a_res_known", filter="none", seeds=[0]),
    "t4_gru": dict(arch="gru", set="base", target="a", filter="none", seeds=[0]),
    "t5_transformer": dict(arch="transformer", set="base", target="a", filter="none", seeds=[0]),
    "t6_bigbet": dict(arch="cnn", set="base", target="a", filter="bigbet", seeds=[0]),
    "t7_all_5seeds": dict(arch="cnn", set="all", target="a", filter="none", seeds=[0, 1, 2, 3, 4]),
    "t8_noscreen": dict(arch="cnn", set="base", target="a", filter="none", seeds=[0], data="none_cache"),
    "t9_rankloss": dict(arch="cnn", set="base", target="a", filter="none", seeds=[0], loss="rank"),
    "t10_gru_all": dict(arch="gru", set="all", target="a", filter="none", seeds=[0]),
    "t11_transformer_all": dict(arch="transformer", set="all", target="a", filter="none", seeds=[0]),
}


def make_model(arch: str, in_ch: int, n_ctx: int):
    import torch
    import torch.nn as nn
    if arch in ("cnn", "tcn"):
        return run.make(arch, in_ch, n_ctx)

    def head(k):
        return nn.Sequential(nn.Linear(k + n_ctx, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(),
                             nn.Linear(32, 1))

    class Seq(nn.Module):
        def __init__(self):
            super().__init__()
            if arch == "gru":
                self.body, k = nn.GRU(in_ch, 64, num_layers=2, batch_first=True, dropout=0.1), 64
            elif arch == "lstm":
                self.body, k = nn.LSTM(in_ch, 64, num_layers=2, batch_first=True, dropout=0.1), 64
            elif arch == "transformer":
                self.inp = nn.Linear(in_ch, 64)
                self.pos = nn.Parameter(torch.zeros(1, 116, 64))
                layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True)
                self.body, k = nn.TransformerEncoder(layer, 2), 64
            elif arch == "cnn_small":
                self.body = nn.Sequential(nn.Conv1d(in_ch, 16, 8, padding="same"), nn.BatchNorm1d(16), nn.ReLU(),
                                          nn.Conv1d(16, 32, 8, padding="same", dilation=2), nn.BatchNorm1d(32), nn.ReLU(),
                                          nn.AdaptiveAvgPool1d(1), nn.Flatten())
                k = 32
            elif arch == "mlp":
                self.body = nn.Sequential(nn.Flatten(), nn.Linear(in_ch * 116, 128), nn.ReLU(), nn.Dropout(0.2))
                k = 128
            else:
                raise ValueError(arch)
            self.head = head(k)

        def features(self, x, ctx=None):
            if arch in ("gru", "lstm"):
                h = self.body(x.transpose(1, 2))[0][:, -1]
            elif arch == "transformer":
                h = self.body(self.inp(x.transpose(1, 2)) + self.pos[:, :x.shape[2]]).mean(1)
            else:
                h = self.body(x)
            return torch.cat([h, ctx], 1) if n_ctx else h

        def forward(self, x, ctx=None):
            return self.head(self.features(x, ctx)).squeeze(-1)

    return Seq()


def rank_loss(p, t):
    """Pairwise logistic loss on all pairs of a batch: the prediction should order the pairs as the target does."""
    import torch
    dp, dt = p[:, None] - p[None, :], t[:, None] - t[None, :]
    m = dt != 0
    return torch.nn.functional.softplus(-torch.sign(dt[m]) * dp[m]).mean()


LOSS = "huber"


def train(arch, X, ctx, y, seed):
    """run.train_model's loop (Huber, Adam with cosine decay, early stopping on es), no checkpoints. Returns the model
    with its best weights and the number of epochs."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(run.THREADS)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_ctx = 0 if ctx["tr"] is None else ctx["tr"].shape[1]
    model = make_model(arch, X["tr"].shape[1], n_ctx).to(dev)
    T = lambda a: None if a is None else torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)
    tX, tc, ty = T(X["tr"]), T(ctx["tr"]), T(y["tr"])
    crit = nn.HuberLoss(delta=run.HUBER_D) if LOSS == "huber" else rank_loss
    opt = torch.optim.Adam(model.parameters(), lr=run.LR_INIT)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=run.MAX_EPOCHS, eta_min=run.LR_MIN)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, no_imp, n = np.inf, None, 0, 0
    ves = torch.from_numpy(y["es"].astype(np.float32))
    for ep in range(run.MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(ty), generator=gen).to(dev)
        for i in range(0, len(perm), run.BATCH):
            b = perm[i:i + run.BATCH]
            if len(b) < 2:
                continue
            loss = crit(model(tX[b], None if tc is None else tc[b]), ty[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        n += 1
        pe = torch.from_numpy(predict(model, X["es"], ctx["es"]))
        if LOSS == "huber":
            vl = float(crit(pe, ves).item())
        else:                                   # rank loss on 20 fixed batches of 512 early stopping rows
            g = torch.Generator().manual_seed(7)
            idx = [torch.randperm(len(ves), generator=g)[:512] for _ in range(20)]
            vl = float(np.mean([crit(pe[i], ves[i]).item() for i in idx]))
        if vl < best:
            best, no_imp = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= run.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, n


def predict(model, Xa, ca, what="out"):
    import torch
    dev = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xa), 4096):
            x = torch.from_numpy(np.ascontiguousarray(Xa[i:i + 4096], dtype=np.float32)).to(dev)
            c = None if ca is None else torch.from_numpy(np.ascontiguousarray(ca[i:i + 4096], dtype=np.float32)).to(dev)
            if what == "out":
                out.append(model(x, c).cpu().numpy())
            else:
                out.append(features_of(model, x, c).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def features_of(model, x, c):
    """The input to the head: the pooled convolution features (CNN) or the last step (TCN), with the scalars."""
    import torch
    if hasattr(model, "features"):
        return model.features(x, c)
    if hasattr(model, "convs"):
        h = model.flat(model.pool(model.convs(x)))
    else:
        h = model.blocks(model.inp(x))[:, :, -1]
    return torch.cat([h, c], 1) if c is not None else h


def target_of(W, name, tr):
    """a; a_res: a minus what OU's own bet (closure, gap, phi) predicts of it; a_res_known: a minus what the bet, the
    scale and the volatilities predict (both fitted on the training rows only); a_scaled: a over the mean size of the
    coming moves (size_next), so the scale of the coming moves is out of the target."""
    a = W["a"].astype(float)
    if name == "a":
        return a
    if name == "a_scaled":
        return a / np.maximum(W["size_next"], 1e-6)
    from sklearn.ensemble import HistGradientBoostingRegressor
    Z = np.column_stack([W["closure"], W["C"][:, 4], W["C"][:, 0]]).astype(float)
    if name == "a_res_known":
        Z = np.column_stack([Z, np.log(W["sig_pre"].astype(float)), W["vol20"], W["mvr20"], W["tabs"],
                             np.nan_to_num(W["drift_sd"])])
    lo, hi = np.percentile(a[tr], [1, 99])
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0).fit(Z[tr], np.clip(a[tr], lo, hi))
    return a - m.predict(Z)


def filter_of(W, name):
    if name == "none":
        return np.ones(len(W["a"]), bool)
    c = W["closure"]
    med = np.median(c[W["dev"]])
    if name == "bigbet":
        return c >= med
    if name == "smallbet":
        return c < med
    raise ValueError(name)


def load_none(s):
    """The 126 day windows with no screen (explore_t2's cache, part 9d), base inputs only."""
    import cnn2lib as c2
    Z = np.load(c2.PRIVATE / "explore" / f"N126_H10_none_{s}.npz", allow_pickle=True)
    mvr = np.nan_to_num(Z["mvr"], nan=1.0).astype(np.float32)
    W = {"sid": Z["sid"], "dev": Z["dev"], "a": np.abs(Z["y"] - Z["closure"]), "closure": Z["closure"],
         "X": c2.channels(Z["Wf"].astype(np.float32), Z["sig_pre"].astype(np.float32), mvr, "vol").astype(np.float32)}
    return W


def folds_none():
    import cnn2lib as c2
    import explore_t2 as ex
    ids = {}
    for s in run.SAMPLES:
        Z = np.load(c2.PRIVATE / "explore" / f"N126_H10_none_{s}.npz", allow_pickle=True)
        ids[s] = {"sid": Z["sid"], "dev": Z["dev"]}
    return ex.folds_of(ids)


def fit_fold(W, arch, set_name, tname, tr, es, ev, seeds, keep=None):
    """Train one model per seed and return the mean prediction on ev. If keep is a dict, the mean predictions on the
    training and early stopping windows go into it too (saved privately by cv_try)."""
    t = target_of(W, tname, tr)
    lo, hi = np.percentile(t[tr], [1, 99])
    sd = float(np.clip(t[tr], lo, hi).std())
    y = {k: (np.clip(t[i], lo, hi) / sd).astype(np.float32) for k, i in (("tr", tr), ("es", es))}
    X, ctx = run.inputs(W, set_name, tr, es, ev)
    preds, eps = [], []
    for sd_ in seeds:
        model, n = train(arch, X, ctx, y, sd_)
        preds.append(predict(model, X["ev"], ctx["ev"]))
        if keep is not None:
            for q in ("tr", "es"):
                keep.setdefault(q, []).append(predict(model, X[q], ctx[q]))
        eps.append(n)
        del model
    import torch
    torch.cuda.empty_cache()
    if keep is not None:
        for q in ("tr", "es"):
            keep[q] = np.mean(keep[q], 0)
        keep.update(t_tr=t[tr], t_es=t[es], t_ev=t[ev], ev=np.mean(preds, 0))
    return np.mean(preds, 0), t[ev], eps


def cv_try(name):
    cfg = TRIES[name]
    arch, set_name, tname, filt, seeds = cfg["arch"], cfg["set"], cfg["target"], cfg["filter"], cfg["seeds"]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.json"
    res = json.loads(f.read_text()) if f.exists() else {"cfg": cfg, "folds": {}}
    global LOSS
    LOSS = cfg.get("loss", "huber")
    fold = run.folds() if cfg.get("data") != "none_cache" else folds_none()
    for s in run.SAMPLES:
        W = None
        for k in range(run.KFOLD):
            key = f"{s}_{k}"
            if key in res["folds"]:
                continue
            if W is None and cfg.get("data") == "none_cache":
                W = load_none(s)
            if W is None:
                W = run.load(s, run.SETS[set_name]["bch"])
                if cfg.get("data") != "none_cache":
                    Q = np.load(run.PRIV / f"more_{s}.npz", allow_pickle=True)
                    W["size_next"], W["vol20"] = Q["size_next"], Q["vol20"]
                    W["mvr20"] = np.nanmean(np.nan_to_num(np.load(run.PRIV / f"win_{s}.npz", allow_pickle=True)["mvr"][:, -20:].astype(float), nan=1.0), 1)
            t0 = time.time()
            keep = filter_of(W, filt)
            dev = np.flatnonzero(W["dev"] & keep)
            fk = np.array([fold.get(int(x), -1) for x in W["sid"][dev]])
            ev, trall = dev[fk == k], dev[(fk != k) & (fk >= 0)]
            st = np.unique(W["sid"][trall])
            es_st = np.random.default_rng(1 + k).choice(st, max(1, len(st) // 10), replace=False)
            m = np.isin(W["sid"][trall], es_st)
            tr, es = trall[~m], trall[m]
            kp = {}
            p, t, eps = fit_fold(W, arch, set_name, tname, tr, es, ev, seeds, keep=kp)
            (run.PRIV / "search").mkdir(parents=True, exist_ok=True)
            np.savez(run.PRIV / "search" / f"preds_{name}_{key}.npz", idx_tr=tr, idx_es=es, idx_ev=ev, **kp)   # private (CRSP)
            res["folds"][key] = {"rho": rho(p, t), "epochs": eps, "n": [len(tr), len(es), len(ev)],
                                 "rho_train": rho(kp["tr"], kp["t_tr"]), "seconds": round(time.time() - t0)}
            f.write_text(json.dumps(res, indent=1))
            print(f"  {name} {key} rho {res['folds'][key]['rho']:+.4f} ({res['folds'][key]['seconds']} s)", flush=True)
        del W
    d = [res["folds"][f"real_{k}"]["rho"] - res["folds"][f"sign_flip_{k}"]["rho"] for k in range(run.KFOLD)]
    iv = lambda v: [round(float(np.mean(v)), 4), round(float(np.mean(v) - run.T90_4 * np.std(v, ddof=1) / np.sqrt(len(v))), 4),
                    round(float(np.mean(v) + run.T90_4 * np.std(v, ddof=1) / np.sqrt(len(v))), 4)]
    res["real"] = iv([res["folds"][f"real_{k}"]["rho"] for k in range(run.KFOLD)])
    res["null"] = iv([res["folds"][f"sign_flip_{k}"]["rho"] for k in range(run.KFOLD)])
    res["real_minus_null"] = iv(d)
    res["passes"] = bool(res["real_minus_null"][1] > 0)
    f.write_text(json.dumps(res, indent=1))
    print(name, "real", res["real"], "null", res["null"], "real minus null", res["real_minus_null"], "passes", res["passes"])


def control(arch: str):
    """Sanity (SEARCH.md): a model on part 7's visible regime control, base inputs, target a, 5 folds by stock."""
    import cnn2lib as c2
    import regime_control as rc
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"control_{arch}.json"
    res = json.loads(f.read_text()) if f.exists() else {"folds": {}}
    A = rc.arms()
    fold = rc.folds_of(A)
    for s in A:
        R = A[s]
        Xall = c2.channels(R["Wf"], R["sig"], R["mvr"], "vol").astype(np.float32)
        for k in range(rc.K):
            key = f"{s}_{k}"
            if key in res["folds"]:
                continue
            t0 = time.time()
            tr, es, ev = rc.split(R, fold, k)
            a = R["a"].astype(float)
            lo, hi = np.percentile(a[tr], [1, 99])
            sd = float(np.clip(a[tr], lo, hi).std())
            y = {q: (np.clip(a[i], lo, hi) / sd).astype(np.float32) for q, i in (("tr", tr), ("es", es))}
            X = {"tr": Xall[tr], "es": Xall[es], "ev": Xall[ev]}
            ctx = {"tr": None, "es": None, "ev": None}
            model, n = train(arch, X, ctx, y, 0)
            p_ = predict(model, X["ev"], None)
            res["folds"][key] = {"rho": rho(p_, a[ev]), "epochs": n, "seconds": round(time.time() - t0)}
            f.write_text(json.dumps(res, indent=1))
            print(f"  control {arch} {key} rho {res['folds'][key]['rho']:+.4f} ({res['folds'][key]['seconds']} s)", flush=True)
    d = [res["folds"][f"real_{k}"]["rho"] - res["folds"][f"sign_flip_{k}"]["rho"] for k in range(rc.K)]
    res["real_minus_null"] = rc.interval(d)
    res["passes"] = bool(res["real_minus_null"][1] > 0)
    f.write_text(json.dumps(res, indent=1))
    print("control", arch, "real minus null", res["real_minus_null"], "passes", res["passes"])


def paired(data: str, arch: str = "cnn"):
    """Try 12 (SEARCH.md): per fold, the real trained and the null trained model are both scored on the same real
    held out windows (and on the same null ones). d = rho(real model, a) - rho(null model, a) on the real windows.
    data: crsp (R3's search set, base inputs), control (part 7's visible regime market), none (the same market with
    no reversion at all, where real and null have the same distribution)."""
    import cnn2lib as c2
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"paired_{data}_{arch}.json"
    res = json.loads(f.read_text()) if f.exists() else {"folds": {}}
    S = {}
    if data == "crsp":
        fold = run.folds()
        for s in run.SAMPLES:
            W = run.load(s, False)
            S[s] = {"X": W["X"], "a": W["a"].astype(float), "sid": W["sid"], "dev": W["dev"]}
            del W
        def split(s, k):
            R = S[s]
            dev = np.flatnonzero(R["dev"])
            fk = np.array([fold.get(int(x), -1) for x in R["sid"][dev]])
            ev, trall = dev[fk == k], dev[(fk != k) & (fk >= 0)]
            st = np.unique(R["sid"][trall])
            es_st = np.random.default_rng(1 + k).choice(st, max(1, len(st) // 10), replace=False)
            m = np.isin(R["sid"][trall], es_st)
            return trall[~m], trall[m], ev
    else:
        import regime_control as rc
        A = rc.arms(pi_scale=1.0 if data == "control" else 0.0)
        fold = rc.folds_of(A)
        for s in A:
            R = A[s]
            S[s] = {"X": c2.channels(R["Wf"], R["sig"], R["mvr"], "vol").astype(np.float32), "a": R["a"].astype(float),
                    "sid": R["sid"], "dev": R["dev"]}
        def split(s, k):
            return rc.split(A[s], fold, k)
    for k in range(run.KFOLD):
        if str(k) in res["folds"]:
            continue
        t0 = time.time()
        pred, ev = {}, {}
        for s in run.SAMPLES:
            tr, es, ev[s] = split(s, k)
            a = S[s]["a"]
            lo, hi = np.percentile(a[tr], [1, 99])
            sd = float(np.clip(a[tr], lo, hi).std())
            y = {q: (np.clip(a[i], lo, hi) / sd).astype(np.float32) for q, i in (("tr", tr), ("es", es))}
            X = {"tr": S[s]["X"][tr], "es": S[s]["X"][es]}
            model, n = train(arch, X, {"tr": None, "es": None, "ev": None}, y, 0)
            for s2 in run.SAMPLES:
                pred[(s, s2)] = predict(model, S[s2]["X"][split(s2, k)[2]], None)
            del model
        r = {f"{s}_model_on_{s2}": rho(pred[(s, s2)], S[s2]["a"][ev[s2]]) for s in run.SAMPLES for s2 in run.SAMPLES}
        r["d_on_real"] = r["real_model_on_real"] - r["sign_flip_model_on_real"]
        r["d_on_null"] = r["sign_flip_model_on_sign_flip"] - r["real_model_on_sign_flip"]
        r["seconds"] = round(time.time() - t0)
        res["folds"][str(k)] = r
        f.write_text(json.dumps(res, indent=1))
        print(f"  paired {data} {arch} fold {k}: d on real {r['d_on_real']:+.4f}, d on null {r['d_on_null']:+.4f} ({r['seconds']} s)", flush=True)
    iv = lambda v: [round(float(np.mean(v)), 4), round(float(np.mean(v) - run.T90_4 * np.std(v, ddof=1) / np.sqrt(len(v))), 4),
                    round(float(np.mean(v) + run.T90_4 * np.std(v, ddof=1) / np.sqrt(len(v))), 4)]
    for key in ("d_on_real", "d_on_null"):
        res[key] = iv([res["folds"][str(k)][key] for k in range(run.KFOLD)])
    res["passes"] = bool(res["d_on_real"][1] > 0)
    f.write_text(json.dumps(res, indent=1))
    print("paired", data, arch, "d on real", res["d_on_real"], "d on null", res["d_on_null"], "passes", res["passes"])


def _set_stats(W: dict, set_name: str, tr) -> dict:
    """The training windows' standardization of a set's B channels and scalars (as run.inputs and c2.standardize)."""
    cfg, st = run.SETS[set_name], {}
    if cfg["bch"]:
        B = W["Bch"][tr]
        sd = np.nanstd(B, axis=(0, 2))
        st["bmu"], st["bsd"] = np.nanmean(B, axis=(0, 2)), np.where(sd > 0, sd, 1.0)
    if cfg["groups"]:
        S = np.column_stack([W[g] for g in cfg["groups"]]).astype(np.float64)[tr]
        sd = np.nanstd(S, 0)
        st["mu"], st["sd"] = np.nanmean(S, 0), np.where(sd > 0, sd, 1.0)
    return st


def _set_inputs(W: dict, set_name: str, rows, st: dict):
    """Channels and scalars of rows, standardized with st (another arm's training statistics if st is from it)."""
    cfg = run.SETS[set_name]
    X = W["X"][rows]
    if cfg["bch"]:
        z = (W["Bch"][rows] - st["bmu"][None, :, None]) / st["bsd"][None, :, None]
        X = np.concatenate([X, np.where(np.isfinite(z), z, 0.0).astype(np.float32)], 1)
    ctx = None
    if cfg["groups"]:
        S = np.column_stack([W[g] for g in cfg["groups"]]).astype(np.float64)[rows]
        Z = np.clip((S - st["mu"]) / st["sd"], -5.0, 5.0)
        ctx = np.where(np.isfinite(Z), Z, 0.0).astype(np.float32)
    return X, ctx


def paired_set(set_name: str, arch: str = "cnn"):
    """Try 13 (SEARCH.md): try 12's paired test on R3's search set with an input set beyond base. Same folds, same
    early stopping stocks, seed 0. Saves every prediction privately."""
    f = OUT / f"paired_crsp_{arch}_{set_name}.json"
    res = json.loads(f.read_text()) if f.exists() else {"set": set_name, "arch": arch, "folds": {}}
    fold = run.folds()
    W = {s: run.load(s, run.SETS[set_name]["bch"]) for s in run.SAMPLES}

    def split(s, k):
        dev = np.flatnonzero(W[s]["dev"])
        fk = np.array([fold.get(int(x), -1) for x in W[s]["sid"][dev]])
        ev, trall = dev[fk == k], dev[(fk != k) & (fk >= 0)]
        st = np.unique(W[s]["sid"][trall])
        es_st = np.random.default_rng(1 + k).choice(st, max(1, len(st) // 10), replace=False)
        m = np.isin(W[s]["sid"][trall], es_st)
        return trall[~m], trall[m], ev

    (run.PRIV / "search").mkdir(parents=True, exist_ok=True)
    for k in range(run.KFOLD):
        if str(k) in res["folds"]:
            continue
        t0 = time.time()
        sp = {s: split(s, k) for s in run.SAMPLES}
        pred, keep, r = {}, {}, {}
        for s in run.SAMPLES:
            tr, es, _ = sp[s]
            a = W[s]["a"].astype(float)
            lo, hi = np.percentile(a[tr], [1, 99])
            sd = float(np.clip(a[tr], lo, hi).std())
            y = {q: (np.clip(a[i], lo, hi) / sd).astype(np.float32) for q, i in (("tr", tr), ("es", es))}
            st = _set_stats(W[s], set_name, tr)
            X, ctx = {}, {"ev": None}
            for q, i in (("tr", tr), ("es", es)):
                X[q], ctx[q] = _set_inputs(W[s], set_name, i, st)
            model, n = train(arch, X, ctx, y, 0)
            keep[f"{s}_model_on_{s}_train"] = predict(model, X["tr"], ctx["tr"])
            keep[f"{s}_model_on_{s}_es"] = predict(model, X["es"], ctx["es"])
            r[f"{s}_train_rho"] = rho(keep[f"{s}_model_on_{s}_train"], a[tr])
            r[f"epochs_{s}"] = n
            for s2 in run.SAMPLES:
                Xe, ce = _set_inputs(W[s2], set_name, sp[s2][2], st)
                pred[(s, s2)] = predict(model, Xe, ce)
                keep[f"{s}_model_on_{s2}_ev"] = pred[(s, s2)]
            del model
        for s2 in run.SAMPLES:
            keep[f"{s2}_ev_idx"], keep[f"{s2}_ev_a"] = sp[s2][2], W[s2]["a"][sp[s2][2]]
        np.savez(run.PRIV / "search" / f"paired_{set_name}_{arch}_fold{k}.npz", **keep)      # private (CRSP)
        for s in run.SAMPLES:
            for s2 in run.SAMPLES:
                r[f"{s}_model_on_{s2}"] = rho(pred[(s, s2)], W[s2]["a"][sp[s2][2]])
        r["d_on_real"] = r["real_model_on_real"] - r["sign_flip_model_on_real"]
        r["d_on_null"] = r["sign_flip_model_on_sign_flip"] - r["real_model_on_sign_flip"]
        r["seconds"] = round(time.time() - t0)
        res["folds"][str(k)] = r
        f.write_text(json.dumps(res, indent=1))
        print(f"  paired {set_name} {arch} fold {k}: d on real {r['d_on_real']:+.4f}, d on null {r['d_on_null']:+.4f}, "
              f"train rho real {r['real_train_rho']:.3f} null {r['sign_flip_train_rho']:.3f} ({r['seconds']} s)", flush=True)
    iv = lambda v: [round(float(np.mean(v)), 4), round(float(np.mean(v) - run.T90_4 * np.std(v, ddof=1) / np.sqrt(len(v))), 4),
                    round(float(np.mean(v) + run.T90_4 * np.std(v, ddof=1) / np.sqrt(len(v))), 4)]
    for key in ("d_on_real", "d_on_null"):
        res[key] = iv([res["folds"][str(k)][key] for k in range(run.KFOLD)])
    res["passes"] = bool(res["d_on_real"][1] > 0)
    f.write_text(json.dumps(res, indent=1))
    print("paired", set_name, arch, "d on real", res["d_on_real"], "d on null", res["d_on_null"], "passes", res["passes"], flush=True)


def late_set_seed(seed: int, set_name: str, arch: str = "cnn"):
    """Try 13a on 2019 to 2025 (SEARCH.md, robustness): confirm_late with an input set; each arm's model uses its
    own training statistics on every window it scores. Saves every prediction privately."""
    f = run.PRIV / "search" / f"late_preds_{arch}_{set_name}_seed{seed}.npz"
    if f.exists():
        print("done already", f.name)
        return
    t0 = time.time()
    bch = run.SETS[set_name]["bch"]
    model, keep, st = {}, {}, {}
    for s in run.SAMPLES:
        W = run.load(s, bch)
        dev = np.flatnonzero(W["dev"])
        sids = np.unique(W["sid"][dev])
        es_st = np.random.default_rng(99).choice(sids, max(1, len(sids) // 10), replace=False)
        m = np.isin(W["sid"][dev], es_st)
        tr, es = dev[~m], dev[m]
        a = W["a"].astype(float)
        lo, hi = np.percentile(a[tr], [1, 99])
        sd = float(np.clip(a[tr], lo, hi).std())
        y = {q: (np.clip(a[i], lo, hi) / sd).astype(np.float32) for q, i in (("tr", tr), ("es", es))}
        st[s] = _set_stats(W, set_name, tr)
        X, ctx = {}, {"ev": None}
        for q, i in (("tr", tr), ("es", es)):
            X[q], ctx[q] = _set_inputs(W, set_name, i, st[s])
        model[s], keep[f"epochs_{s}"] = train(arch, X, ctx, y, seed)
        for q, i, qq in (("train", tr, "tr"), ("es", es, "es")):
            keep[f"{s}_model_on_{s}_{q}"] = predict(model[s], X[qq], ctx[qq])
            keep[f"{s}_{q}_a"] = W["a"][i]
        del W, X, ctx
    for s in run.SAMPLES:
        L = run.load(f"late_{s}", bch)
        rows = np.arange(len(L["a"]))
        keep[f"{s}_late_a"], keep[f"{s}_late_sid"] = L["a"], L["sid"]
        keep[f"{s}_late_month"] = L["dscore"].astype("datetime64[M]")
        for m_ in run.SAMPLES:
            Xl, cl_ = _set_inputs(L, set_name, rows, st[m_])
            keep[f"{m_}_model_on_{s}_late"] = predict(model[m_], Xl, cl_)
        del L
    np.savez(f, **keep)                                                                     # private (CRSP)
    d = rho(keep["real_model_on_real_late"], keep["real_late_a"]) - rho(keep["sign_flip_model_on_real_late"], keep["real_late_a"])
    print(f"seed {seed} ({set_name}): epochs {keep['epochs_real']}, {keep['epochs_sign_flip']}; d on real (late) {d:+.4f} ({round(time.time() - t0)} s)", flush=True)


def late_set_summary(set_name: str, arch: str = "cnn", B: int = 1000, block: int = 12):
    """The reading of try 13a on 2019 to 2025: as late_summary, plus 12 month moving blocks."""
    P = [dict(np.load(run.PRIV / "search" / f"late_preds_{arch}_{set_name}_seed{s}.npz")) for s in range(5)]
    S = run.SAMPLES
    a = {s: P[0][f"{s}_late_a"].astype(float) for s in S}
    sid = {s: P[0][f"{s}_late_sid"] for s in S}
    month = {s: P[0][f"{s}_late_month"] for s in S}
    z = lambda v: (v - v.mean()) / v.std()
    ens = {(m_, s): np.mean([z(p[f"{m_}_model_on_{s}_late"]) for p in P], 0) for m_ in S for s in S}

    def stats(pred, idx):
        r = {(m_, s): rho(pred[(m_, s)][idx[s]], a[s][idx[s]]) for m_ in S for s in S}
        d_real = r[("real", "real")] - r[("sign_flip", "real")]
        return {"d_on_real": d_real, "second_difference": d_real - (r[("real", "sign_flip")] - r[("sign_flip", "sign_flip")]),
                **{f"{m_}_model_on_{s}": v for (m_, s), v in r.items()}}

    allidx = {s: np.arange(len(a[s])) for s in S}
    out = {"set": set_name, "n_windows": {s: int(len(a[s])) for s in S}, "n_stocks": {s: int(len(np.unique(sid[s]))) for s in S},
           "ensemble": stats(ens, allidx),
           "by_seed": [stats({(m_, s): p[f"{m_}_model_on_{s}_late"] for m_ in S for s in S}, allidx) for p in P],
           "epochs": [{s: int(p[f"epochs_{s}"]) for s in S} for p in P]}
    ci = lambda draws, k: [float(np.percentile([x[k] for x in draws], 5)), float(np.percentile([x[k] for x in draws], 95))]
    rng = np.random.default_rng(0)
    stocks = np.unique(np.concatenate([sid[s] for s in S]))
    by = {s: {q: np.flatnonzero(sid[s] == q) for q in np.unique(sid[s])} for s in S}
    draws = []
    for _ in range(B):
        d = rng.choice(stocks, len(stocks))
        draws.append(stats(ens, {s: np.concatenate([by[s].get(q, np.zeros(0, int)) for q in d]) for s in S}))
    for k in ("d_on_real", "second_difference"):
        out["ensemble"][k + "_ci90"] = ci(draws, k)
    months = np.unique(np.concatenate([month[s] for s in S]))
    bym = {s: {m: np.flatnonzero(month[s] == m) for m in months} for s in S}
    nb = int(np.ceil(len(months) / block))
    draws = []
    for _ in range(B):
        st_ = rng.integers(0, len(months) - block + 1, nb)
        ms = np.concatenate([months[k:k + block] for k in st_])
        draws.append(stats(ens, {s: np.concatenate([bym[s][m] for m in ms]) for s in S}))
    for k in ("d_on_real", "second_difference"):
        out["ensemble"][k + "_ci90_12m_blocks"] = ci(draws, k)
    e = out["ensemble"]
    out["counts"] = bool(e["d_on_real_ci90"][0] > 0 and e["second_difference_ci90"][0] > 0)
    (OUT / f"confirm_late_{arch}_{set_name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_windows", "n_stocks", "ensemble", "counts")}, indent=1))
    print("by seed d on real:", [round(x["d_on_real"], 4) for x in out["by_seed"]],
          "second difference:", [round(x["second_difference"], 4) for x in out["by_seed"]])


def confirm_paired(arch: str = "cnn"):
    """Try 12's one look at the holdout (SEARCH.md, Confirmation of try 12)."""
    f = OUT / "confirm_paired_cnn.json"
    assert not f.exists(), "the holdout has been looked at already"
    model, ho = {}, {}
    for s in run.SAMPLES:
        W = run.load(s, False)
        dev = np.flatnonzero(W["dev"])
        st = np.unique(W["sid"][dev])
        es_st = np.random.default_rng(99).choice(st, max(1, len(st) // 10), replace=False)
        m = np.isin(W["sid"][dev], es_st)
        tr, es = dev[~m], dev[m]
        a = W["a"].astype(float)
        lo, hi = np.percentile(a[tr], [1, 99])
        sd = float(np.clip(a[tr], lo, hi).std())
        y = {q: (np.clip(a[i], lo, hi) / sd).astype(np.float32) for q, i in (("tr", tr), ("es", es))}
        model[s], n = train(arch, {"tr": W["X"][tr], "es": W["X"][es]}, {"tr": None, "es": None, "ev": None}, y, 0)
        print(f"  {s} model trained ({n} epochs, {len(tr)} windows)", flush=True)
        del W
    for s in run.SAMPLES:
        H = run.load(f"holdout_{s}", False)
        ho[s] = {"a": H["a"].astype(float), "sid": H["sid"],
                 "p": {m_: predict(model[m_], H["X"], None) for m_ in run.SAMPLES}}
        del H
    rng = np.random.default_rng(0)
    out = {"n_windows": {s: int(len(ho[s]["a"])) for s in ho}, "n_stocks": {s: int(len(np.unique(ho[s]["sid"]))) for s in ho}}
    for s, key in (("real", "d_on_real"), ("sign_flip", "d_on_null")):
        R = ho[s]
        win, lose = ("real", "sign_flip") if s == "real" else ("sign_flip", "real")
        pt = {m_: rho(R["p"][m_], R["a"]) for m_ in run.SAMPLES}
        stocks = np.unique(R["sid"])
        by = {q: np.flatnonzero(R["sid"] == q) for q in stocks}
        draws = []
        for _ in range(1000):
            i = np.concatenate([by[q] for q in rng.choice(stocks, len(stocks))])
            draws.append(rho(R["p"][win][i], R["a"][i]) - rho(R["p"][lose][i], R["a"][i]))
        out[key] = {"value": pt[win] - pt[lose], "ci90": [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))],
                    "real_model_rho": pt["real"], "null_model_rho": pt["sign_flip"]}
    out["counts"] = bool(out["d_on_real"]["ci90"][0] > 0)
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def confirm_seed(seed: int, arch: str = "cnn"):
    """The seed check of try 12 (SEARCH.md): confirm_paired with another training seed; saves every prediction."""
    f = OUT / f"confirm_paired_{arch}_seed{seed}.json"
    if f.exists():
        print("done already", f.name)
        return
    t0 = time.time()
    model, keep = {}, {}
    for s in run.SAMPLES:
        W = run.load(s, False)
        dev = np.flatnonzero(W["dev"])
        st = np.unique(W["sid"][dev])
        es_st = np.random.default_rng(99).choice(st, max(1, len(st) // 10), replace=False)
        m = np.isin(W["sid"][dev], es_st)
        tr, es = dev[~m], dev[m]
        a = W["a"].astype(float)
        lo, hi = np.percentile(a[tr], [1, 99])
        sd = float(np.clip(a[tr], lo, hi).std())
        y = {q: (np.clip(a[i], lo, hi) / sd).astype(np.float32) for q, i in (("tr", tr), ("es", es))}
        model[s], n = train(arch, {"tr": W["X"][tr], "es": W["X"][es]}, {"tr": None, "es": None, "ev": None}, y, seed)
        keep[f"epochs_{s}"] = n
        del W
    for s in run.SAMPLES:                                      # every model on every arm: training, early stopping
        W = run.load(s, False)
        dev = np.flatnonzero(W["dev"])
        st = np.unique(W["sid"][dev])
        es_st = np.random.default_rng(99).choice(st, max(1, len(st) // 10), replace=False)
        m = np.isin(W["sid"][dev], es_st)
        for q, i in (("train", dev[~m]), ("es", dev[m])):
            keep[f"{s}_{q}_idx"], keep[f"{s}_{q}_a"] = i, W["a"][i]
            for m_ in run.SAMPLES:
                keep[f"{m_}_model_on_{s}_{q}"] = predict(model[m_], W["X"][i], None)
        del W
    ho = {}
    for s in run.SAMPLES:
        H = run.load(f"holdout_{s}", False)
        ho[s] = {"a": H["a"].astype(float), "sid": H["sid"], "p": {m_: predict(model[m_], H["X"], None) for m_ in run.SAMPLES}}
        keep[f"{s}_holdout_a"] = H["a"]
        for m_ in run.SAMPLES:
            keep[f"{m_}_model_on_{s}_holdout"] = ho[s]["p"][m_]
        del H
    np.savez(run.PRIV / "search" / f"confirm_preds_{arch}_seed{seed}.npz", **keep)       # private (CRSP)
    rng = np.random.default_rng(0)
    out = {"seed": seed, "epochs": {s: keep[f"epochs_{s}"] for s in run.SAMPLES}}
    for s, key in (("real", "d_on_real"), ("sign_flip", "d_on_null")):
        R = ho[s]
        win, lose = ("real", "sign_flip") if s == "real" else ("sign_flip", "real")
        pt = {m_: rho(R["p"][m_], R["a"]) for m_ in run.SAMPLES}
        stocks = np.unique(R["sid"])
        by = {q: np.flatnonzero(R["sid"] == q) for q in stocks}
        draws = []
        for _ in range(1000):
            i = np.concatenate([by[q] for q in rng.choice(stocks, len(stocks))])
            draws.append(rho(R["p"][win][i], R["a"][i]) - rho(R["p"][lose][i], R["a"][i]))
        out[key] = {"value": pt[win] - pt[lose], "ci90": [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))],
                    "real_model_rho": pt["real"], "null_model_rho": pt["sign_flip"]}
    for s in run.SAMPLES:                                      # in sample, for the record
        out[f"train_{s}"] = {m_: rho(keep[f"{m_}_model_on_{s}_train"], keep[f"{s}_train_a"]) for m_ in run.SAMPLES}
    out["seconds"] = round(time.time() - t0)
    f.write_text(json.dumps(out, indent=1))
    print(f"seed {seed}: d on real {out['d_on_real']['value']:+.4f} {out['d_on_real']['ci90']}, d on null {out['d_on_null']['value']:+.4f} ({out['seconds']} s)", flush=True)


def seeds_summary(arch: str = "cnn"):
    v = [json.loads((OUT / f"confirm_paired_{arch}_seed{s}.json").read_text())["d_on_real"]["value"] for s in range(5)]
    w = [json.loads((OUT / f"confirm_paired_{arch}_seed{s}.json").read_text())["d_on_null"]["value"] for s in range(5)]
    iv = lambda v: [round(float(np.mean(v)), 4), round(float(np.mean(v) - run.T90_4 * np.std(v, ddof=1) / np.sqrt(5)), 4),
                    round(float(np.mean(v) + run.T90_4 * np.std(v, ddof=1) / np.sqrt(5)), 4)]
    out = {"d_on_real_by_seed": v, "d_on_null_by_seed": w, "d_on_real": iv(v), "d_on_null": iv(w)}
    lo = float(np.mean(v) - run.T90_4 * np.std(v, ddof=1) / np.sqrt(5))
    out["d_on_real_lo90_exact"] = lo
    out["holds"] = bool(lo > 0)
    (OUT / f"confirm_paired_{arch}_seeds.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def confirm_late(seed: int, arch: str = "cnn"):
    """Confirmation 2 of try 12 (SEARCH.md): one seed's two models, trained as in the seed check, on the late windows.
    Saves every prediction (training, early stopping, late windows) privately."""
    f = run.PRIV / "search" / f"late_preds_{arch}_seed{seed}.npz"
    if f.exists():
        print("done already", f.name)
        return
    t0 = time.time()
    model, keep = {}, {}
    for s in run.SAMPLES:
        W = run.load(s, False)
        dev = np.flatnonzero(W["dev"])
        st = np.unique(W["sid"][dev])
        es_st = np.random.default_rng(99).choice(st, max(1, len(st) // 10), replace=False)
        m = np.isin(W["sid"][dev], es_st)
        tr, es = dev[~m], dev[m]
        a = W["a"].astype(float)
        lo, hi = np.percentile(a[tr], [1, 99])
        sd = float(np.clip(a[tr], lo, hi).std())
        y = {q: (np.clip(a[i], lo, hi) / sd).astype(np.float32) for q, i in (("tr", tr), ("es", es))}
        model[s], keep[f"epochs_{s}"] = train(arch, {"tr": W["X"][tr], "es": W["X"][es]}, {"tr": None, "es": None, "ev": None}, y, seed)
        for q, i in (("train", tr), ("es", es)):
            keep[f"{s}_model_on_{s}_{q}"] = predict(model[s], W["X"][i], None)
            keep[f"{s}_{q}_a"] = W["a"][i]
        del W
    for s in run.SAMPLES:
        L = run.load(f"late_{s}", False)
        keep[f"{s}_late_a"], keep[f"{s}_late_sid"] = L["a"], L["sid"]
        for m_ in run.SAMPLES:
            keep[f"{m_}_model_on_{s}_late"] = predict(model[m_], L["X"], None)
        del L
    np.savez(f, **keep)                                                                     # private (CRSP)
    d = rho(keep["real_model_on_real_late"], keep["real_late_a"]) - rho(keep["sign_flip_model_on_real_late"], keep["real_late_a"])
    print(f"seed {seed}: epochs {keep['epochs_real']}, {keep['epochs_sign_flip']}; d on real (late) {d:+.4f} ({round(time.time() - t0)} s)", flush=True)


def late_summary(arch: str = "cnn", B: int = 1000):
    P = [dict(np.load(run.PRIV / "search" / f"late_preds_{arch}_seed{s}.npz")) for s in range(5)]
    a = {s: P[0][f"{s}_late_a"].astype(float) for s in run.SAMPLES}
    sid = {s: P[0][f"{s}_late_sid"] for s in run.SAMPLES}
    z = lambda v: (v - v.mean()) / v.std()
    ens = {(m_, s): np.mean([z(p[f"{m_}_model_on_{s}_late"]) for p in P], 0) for m_ in run.SAMPLES for s in run.SAMPLES}

    def stats(pred, idx):
        r = {(m_, s): rho(pred[(m_, s)][idx[s]], a[s][idx[s]]) for m_ in run.SAMPLES for s in run.SAMPLES}
        d_real = r[("real", "real")] - r[("sign_flip", "real")]
        d_null_edge = r[("real", "sign_flip")] - r[("sign_flip", "sign_flip")]
        return {"d_on_real": d_real, "second_difference": d_real - d_null_edge, **{f"{m_}_model_on_{s}": v for (m_, s), v in r.items()}}

    allidx = {s: np.arange(len(a[s])) for s in run.SAMPLES}
    out = {"n_windows": {s: int(len(a[s])) for s in run.SAMPLES}, "n_stocks": {s: int(len(np.unique(sid[s]))) for s in run.SAMPLES},
           "ensemble": stats(ens, allidx),
           "by_seed": [stats({(m_, s): p[f"{m_}_model_on_{s}_late"] for m_ in run.SAMPLES for s in run.SAMPLES}, allidx) for p in P],
           "epochs": [{s: int(p[f"epochs_{s}"]) for s in run.SAMPLES} for p in P]}
    stocks = np.unique(np.concatenate([sid["real"], sid["sign_flip"]]))
    by = {s: {q: np.flatnonzero(sid[s] == q) for q in np.unique(sid[s])} for s in run.SAMPLES}
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(B):
        d = rng.choice(stocks, len(stocks))
        idx = {s: np.concatenate([by[s].get(q, np.zeros(0, int)) for q in d]) for s in run.SAMPLES}
        draws.append(stats(ens, idx))
    for k in ("d_on_real", "second_difference"):
        out["ensemble"][k + "_ci90"] = [float(np.percentile([x[k] for x in draws], 5)), float(np.percentile([x[k] for x in draws], 95))]
    out["counts"] = bool(out["ensemble"]["d_on_real_ci90"][0] > 0 and out["ensemble"]["second_difference_ci90"][0] > 0)
    (OUT / f"confirm_late_{arch}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_windows", "n_stocks", "ensemble", "counts")}, indent=1))
    print("by seed d on real:", [round(x["d_on_real"], 4) for x in out["by_seed"]], "second difference:", [round(x["second_difference"], 4) for x in out["by_seed"]])


if __name__ == "__main__":
    if sys.argv[1] == "confirm_late":
        for sd in sys.argv[2:]:
            confirm_late(int(sd))
    elif sys.argv[1] == "late_summary":
        late_summary()
    elif sys.argv[1] == "confirm_seed":
        for sd in sys.argv[2:]:
            confirm_seed(int(sd))
    elif sys.argv[1] == "seeds_summary":
        seeds_summary()
    elif sys.argv[1] == "confirm_paired":
        confirm_paired()
    elif sys.argv[1] == "paired":
        paired(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "cnn")
    elif sys.argv[1] == "late_set":
        for sd in sys.argv[3:]:
            late_set_seed(int(sd), sys.argv[2])
    elif sys.argv[1] == "late_set_summary":
        late_set_summary(sys.argv[2])
    elif sys.argv[1] == "paired_set":
        for set_name in sys.argv[2:]:
            paired_set(set_name)
    elif sys.argv[1] == "control":
        control(sys.argv[2])
    elif sys.argv[1] == "inside":
        import inside
        inside.main()
    elif sys.argv[1] == "confirm":
        import confirm
        confirm.main(sys.argv[2])
    else:
        cv_try(sys.argv[1])
