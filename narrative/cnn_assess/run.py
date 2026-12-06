"""Train and score the networks that assess the OU fit (DESIGN.md). 4 December 2026.

  python narrative/cnn_assess/run.py cv ARCH SET [--smoke]   5 fold CV on development data, real and null
  python narrative/cnn_assess/run.py test ARCH SET           the test period run (robustness)
  python narrative/cnn_assess/run.py all [--budget S]        the order of DESIGN.md: decision rows, test period, groups
                                                             (--budget: stop cleanly before an epoch that would not
                                                             end within S seconds; run again to continue)
  python narrative/cnn_assess/run.py more [--budget S]       the follow up (DESIGN.md, "Follow up", 5 December 2026)
  --target a_roll                                            the follow up's rolling target (default a, as in R3)
ARCH: cnn | tcn. SET: base | A | B | C | all | D | allD | allE.
  python narrative/cnn_assess/run.py place [--budget S]      part 4 of the follow up
Resumable: a CV row is saved after each arm and fold (one arm in memory at a time); finished parts are skipped.
Aggregates (rank correlations per fold): results/narrative/cnn_assess/cv_<ARCH>_<SET>.json (target a_roll: _roll.json).
Test period predictions (per window, CRSP derived): outputs/narrative/cnn_assess/test_<ARCH>_<SET>_<SAMPLE>.npz.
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
import explore_t2 as ex  # noqa: E402  (make_tcn, folds_of; its import sets the old design's constants)
from report2 import partial, spearman  # noqa: E402

PRIV = ROOT / "outputs" / "narrative" / "cnn_assess"
RES = ROOT / "results" / "narrative" / "cnn_assess"
SAMPLES = ("real", "sign_flip")
KFOLD, T90_4 = 5, 2.1318
BATCH, MAX_EPOCHS, PATIENCE, LR_INIT, LR_MIN, HUBER_D, SEED, THREADS = 512, 30, 3, 1e-3, 1e-5, 1.0, 0, 4
MIN_FREE_GB = 1.0
SETS = {"base": dict(bch=False, groups=()), "A": dict(bch=False, groups=("A",)), "B": dict(bch=True, groups=("B",)),
        "C": dict(bch=False, groups=("C",)), "all": dict(bch=True, groups=("A", "B", "C")),
        "D": dict(bch=False, groups=("D",)), "allD": dict(bch=True, groups=("A", "B", "C", "D")),   # follow up
        "allE": dict(bch=True, groups=("A", "B", "C", "E"))}                                         # part 4
TARGET = "a"                                 # "a_roll": the follow up's rolling target (more_<SAMPLE>.npz)
DECIDE = [("cnn", "base"), ("cnn", "all"), ("tcn", "base"), ("tcn", "all")]
GROUPS = [(a, s) for a in ("cnn", "tcn") for s in ("A", "B", "C")]


DEADLINE = None                              # --budget SECONDS: stop cleanly before an epoch that would not fit
LOAD_S = 45.0                                # seconds to load one arm and prepare its inputs
TIMES = PRIV / "epoch_seconds.json"          # longest epoch seen per architecture, kept across chunks


class Budget(Exception):
    pass


def epoch_s(arch: str) -> float:
    t = json.loads(TIMES.read_text()) if TIMES.exists() else {}
    return float(t.get(arch, {"cnn": 25.0, "tcn": 70.0}[arch]))


def seen_epoch(arch: str, seconds: float):
    t = json.loads(TIMES.read_text()) if TIMES.exists() else {}
    t[arch] = max(float(t.get(arch, 0.0)), seconds)
    TIMES.parent.mkdir(parents=True, exist_ok=True)
    TIMES.write_text(json.dumps(t))


def fits(seconds: float) -> bool:
    return DEADLINE is None or time.time() + seconds <= DEADLINE


def check_budget(arch: str):
    """Before loading an arm or starting a training: room for the load and one epoch."""
    if not fits(LOAD_S + 1.2 * epoch_s(arch)):
        raise Budget


def free_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def wait_for_memory():
    while free_gb() < MIN_FREE_GB:
        print(f"  low memory ({free_gb():.1f} GB free), waiting 60 s", flush=True)
        time.sleep(60)


KEYS = ("sid", "dev", "part", "a", "tabs", "drift_sd", "dscore", "A", "B", "C", "closure", "sig_pre")   # closure, sig_pre: the search


def load(sample: str, need_bch: bool) -> dict:
    """One arm at a time, and only the arrays the run needs (the npz file loads arrays one by one)."""
    Z = np.load(PRIV / f"win_{sample}.npz", allow_pickle=True)
    W = {k: Z[k] for k in KEYS}
    mvr = np.nan_to_num(Z["mvr"], nan=1.0).astype(np.float32)
    W["X"] = c2.channels(Z["Wf"].astype(np.float32), Z["sig_pre"].astype(np.float32), mvr, "vol").astype(np.float32)
    del mvr
    if need_bch:
        W["Bch"] = Z["Bch"]
    f = PRIV / f"more_{sample}.npz"
    if f.exists():                                        # the follow up: D, and the rolling target if chosen
        Q = np.load(f, allow_pickle=True)
        assert np.array_equal(Q["sid"], W["sid"]) and np.array_equal(Q["d1"], Z["d1"].astype("datetime64[D]"))
        W["D"] = Q["D"]
        if TARGET == "a_roll":
            W["a"] = Q["a_roll"]
    elif TARGET != "a":
        raise FileNotFoundError(f)
    f = PRIV / f"place_{sample}.npz"
    if f.exists():                                        # part 4: the stock's industry and beta
        Q = np.load(f, allow_pickle=True)
        assert np.array_equal(Q["sid"], W["sid"]) and np.array_equal(Q["d1"], Z["d1"].astype("datetime64[D]"))
        W["E"] = Q["E"]
    return W


def suffix() -> str:
    return "" if TARGET == "a" else "_roll"


def folds() -> dict:
    """explore_t2.folds_of on the stock ids of both arms: the same stock folds for real and null (seed 0)."""
    ids = {}
    for s in SAMPLES:
        Z = np.load(PRIV / f"win_{s}.npz", allow_pickle=True)
        ids[s] = {"sid": Z["sid"], "dev": Z["dev"]}
    return ex.folds_of(ids)


def inputs(W: dict, set_name: str, tr, es, ev):
    """Channels and scalars of rows tr, es, ev for an input set. The two B channels and every scalar are standardized
    with the training rows only; non finite values become 0, the training mean."""
    cfg = SETS[set_name]
    X = {k: W["X"][i] for k, i in (("tr", tr), ("es", es), ("ev", ev))}
    if cfg["bch"]:
        B = W["Bch"]
        mu = np.nanmean(B[tr], axis=(0, 2))
        sd = np.nanstd(B[tr], axis=(0, 2))
        sd = np.where(sd > 0, sd, 1.0)
        for k, i in (("tr", tr), ("es", es), ("ev", ev)):
            z = (B[i] - mu[None, :, None]) / sd[None, :, None]
            X[k] = np.concatenate([X[k], np.where(np.isfinite(z), z, 0.0).astype(np.float32)], 1)
    ctx = {"tr": None, "es": None, "ev": None}
    if cfg["groups"]:
        S = np.column_stack([W[g] for g in cfg["groups"]]).astype(np.float64)
        rows = np.concatenate([tr, es, ev])
        Z, _, _ = c2.standardize(S[rows], np.arange(len(tr)))
        ctx = {"tr": Z[:len(tr)], "es": Z[len(tr):len(tr) + len(es)], "ev": Z[len(tr) + len(es):]}
    return X, ctx


def make(arch: str, in_ch: int, n_ctx: int):
    return ex.make_tcn(in_ch, n_ctx) if arch == "tcn" else c2.make_cnn(in_ch, n_ctx)


def train_model(arch, X, ctx, y, key, epochs=MAX_EPOCHS, seed=SEED):
    """train2.train_model's loop on precomputed channels: Huber loss, Adam with cosine decay, early stopping on the
    es rows' loss. Checkpointed after every epoch (model, optimizer, schedule, random states, best weights) to
    outputs/narrative/cnn_assess/ckpt_<key>.pt, so a stopped training resumes at its next epoch. Returns predictions
    for the ev rows and the number of epochs run and the best epoch."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_ctx = 0 if ctx["tr"] is None else ctx["tr"].shape[1]
    model = make(arch, X["tr"].shape[1], n_ctx).to(dev)
    T = lambda a: None if a is None else torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)
    tX, tc, ty = T(X["tr"]), T(ctx["tr"]), T(y["tr"])
    crit = nn.HuberLoss(delta=HUBER_D)
    opt = torch.optim.Adam(model.parameters(), lr=LR_INIT)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=LR_MIN)
    gen = torch.Generator().manual_seed(seed)
    ck = PRIV / f"ckpt_{key}.pt"

    def predict(Xa, ca):
        model.eval()
        tXa, tca, out = T(Xa), T(ca), []
        with torch.no_grad():
            for i in range(0, len(tXa), 4096):
                out.append(model(tXa[i:i + 4096], None if tca is None else tca[i:i + 4096]).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    best, best_state, no_imp, hist, done = np.inf, None, 0, [], False
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        gen.set_state(c["gen"])
        torch.set_rng_state(c["cpu_rng"])
        if c["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(c["cuda_rng"])
        best, best_state, no_imp, hist, done = c["best"], c["best_state"], c["no_imp"], c["hist"], c["done"]
        print(f"    resumed {key} after epoch {len(hist)}", flush=True)
    ves = torch.from_numpy(y["es"].astype(np.float32))
    for ep in range(len(hist) + 1, epochs + 1):
        if done:
            break
        if not fits(1.2 * epoch_s(arch)):
            raise Budget
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(ty), generator=gen).to(dev)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:
                continue
            loss = crit(model(tX[b], None if tc is None else tc[b]), ty[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        vl = float(crit(torch.from_numpy(predict(X["es"], ctx["es"])), ves).item())
        hist.append(vl)
        if vl < best:
            best, no_imp = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            done = no_imp >= PATIENCE
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "gen": gen.get_state(), "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                    "best": best, "best_state": best_state, "no_imp": no_imp, "hist": hist, "done": done}, ck)
        seen_epoch(arch, time.time() - t0)
    model.load_state_dict(best_state)
    p = predict(X["ev"], ctx["ev"])
    del model, tX, tc, ty
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return p, {"epochs_run": len(hist), "best_epoch": int(np.argmin(hist)) + 1}


def fit_eval(W, arch, set_name, tr, es, ev, key, epochs=MAX_EPOCHS):
    a = W["a"]
    lo, hi = np.percentile(a[tr], [1, 99])
    sd = float(np.clip(a[tr], lo, hi).std())
    y = {k: (np.clip(a[i], lo, hi) / sd).astype(np.float32) for k, i in (("tr", tr), ("es", es))}
    X, ctx = inputs(W, set_name, tr, es, ev)
    return train_model(arch, X, ctx, y, key, epochs=epochs)


def linear_c(W, tr, ev) -> np.ndarray:
    """Linear regression of a on the C scalars (standardized with the training rows)."""
    from sklearn.linear_model import LinearRegression
    rows = np.concatenate([tr, ev])
    Z, _, _ = c2.standardize(W["C"][rows].astype(np.float64), np.arange(len(tr)))
    lo, hi = np.percentile(W["a"][tr], [1, 99])
    return LinearRegression().fit(Z[:len(tr)], np.clip(W["a"][tr], lo, hi)).predict(Z[len(tr):])


def trend_of(W, i):
    return np.column_stack([W["tabs"][i], np.nan_to_num(W["drift_sd"][i])])


def summ(x):
    x = np.asarray(x, float)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    return {"mean": m, "lo90": m - T90_4 * se, "hi90": m + T90_4 * se}


def cv(arch: str, set_name: str, smoke: bool = False) -> dict:
    """One row: 5 folds, real and null. One arm in memory at a time; saved after each arm and fold."""
    name = f"cv_{arch}_{set_name}{suffix()}"
    f = (PRIV / f"smoke_{name}.json") if smoke else (RES / f"{name}.json")
    res = json.loads(f.read_text()) if f.exists() else {"arch": arch, "set": set_name, "target": TARGET, "folds": [],
                                                        "seconds": 0}
    if len(res["folds"]) == KFOLD:
        return res
    res.setdefault("parts", {s: {} for s in SAMPLES})
    fold = folds()
    for s in SAMPLES:
        todo = [k for k in range(KFOLD) if str(k) not in res["parts"][s]]
        if not todo:
            continue
        check_budget(arch)
        wait_for_memory()
        W = load(s, SETS[set_name]["bch"])
        for k in todo:
            check_budget(arch)
            t0 = time.time()
            dev = np.flatnonzero(W["dev"])
            fk = np.array([fold.get(int(x), -1) for x in W["sid"][dev]])
            ev = dev[fk == k]
            trall = dev[(fk != k) & (fk >= 0)]
            st = np.unique(W["sid"][trall])
            es_st = np.random.default_rng(1 + k).choice(st, max(1, len(st) // 10), replace=False)
            m = np.isin(W["sid"][trall], es_st)
            tr, es = trall[~m], trall[m]
            if smoke:
                tr, es, ev = tr[::50], es[::50], ev[::50]
            wait_for_memory()
            key = ("smoke_" if smoke else "") + f"cv_{arch}_{set_name}{suffix()}_{s}_{k}"
            p, ep = fit_eval(W, arch, set_name, tr, es, ev, key, epochs=1 if smoke else MAX_EPOCHS)
            res["parts"][s][str(k)] = {
                "rho": spearman(p, W["a"][ev]), "rho_given_trend": partial(p, W["a"][ev], trend_of(W, ev)),
                "linear_c_rho": spearman(linear_c(W, tr, ev), W["a"][ev]),
                "n": {"train": int(len(tr)), "stop": int(len(es)), "eval": int(len(ev))}, "epochs": ep,
                "seconds": round(time.time() - t0)}
            res["seconds"] += res["parts"][s][str(k)]["seconds"]
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(res, indent=1))
            (PRIV / f"ckpt_{key}.pt").unlink(missing_ok=True)
            print(f"  {arch} {set_name} {s} fold {k} done ({res['parts'][s][str(k)]['seconds']} s)", flush=True)
        del W
    res["folds"] = []
    for k in range(KFOLD):
        row = {"fold": k}
        for s in SAMPLES:
            q = res["parts"][s][str(k)]
            row.update({f"{s}_{n}": q[n] for n in ("rho", "rho_given_trend", "linear_c_rho", "n", "epochs")})
        row["real_minus_null"] = row["real_rho"] - row["sign_flip_rho"]
        res["folds"].append(row)
    f.write_text(json.dumps(res, indent=1))
    return res


def test_run(arch: str, set_name: str):
    """Train on the training windows, stop on the validation windows, predict the test windows (robustness)."""
    for s in SAMPLES:
        f = PRIV / f"test_{arch}_{set_name}_{s}{suffix()}.npz"
        if f.exists():
            continue
        check_budget(arch)
        wait_for_memory()
        W = load(s, SETS[set_name]["bch"])
        tr, es, ev = (np.flatnonzero(W["part"] == q) for q in ("train", "val", "test"))
        t0 = time.time()
        p, ep = fit_eval(W, arch, set_name, tr, es, ev, f"test_{arch}_{set_name}_{s}{suffix()}")
        np.savez(f, pred=p, a=W["a"][ev], linear_c=linear_c(W, tr, ev), dscore=W["dscore"][ev],
                 tabs=W["tabs"][ev], drift_sd=W["drift_sd"][ev], epochs=json.dumps(ep),
                 n=json.dumps({"train": int(len(tr)), "stop": int(len(es)), "test": int(len(ev))}))
        del W
        (PRIV / f"ckpt_test_{arch}_{set_name}_{s}{suffix()}.pt").unlink(missing_ok=True)
        print(f"  test {arch} {set_name} {s} done ({time.time() - t0:.0f} s)", flush=True)


def main():
    global DEADLINE, TARGET
    what = sys.argv[1]
    if "--target" in sys.argv:
        TARGET = sys.argv[sys.argv.index("--target") + 1]
        assert TARGET in ("a", "a_roll"), TARGET
    if "--budget" in sys.argv:
        DEADLINE = time.time() + float(sys.argv[sys.argv.index("--budget") + 1])
    try:
        run(what)
    except Budget:
        print("BUDGET: stopped cleanly before the next training; run again to continue", flush=True)


def run(what: str):
    global TARGET
    if what == "cv":
        cv(sys.argv[2], sys.argv[3], smoke="--smoke" in sys.argv)
    elif what == "test":
        test_run(sys.argv[2], sys.argv[3])
    elif what == "all":
        for arch, s in DECIDE:
            cv(arch, s)
        for arch, s in DECIDE:
            test_run(arch, s)
        for arch, s in GROUPS:
            cv(arch, s)
        print("ALL DONE", flush=True)
    elif what == "more":                                  # DESIGN.md, Follow up: order of the runs
        steps = [("a", "cv", a, "allD") for a in ("cnn", "tcn")] + [("a_roll", "cv", a, s) for a, s in DECIDE]
        steps += [("a", "test", a, "allD") for a in ("cnn", "tcn")] + [("a_roll", "test", a, s) for a, s in DECIDE]
        steps += [("a", "cv", a, "D") for a in ("cnn", "tcn")]
        for target, kind, arch, s in steps:
            TARGET = target
            (cv if kind == "cv" else test_run)(arch, s)
        print("MORE DONE", flush=True)
    elif what == "place":                                 # DESIGN.md, Part 4
        TARGET = "a"
        for arch in ("cnn", "tcn"):
            cv(arch, "allE")
        for arch in ("cnn", "tcn"):
            test_run(arch, "allE")
        print("PLACE DONE", flush=True)


if __name__ == "__main__":
    main()
