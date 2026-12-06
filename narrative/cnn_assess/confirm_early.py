"""Confirmation 3 of try 12 (SEARCH.md, Phase 3): the paired test on 1985 to 1998, years no model has seen.
Written 6 December 2026, before any look. It runs only with Thies's go: the rule and the judge must be agreed first
and the file outputs/narrative/cnn_assess/search/early_go.txt must name them (one look, so no rerun).

  python narrative/cnn_assess/confirm_early.py SET seed 0 1 2 3 4     train each seed's two judges, score the early windows
  python narrative/cnn_assess/confirm_early.py SET summary            the ensemble, the intervals, the reading

SET: base (try 12's judge) or all (try 13a's). early_go.txt must contain the line "set=SET" for the chosen one.

Each seed trains the real and the null judge on the development windows exactly as confirm_late (search.py) does,
then scores both on the real and the null 1985 to 1998 windows (early_windows.py). Every prediction is saved
privately (training, early stopping and early windows). The summary takes the z scored ensemble over the five seeds
and gives d (real judge minus null judge, rank correlation with OU's error on the real windows), the second
difference (d minus the real judge's edge on the null windows), each with a 90% interval over 1,000 draws of stocks,
and d with 12 month moving blocks of scoring months. The reading is confirmation 2's (agreed with Thies, 6 December):
the judge counts if the intervals of d and of the second difference over stocks both lie above 0; the 12 month block
interval is reported with its own verdict. It also reports the stocks that never appear in the development data on
their own. Writes results/narrative/cnn_assess/search/confirm_early_cnn_<SET>.json (aggregates only).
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
import run  # noqa: E402
import search  # noqa: E402

GO = run.PRIV / "search" / "early_go.txt"
SAMPLES = run.SAMPLES
ARCH = "cnn"


def need_go(set_name: str):
    if not GO.exists() or f"set={set_name}" not in GO.read_text().split():
        raise SystemExit(f"no go: the one look at 1985 to 1998 waits for Thies ({GO.name} must name set={set_name})")


def load_early(s: str, set_name: str = "base") -> dict:
    Z = np.load(run.PRIV / (f"win_early_{s}.npz" if set_name == "base" else f"win_early_all_{s}.npz"), allow_pickle=True)
    mvr = np.nan_to_num(Z["mvr"], nan=1.0).astype(np.float32)
    X = c2.channels(Z["Wf"].astype(np.float32), Z["sig_pre"].astype(np.float32), mvr, "vol").astype(np.float32)
    out = {"X": X, "a": Z["a"], "sid": Z["sid"], "in_dev": Z["in_dev"], "month": Z["dscore"].astype("datetime64[M]")}
    if set_name != "base":
        out.update({k: Z[k] for k in ("A", "B", "C", "Bch", "E")})
    return out


def seed_run(seed: int, set_name: str):
    need_go(set_name)
    f = run.PRIV / "search" / f"early_preds_{ARCH}_{set_name}_seed{seed}.npz"
    if f.exists():
        print("done already", f.name)
        return
    t0 = time.time()
    model, keep, stats_of = {}, {}, {}
    for s in SAMPLES:                                   # training as search.confirm_late
        W = run.load(s, run.SETS[set_name]["bch"])
        dev = np.flatnonzero(W["dev"])
        st = np.unique(W["sid"][dev])
        es_st = np.random.default_rng(99).choice(st, max(1, len(st) // 10), replace=False)
        m = np.isin(W["sid"][dev], es_st)
        tr, es = dev[~m], dev[m]
        a = W["a"].astype(float)
        lo, hi = np.percentile(a[tr], [1, 99])
        sd = float(np.clip(a[tr], lo, hi).std())
        y = {q: (np.clip(a[i], lo, hi) / sd).astype(np.float32) for q, i in (("tr", tr), ("es", es))}
        stats_of[s] = search._set_stats(W, set_name, tr)              # this arm's training statistics (base: none)
        X, ctx = {}, {"ev": None}
        for q, i in (("tr", tr), ("es", es)):
            X[q], ctx[q] = search._set_inputs(W, set_name, i, stats_of[s])
        model[s], keep[f"epochs_{s}"] = search.train(ARCH, X, ctx, y, seed)
        for q, i, qq in (("train", tr, "tr"), ("es", es, "es")):
            keep[f"{s}_model_on_{s}_{q}"] = search.predict(model[s], X[qq], ctx[qq])
            keep[f"{s}_{q}_a"] = W["a"][i]
        del W, X, ctx
    for s in SAMPLES:
        E = load_early(s, set_name)
        rows = np.arange(len(E["a"]))
        keep[f"{s}_early_a"], keep[f"{s}_early_sid"] = E["a"], E["sid"]
        for m_ in SAMPLES:
            Xe, ce = search._set_inputs(E, set_name, rows, stats_of[m_])
            keep[f"{m_}_model_on_{s}_early"] = search.predict(model[m_], Xe, ce)
        del E
    np.savez(f, **keep)                                                              # private (CRSP)
    print(f"seed {seed} done ({round(time.time() - t0)} s)", flush=True)


def stats(ens, a, idx) -> dict:
    r = {(m_, s): search.rho(ens[(m_, s)][idx[s]], a[s][idx[s]]) for m_ in SAMPLES for s in SAMPLES}
    d = r[("real", "real")] - r[("sign_flip", "real")]
    return {"d_on_real": d, "second_difference": d - (r[("real", "sign_flip")] - r[("sign_flip", "sign_flip")]),
            **{f"{m_}_model_on_{s}": v for (m_, s), v in r.items()}}


def ci(draws, k):
    return [float(np.percentile([x[k] for x in draws], 5)), float(np.percentile([x[k] for x in draws], 95))]


def summary(set_name: str, B: int = 1000, block: int = 12):
    need_go(set_name)
    P = [dict(np.load(run.PRIV / "search" / f"early_preds_{ARCH}_{set_name}_seed{s}.npz")) for s in range(5)]
    E = {s: load_early(s, "base") for s in SAMPLES}     # a, sid, in_dev, month only
    a = {s: E[s]["a"].astype(float) for s in SAMPLES}
    z = lambda v: (v - v.mean()) / v.std()
    ens = {(m_, s): np.mean([z(p[f"{m_}_model_on_{s}_early"]) for p in P], 0) for m_ in SAMPLES for s in SAMPLES}
    alli = {s: np.arange(len(a[s])) for s in SAMPLES}
    out = {"n_windows": {s: int(len(a[s])) for s in SAMPLES},
           "n_stocks": {s: int(len(np.unique(E[s]["sid"]))) for s in SAMPLES},
           "ensemble": stats(ens, a, alli),
           "by_seed": [stats({(m_, s): p[f"{m_}_model_on_{s}_early"] for m_ in SAMPLES for s in SAMPLES}, a, alli) for p in P],
           "new_stocks_only": stats(ens, a, {s: np.flatnonzero(~E[s]["in_dev"]) for s in SAMPLES})}
    rng = np.random.default_rng(0)
    stocks = np.unique(np.concatenate([E[s]["sid"] for s in SAMPLES]))
    by = {s: {q: np.flatnonzero(E[s]["sid"] == q) for q in np.unique(E[s]["sid"])} for s in SAMPLES}
    draws = []
    for _ in range(B):
        d = rng.choice(stocks, len(stocks))
        draws.append(stats(ens, a, {s: np.concatenate([by[s].get(q, np.zeros(0, int)) for q in d]) for s in SAMPLES}))
    for k in ("d_on_real", "second_difference"):
        out["ensemble"][k + "_ci90"] = ci(draws, k)
    months = np.unique(np.concatenate([E[s]["month"] for s in SAMPLES]))
    bym = {s: {m: np.flatnonzero(E[s]["month"] == m) for m in months} for s in SAMPLES}
    nb = int(np.ceil(len(months) / block))
    draws = []
    for _ in range(B):
        st = rng.integers(0, len(months) - block + 1, nb)
        ms = np.concatenate([months[k:k + block] for k in st])
        draws.append(stats(ens, a, {s: np.concatenate([bym[s][m] for m in ms]) for s in SAMPLES}))
    out["ensemble"]["d_on_real_ci90_12m_blocks"] = ci(draws, "d_on_real")
    out["ensemble"]["second_difference_ci90_12m_blocks"] = ci(draws, "second_difference")
    e = out["ensemble"]
    out["counts"] = bool(e["d_on_real_ci90"][0] > 0 and e["second_difference_ci90"][0] > 0)   # confirmation 2's reading
    out["holds_12m_blocks"] = bool(e["d_on_real_ci90_12m_blocks"][0] > 0)                        # reported with it
    out["set"] = set_name
    f = search.OUT / f"confirm_early_{ARCH}_{set_name}.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_windows", "n_stocks", "ensemble", "new_stocks_only", "counts", "holds_12m_blocks")},
                     indent=1))


if __name__ == "__main__":
    set_name = sys.argv[1]
    assert set_name in ("base", "all"), set_name
    if sys.argv[2] == "seed":
        for sd in sys.argv[3:]:
            seed_run(int(sd), set_name)
    elif sys.argv[2] == "summary":
        summary(set_name)
