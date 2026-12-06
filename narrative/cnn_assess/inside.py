"""Try 0 of the search (SEARCH.md): what the trained CNN responds to. 5 December 2026.

The CNN with the base inputs (and with all inputs) is trained on fold 0 of the search set, real and null. On the held
out windows: rank correlation of its output with known quantities; how much of the output those quantities explain
(boosting, out of sample on half the windows); its rank correlation with a after removing what OU's bet (closure,
gap) explains of both; and how strongly its hidden features (the head's inputs) track each quantity.
Writes results/narrative/cnn_assess/search/inside.json (aggregates only).
"""
import json

import numpy as np

import run
import search
from power import rho

KNOWN = ["closure", "gap", "phi", "log_sig", "vol20", "mvr20", "tabs", "drift_sd"]


def known(W, Q, i):
    C = W["C"]
    return np.column_stack([W["closure"][i], C[i, 4], C[i, 0], np.log(W["sig_pre"][i].astype(float)), Q["vol20"][i],
                            np.nanmean(np.nan_to_num(W["mvr"][i][:, -20:].astype(float), nan=1.0), 1) if "mvr" in W else np.zeros(len(i)),
                            W["tabs"][i], np.nan_to_num(W["drift_sd"][i])]).astype(float)


def resid_rank(v, Z):
    """Ranks of v minus what a linear model on the ranks of Z explains."""
    from scipy.stats import rankdata
    R = np.column_stack([rankdata(z) for z in Z.T] + [np.ones(len(v))])
    r = rankdata(v)
    return r - R @ np.linalg.lstsq(R, r, rcond=None)[0]


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    fold = run.folds()
    out = {}
    for set_name in ("base", "all"):
        for s in run.SAMPLES:
            W = run.load(s, run.SETS[set_name]["bch"])
            Z = np.load(run.PRIV / f"win_{s}.npz", allow_pickle=True)
            W["mvr"] = Z["mvr"]
            Q = np.load(run.PRIV / f"more_{s}.npz", allow_pickle=True)
            dev = np.flatnonzero(W["dev"])
            fk = np.array([fold.get(int(x), -1) for x in W["sid"][dev]])
            ev, trall = dev[fk == 0], dev[(fk != 0) & (fk >= 0)]
            st = np.unique(W["sid"][trall])
            es_st = np.random.default_rng(1).choice(st, max(1, len(st) // 10), replace=False)
            m = np.isin(W["sid"][trall], es_st)
            tr, es = trall[~m], trall[m]
            t = W["a"].astype(float)
            lo, hi = np.percentile(t[tr], [1, 99])
            sd = float(np.clip(t[tr], lo, hi).std())
            y = {k: (np.clip(t[i], lo, hi) / sd).astype(np.float32) for k, i in (("tr", tr), ("es", es))}
            X, ctx = run.inputs(W, set_name, tr, es, ev)
            model, n = search.train("cnn", X, ctx, y, 0)
            p = search.predict(model, X["ev"], ctx["ev"])
            F = search.predict(model, X["ev"], ctx["ev"], what="features")
            K = known(W, Q, ev)
            a = t[ev]
            half = np.arange(len(ev)) % 2 == 0
            r2 = {}
            for nm, cols in (("bet (closure, gap, phi)", [0, 1, 2]), ("all known", list(range(len(KNOWN))))):
                g = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0).fit(K[half][:, cols], p[half])
                e = p[~half] - g.predict(K[~half][:, cols])
                r2[nm] = float(1 - e.var() / p[~half].var())
            Fv = F[:, F.std(0) > 1e-8]
            unit_max = {k: float(np.max(np.abs([rho(Fv[:, j], K[:, i]) for j in range(Fv.shape[1])]))) for i, k in enumerate(KNOWN)}
            unit_a = float(np.max(np.abs([rho(Fv[:, j], a) for j in range(Fv.shape[1])])))
            out[f"{set_name}_{s}"] = {
                "epochs": n, "rho_with_a": rho(p, a),
                "rho_with_known": {k: rho(p, K[:, i]) for i, k in enumerate(KNOWN)},
                "share_of_output_explained": r2,
                "rho_with_a_beyond_bet": float(np.corrcoef(resid_rank(p, K[:, :3]), resid_rank(a, K[:, :3]))[0, 1]),
                "rho_with_a_beyond_all_known": float(np.corrcoef(resid_rank(p, K), resid_rank(a, K))[0, 1]),
                "known_alone_rho_with_a": {k: rho(K[:, i], a) for i, k in enumerate(KNOWN)},
                "hidden_units": int(Fv.shape[1]), "max_unit_rho_with_known": unit_max, "max_unit_rho_with_a": unit_a}
            print(set_name, s, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[f"{set_name}_{s}"].items()
                                           if k in ("epochs", "rho_with_a", "rho_with_a_beyond_bet", "rho_with_a_beyond_all_known")}),
                  {k: round(v, 3) for k, v in r2.items()}, flush=True)
            del W, model
    search.OUT.mkdir(parents=True, exist_ok=True)
    (search.OUT / "inside.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, "output with known:", {q: round(x, 2) for q, x in v["rho_with_known"].items()})


if __name__ == "__main__":
    main()
