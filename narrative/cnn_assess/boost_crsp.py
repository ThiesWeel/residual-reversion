"""Part 8 (DESIGN.md): the boosting judge on CRSP, R3's development windows and folds. 5 December 2026.

  python narrative/cnn_assess/boost_crsp.py

Writes results/narrative/cnn_assess/boost_crsp.json (per fold rank correlations and intervals; aggregates only).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import run  # noqa: E402
from regime_control import interval  # noqa: E402
from power import rho  # noqa: E402

SETS = ("ou", "market", "all")


def features(Z) -> dict:
    mv = np.nan_to_num(Z["mvr"].astype(float), nan=1.0)
    market = np.column_stack([mv[:, -5:].mean(1), mv[:, -20:].mean(1), mv.mean(1), Z["closure"]])
    bch = np.nanmean(Z["Bch"][:, :, -20:].astype(float), 2)
    return {"ou": Z["C"].astype(float), "market": market,
            "all": np.column_stack([market, Z["A"], Z["B"], bch, Z["C"]]).astype(float)}


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    fold = run.folds()
    res = {s: {k: [] for k in SETS} for s in run.SAMPLES}
    for smp in run.SAMPLES:
        Z = np.load(run.PRIV / f"win_{smp}.npz", allow_pickle=True)
        F, a, sid = features(Z), Z["a"], Z["sid"]
        dev = np.flatnonzero(Z["dev"])
        fk = np.array([fold.get(int(x), -1) for x in sid[dev]])
        for k in range(5):
            ev, tr = dev[fk == k], dev[(fk != k) & (fk >= 0)]
            lo, hi = np.percentile(a[tr], [1, 99])
            for name in SETS:
                X = np.where(np.isfinite(F[name]), F[name], np.nan)
                m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
                m.fit(X[tr], np.clip(a[tr], lo, hi))
                res[smp][name].append(rho(m.predict(X[ev]), a[ev]))
            print(smp, k, {n: round(res[smp][n][-1], 4) for n in SETS}, flush=True)
    out = {"folds": res}
    for name in SETS:
        d = np.array(res["real"][name]) - np.array(res["sign_flip"][name])
        out[name] = {"real": interval(res["real"][name]), "null": interval(res["sign_flip"][name]),
                     "real_minus_null": interval(d)}
    g = (np.array(res["real"]["all"]) - np.array(res["sign_flip"]["all"])) - (np.array(res["real"]["ou"]) - np.array(res["sign_flip"]["ou"]))
    out["all_minus_ou"] = interval(g)
    out["counts"] = bool(out["all"]["real_minus_null"][1] > 0 and out["all_minus_ou"][1] > 0)
    (run.RES / "boost_crsp.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in (*SETS, "all_minus_ou", "counts")}, indent=1))


def unscreened():
    """Part 10: the same judge on the 126 day windows with no screen."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    sys.path.insert(0, str(HERE.parent / "cnn_crsp"))
    import cnn2lib as c2
    import explore_t2 as ex
    E = c2.PRIVATE / "explore"
    Z = {s: dict(np.load(E / f"N126_H10_none_{s}.npz", allow_pickle=True)) for s in run.SAMPLES}
    fold = ex.folds_of({s: {"sid": Z[s]["sid"], "dev": Z[s]["dev"]} for s in run.SAMPLES})
    res = {s: {k: [] for k in SETS} for s in run.SAMPLES}
    for smp in run.SAMPLES:
        W = Z[smp]
        mv = np.nan_to_num(W["mvr"].astype(float), nan=1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            hl = np.log(np.clip(-np.log(2) / np.log(np.clip(W["phi"], 1e-6, 1 - 1e-6)), 0.1, 1e4))
        ou = np.column_stack([W["phi"], hl, W["hit_rate"], W["zero_crossings"], W["tabs"], W["drift_sd"], W["gap"],
                              W["closure"], np.log(W["sig_pre"])]).astype(float)
        market = np.column_stack([mv[:, -5:].mean(1), mv[:, -20:].mean(1), mv.mean(1), W["closure"]])
        ctx = np.column_stack([W["ctx_turnover"], W["ctx_caprank"], W["ctx_dispersion"]]).astype(float)
        F = {"ou": ou, "market": market, "all": np.column_stack([market, ou, ctx])}
        a = np.abs(W["y"] - W["closure"])
        dev = np.flatnonzero(W["dev"])
        fk = np.array([fold.get(int(x), -1) for x in W["sid"][dev]])
        for k in range(5):
            ev, tr = dev[fk == k], dev[(fk != k) & (fk >= 0)]
            lo, hi = np.percentile(a[tr], [1, 99])
            for name in SETS:
                X = np.where(np.isfinite(F[name]), F[name], np.nan)
                m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
                m.fit(X[tr], np.clip(a[tr], lo, hi))
                res[smp][name].append(rho(m.predict(X[ev]), a[ev]))
            print(smp, k, len(tr), len(ev), {n: round(res[smp][n][-1], 4) for n in SETS}, flush=True)
    out = {"folds": res}
    for name in SETS:
        d = np.array(res["real"][name]) - np.array(res["sign_flip"][name])
        out[name] = {"real": interval(res["real"][name]), "null": interval(res["sign_flip"][name]),
                     "real_minus_null": interval(d)}
    g = (np.array(res["real"]["all"]) - np.array(res["sign_flip"]["all"])) - (np.array(res["real"]["ou"]) - np.array(res["sign_flip"]["ou"]))
    out["all_minus_ou"] = interval(g)
    out["counts"] = bool(out["all"]["real_minus_null"][1] > 0 and out["all_minus_ou"][1] > 0)
    (run.RES / "boost_crsp_unscreened.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in (*SETS, "all_minus_ou", "counts")}, indent=1))


if __name__ == "__main__":
    unscreened() if "unscreened" in sys.argv else main()
