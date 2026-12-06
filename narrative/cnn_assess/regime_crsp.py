"""Part 9 (DESIGN.md): does OU's skill on CRSP move over time more than on the null? 5 December 2026.

  python narrative/cnn_assess/regime_crsp.py
Writes results/narrative/cnn_assess/regime_crsp.json (summaries only; the monthly series stays in outputs/).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import run  # noqa: E402
from power import rho  # noqa: E402


def acf(v, lag):
    v = np.asarray(v, float)
    return float(np.corrcoef(v[lag:], v[:-lag])[0, 1])


def main(arrays=None, tag="regime_crsp"):
    """arrays: {sample: (dscore, closure, y, mvr)} of development windows; default R3's CRSP windows."""
    rng = np.random.default_rng(0)
    out, series = {}, {}
    for smp in run.SAMPLES:
        if arrays is None:
            Z = np.load(run.PRIV / f"win_{smp}.npz", allow_pickle=True)
            dev = np.flatnonzero(Z["dev"])
            ds, c, y, mvr = Z["dscore"][dev], Z["closure"][dev], Z["y"][dev], Z["mvr"][dev]
        else:
            ds, c, y, mvr = arrays[smp]
        month = pd.to_datetime(ds).to_period("M").astype(str).to_numpy()
        mv = np.nanmean(np.asarray(mvr)[:, -20:].astype(float), 1)
        rows = []
        for m in np.unique(month):
            i = np.flatnonzero(month == m)
            if len(i) < 50:
                continue
            boot = [rho(c[j], y[j]) for j in (rng.choice(i, len(i)) for _ in range(200))]
            rows.append({"month": m, "n": len(i), "skill": rho(c[i], y[i]), "boot_sd": float(np.std(boot)),
                         "mvr": float(np.nanmean(mv[i]))})
        S = pd.DataFrame(rows)
        series[smp] = S
        sd, samp = float(S["skill"].std()), float(np.sqrt((S["boot_sd"] ** 2).mean()))
        out[smp] = {"months": int(len(S)), "windows_per_month_median": float(S["n"].median()),
                    "skill_mean": float(S["skill"].mean()), "skill_sd": sd, "sampling_sd": samp,
                    "extra_sd": float(np.sqrt(max(sd ** 2 - samp ** 2, 0))),
                    "acf1": acf(S["skill"], 1), "acf12": acf(S["skill"], 12),
                    "skill_with_market_channel": rho(S["skill"], S["mvr"])}
    J = series["real"].merge(series["sign_flip"], on="month", suffixes=("_real", "_null"))
    out["real_minus_null_monthly"] = {"sd": float((J["skill_real"] - J["skill_null"]).std()),
                                      "acf1": acf(J["skill_real"] - J["skill_null"], 1),
                                      "corr_real_null": float(np.corrcoef(J["skill_real"], J["skill_null"])[0, 1])}
    pd.concat(series, names=["sample"]).to_csv(run.PRIV / f"{tag}_monthly.csv")     # private
    (run.RES / f"{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def stocks():
    """Part 9b: OU's skill per stock in even and odd years, and its persistence over stocks."""
    rng = np.random.default_rng(0)
    halves = {}
    for smp in run.SAMPLES:
        Z = np.load(run.PRIV / f"win_{smp}.npz", allow_pickle=True)
        dev = np.flatnonzero(Z["dev"])
        odd = pd.to_datetime(Z["dscore"][dev]).year.to_numpy() % 2 == 1
        sid, c, y = Z["sid"][dev], Z["closure"][dev], Z["y"][dev]
        rows = {}
        for q in np.unique(sid):
            i = sid == q
            e, o = np.flatnonzero(i & ~odd), np.flatnonzero(i & odd)
            if len(e) >= 20 and len(o) >= 20:
                rows[int(q)] = (rho(c[e], y[e]), rho(c[o], y[o]))
        halves[smp] = rows
    common = sorted(set(halves["real"]) & set(halves["sign_flip"]))
    A = {s: np.array([halves[s][q] for q in common]) for s in run.SAMPLES}
    pt = {s: rho(A[s][:, 0], A[s][:, 1]) for s in run.SAMPLES}
    d = []
    for _ in range(1000):
        i = rng.choice(len(common), len(common))
        d.append(rho(A["real"][i, 0], A["real"][i, 1]) - rho(A["sign_flip"][i, 0], A["sign_flip"][i, 1]))
    out = {"stocks": len(common), "persistence_real": pt["real"], "persistence_null": pt["sign_flip"],
           "real_minus_null": pt["real"] - pt["sign_flip"], "ci90": [float(np.percentile(d, 5)), float(np.percentile(d, 95))],
           "skill_sd_over_stocks_real": float(A["real"].std()), "skill_sd_over_stocks_null": float(A["sign_flip"].std())}
    (run.RES / "regime_crsp_stocks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def unscreened():
    """Part 9d: part 9's month check on 126 day windows with no screen (explore_t2.build, cached privately)."""
    sys.path.insert(0, str(HERE.parent / "cnn_crsp"))
    import build2 as b2
    import explore_t2 as ex
    D = b2.load_inputs()
    arr = {}
    for smp in run.SAMPLES:
        Z = ex.build(dict(ex.BASE, screen="none"), smp, D)
        d = np.flatnonzero(Z["dev"])
        arr[smp] = (Z["dscore"][d], Z["closure"][d], Z["y"][d], Z["mvr"][d])
        print(smp, "development windows", len(d), flush=True)
        del Z
    main(arr, tag="regime_crsp_N126_H10_none")


if __name__ == "__main__":
    if "stocks" in sys.argv:
        stocks()
    elif "unscreened" in sys.argv:
        unscreened()
    else:
        main()
