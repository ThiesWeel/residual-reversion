"""After confirmation 2 of try 12 (SEARCH.md): what the real trained CNN knows that the null trained one does not, a
check with whole periods drawn, and whether the judge helps OU pick windows. Descriptive, on the late windows.
5 December 2026.

  python narrative/cnn_assess/late_inside.py

Reads the late windows (outputs/narrative/cnn_assess/win_late_<SAMPLE>.npz) and the five seeds' predictions
(outputs/narrative/cnn_assess/search/late_preds_cnn_seed<s>.npz). Writes aggregates only to
results/narrative/cnn_assess/search/late_inside.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402
from search import OUT, rho  # noqa: E402

SAMPLES = run.SAMPLES


def z(v):
    return (v - v.mean()) / v.std()


def load():
    P = [dict(np.load(run.PRIV / "search" / f"late_preds_cnn_seed{s}.npz")) for s in range(5)]
    D = {}
    for s in SAMPLES:
        Z = np.load(run.PRIV / f"win_late_{s}.npz", allow_pickle=True)
        assert np.array_equal(Z["a"], P[0][f"{s}_late_a"])
        W = run.load(f"late_{s}", False)
        Xc = W["X"]
        sp = Xc[:, 0, :]                                  # demeaned spread, in units of sigma_pre
        mv = Xc[:, 1, :]                                  # daily moves
        last = sp[:, -1]
        mv5 = mv[:, -5:].sum(1)
        D[s] = {"a": Z["a"].astype(float), "y": Z["y"].astype(float), "closure": Z["closure"].astype(float),
                "month": Z["dscore"].astype("datetime64[M]"),
                "R": np.mean([z(p[f"real_model_on_{s}_late"]) for p in P], 0),
                "N": np.mean([z(p[f"sign_flip_model_on_{s}_late"]) for p in P], 0),
                "known": {"closure": Z["closure"].astype(float), "gap": W["C"][:, 4], "phi": W["C"][:, 0],
                          "trend_abs_t": W["tabs"].astype(float), "drift_sd": W["drift_sd"].astype(float),
                          "log_sigma_pre": np.log(W["sig_pre"].astype(float)),
                          "spread_last_signed": last, "move_last_signed": mv[:, -1],
                          "moves_last5_toward_mean": -np.sign(last) * mv5,
                          "move_last_toward_mean": -np.sign(last) * mv[:, -1],
                          "abs_moves_last5": np.abs(mv[:, -5:]).sum(1), "mvr_last": Xc[:, 2, -1],
                          **sign_structure(mv)}}
        del Xc, W, Z
    return D


def sign_structure(mv: np.ndarray) -> dict:
    """What the sign flip destroys, per window over the fit days: lag one autocorrelation of the daily moves (all fit
    days and the last 40), the 5 day variance ratio, and the leverage effect corr(move_t, |move_t+1|)."""
    def acf1(m):
        m = m - m.mean(1, keepdims=True)
        return (m[:, 1:] * m[:, :-1]).sum(1) / np.maximum((m * m).sum(1), 1e-12)
    L = mv.shape[1] // 5 * 5
    s5 = mv[:, -L:].reshape(len(mv), -1, 5).sum(2)
    vr5 = s5.var(1) / np.maximum(5 * mv.var(1), 1e-12)
    x, y = mv[:, :-1] - mv[:, :-1].mean(1, keepdims=True), np.abs(mv[:, 1:])
    y = y - y.mean(1, keepdims=True)
    lev = (x * y).sum(1) / np.maximum(np.sqrt((x * x).sum(1) * (y * y).sum(1)), 1e-12)
    return {"acf1_moves": acf1(mv), "acf1_moves_last40": acf1(mv[:, -40:]), "vr5": vr5, "leverage": lev}


def stats(D, idx):
    r = {(m, s): rho(D[s][m][idx[s]], D[s]["a"][idx[s]]) for m in ("R", "N") for s in SAMPLES}
    d = r[("R", "real")] - r[("N", "real")]
    return {"d_on_real": d, "second_difference": d - (r[("R", "sign_flip")] - r[("N", "sign_flip")])}


def period_boot(D, B=1000, block=12):
    """Moving blocks of 12 months of scoring dates, the same months for both arms."""
    months = np.unique(np.concatenate([D[s]["month"] for s in SAMPLES]))
    by = {s: {m: np.flatnonzero(D[s]["month"] == m) for m in months} for s in SAMPLES}
    rng = np.random.default_rng(0)
    nb = int(np.ceil(len(months) / block))
    draws = []
    for _ in range(B):
        st = rng.integers(0, len(months) - block + 1, nb)
        ms = np.concatenate([months[k:k + block] for k in st])
        idx = {s: np.concatenate([by[s][m] for m in ms]) for s in SAMPLES}
        draws.append(stats(D, idx))
    return {k: [float(np.percentile([x[k] for x in draws], 5)), float(np.percentile([x[k] for x in draws], 95))]
            for k in ("d_on_real", "second_difference")}, len(months)


def what_it_adds(D):
    """The real ensemble minus the null ensemble (z scores): what it moves with, on each arm."""
    out = {}
    for s in SAMPLES:
        diff = D[s]["R"] - D[s]["N"]
        out[s] = {"diff_with_a": rho(diff, D[s]["a"]),
                  **{f"diff_with_{k}": rho(diff, v) for k, v in D[s]["known"].items()},
                  **{f"a_with_{k}": rho(D[s]["a"], v) for k, v in D[s]["known"].items()}}
        from sklearn.linear_model import LinearRegression
        from scipy.stats import rankdata
        K = np.column_stack([rankdata(v) for v in D[s]["known"].values()])
        out[s]["diff_r2_on_known_ranks"] = float(LinearRegression().fit(K, rankdata(diff)).score(K, rankdata(diff)))
    return out


def edge_by_bins(D, key="moves_last5_toward_mean", q=5):
    """d on real within fifths of one known quantity (cuts from the real windows), with the null arm alongside."""
    cuts = np.quantile(D["real"]["known"][key], np.linspace(0, 1, q + 1)[1:-1])
    out = []
    for b in range(q):
        idx = {s: np.flatnonzero(np.searchsorted(cuts, D[s]["known"][key]) == b) for s in SAMPLES}
        st = stats(D, idx)
        out.append({"fifth": b + 1, "n_real": int(len(idx["real"])), **{k: float(v) for k, v in st.items()},
                    "R_on_real": rho(D["real"]["R"][idx["real"]], D["real"]["a"][idx["real"]]),
                    "N_on_real": rho(D["real"]["N"][idx["real"]], D["real"]["a"][idx["real"]])})
    return out


def selection(D):
    """OU's skill (rank correlation of its predicted closure with the realised one) on the half of the windows each
    ensemble rates best (lowest predicted error), and on all windows."""
    out = {}
    for s in SAMPLES:
        c, y = D[s]["closure"], D[s]["y"]
        out[s] = {"all": rho(c, y)}
        for m in ("R", "N"):
            best = D[s][m] <= np.median(D[s][m])
            out[s][f"best_half_by_{m}"] = rho(c[best], y[best])
    return out


def main():
    D = load()
    res = {"point": stats(D, {s: np.arange(len(D[s]["a"])) for s in SAMPLES})}
    res["period_boot_ci90"], res["n_months"] = period_boot(D)
    res["what_it_adds"] = what_it_adds(D)
    W = res["what_it_adds"]["real"]
    top = sorted([k for k in D["real"]["known"]], key=lambda k: -abs(W[f"diff_with_{k}"]))[0]
    res["edge_by_bins_of"] = top
    res["edge_by_bins"] = edge_by_bins(D, top)
    res["selection"] = selection(D)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "late_inside.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
