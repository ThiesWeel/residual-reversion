"""Windows of the assessment design (DESIGN.md) for one sample. 4 December 2026.

  python narrative/cnn_assess/build.py SAMPLE        SAMPLE: real | sign_flip

The windows are exactly those of the old pick (CNN screen_al): this reads explore_t2's cache
outputs/narrative/cnn_crsp/v2/explore/N126_H10_al_<SAMPLE>.npz (development and test windows; the spread, the closure
target y, OU's predicted closure and the old features) and adds:
  a       the target, OU's closure error |y - closure|
  C       10 scalars of the OU fit, from the fit day spread of this sample (flipped in the null)
  A       6 scalars outside the OU model at the last fit day (environment/e1_features.py; real data in both arms)
  B       11 scalars of the residualization at the last fit day (features.py; real data in both arms)
  Bch     2 channels of the residualization over the fit days (features.py)
Writes outputs/narrative/cnn_assess/win_<SAMPLE>.npz (private, CRSP derived).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]
import cnn2lib as c2  # noqa: E402

PRIV = ROOT / "outputs" / "narrative" / "cnn_assess"
CACHE = ROOT / "outputs" / "narrative" / "cnn_crsp" / "v2" / "explore"
ENV = ROOT / "outputs" / "crsp" / "environment"
N, H = 126, 10
M = N - H
LAST = 40

A_NAMES = ["log_rv21", "log_turn5", "log_spread5", "log_amihud21", "corr21", "disp21"]
B_NAMES = ["s50_b1", "s50_b2", "s50_b3", "s50_b4", "s50_b5", "top18", "mismatch", "r2f", "ldrift", "leak", "rescorr20"]
C_NAMES = ["phi", "log_half_life", "se_phi", "ou_share", "gap", "closure", "phi_last40_minus_phi", "hit_rate",
           "zero_crossings", "tabs"]
BCH_NAMES = ["s20", "drift20"]


def ar1(Y0: np.ndarray, Y1: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(np.sum(Y0 * Y1, 1) / np.sum(Y0 ** 2, 1), *c2.PHI_CLIP)


def ou_scalars(Wf: np.ndarray, gap: np.ndarray, closure: np.ndarray, hit, zero, tabs) -> tuple:
    """The C scalars from the fit day spread Wf (n, M), as cnn2lib.window_block fits it (demeaned, no intercept)."""
    Wf = Wf.astype(np.float64)
    Y = Wf - Wf.mean(1)[:, None]
    y0, y1 = Y[:, :-1], Y[:, 1:]
    phi = ar1(y0, y1)
    e = y1 - phi[:, None] * y0
    sse, d0 = np.sum(e ** 2, 1), np.sum(y0 ** 2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(sse / (y0.shape[1] - 1)) / np.sqrt(d0)
        share = 1 - sse / np.sum((y1 - y0) ** 2, 1)
    phi40 = ar1(Y[:, -LAST:-1], Y[:, -LAST + 1:])
    C = np.column_stack([phi, np.log(c2.half_life(phi)), se, share, gap, closure, phi40 - phi, hit, zero, tabs])
    return C, phi


def positive_log(v):
    v = np.asarray(v, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, np.log(v), np.nan)


def build(sample: str, src: str = None, dst: str = None) -> dict:
    """src, dst: other cache and output file names (the search's holdout, holdout.py); default R3's windows."""
    W = dict(np.load(CACHE / (src or f"N126_H10_al_{sample}.npz"), allow_pickle=True))
    ax = np.load(ROOT / "outputs" / "narrative" / "cnn_crsp" / "v2" / "axes.npz")
    dates, perm = ax["dates"], ax["permnos"]
    g0 = np.searchsorted(dates, W["d1"].astype("datetime64[D]"))
    assert np.array_equal(dates[g0], W["d1"].astype("datetime64[D]"))
    order = np.argsort(perm)
    j = order[np.searchsorted(perm[order], W["sid"].astype(np.int64))]
    assert np.array_equal(perm[j], W["sid"].astype(np.int64))
    gl = g0 + M - 1                                            # the last fit day

    C, phi = ou_scalars(W["Wf"], W["gap"], W["closure"], W["hit_rate"], W["zero_crossings"], W["tabs"])
    assert np.allclose(phi, W["phi"], atol=1e-6), "phi differs from the cache"

    feat = {n: np.load(ENV / f"feat_{n}.npy", mmap_mode="r") for n in ("rv21", "turn5", "spread5", "amihud21", "corr21")}
    disp = pd.read_csv(ENV / "market.csv", index_col=0)["disp21"].to_numpy()
    assert len(disp) == len(dates)
    # e1 stores turn5 and amihud21 as logs already (envlib.stock_features); rv21 and spread5 are levels
    A = np.column_stack([positive_log(feat["rv21"][gl, j]), feat["turn5"][gl, j].astype(np.float64),
                         positive_log(feat["spread5"][gl, j]), feat["amihud21"][gl, j].astype(np.float64),
                         feat["corr21"][gl, j].astype(np.float64), disp[gl]])

    mk = np.load(PRIV / "market_B.npz", allow_pickle=True)
    assert np.array_equal(mk["dates"].astype("datetime64[D]"), dates)
    per = {n: np.load(PRIV / f"{n}.npy", mmap_mode="r") for n in ("r2f", "ldrift", "leak")}
    blocks = [mk["s50"][gl - 50 * (4 - b)] for b in range(5)]
    B = np.column_stack([*blocks, mk["top18"][gl], mk["mismatch"][gl], per["r2f"][gl, j], per["ldrift"][gl, j],
                         per["leak"][gl, j], mk["rescorr20"][gl]])
    fit = g0[:, None] + np.arange(M)[None, :]
    Bch = np.stack([mk["s20"][fit], mk["drift20"][fit]], 1).astype(np.float32)

    out = {k: W[k] for k in ("sid", "stock_part", "d1", "dscore", "dlast", "dev", "part", "y", "closure", "sig_pre",
                             "Wf", "mvr", "tabs", "drift_sd")}
    out.update(a=np.abs(W["y"] - W["closure"]), A=A.astype(np.float32), B=B.astype(np.float32),
               C=C.astype(np.float32), Bch=Bch, A_names=A_NAMES, B_names=B_NAMES, C_names=C_NAMES, Bch_names=BCH_NAMES)
    PRIV.mkdir(parents=True, exist_ok=True)
    np.savez(PRIV / (dst or f"win_{sample}.npz"), **out)
    cover = {n: float(np.isfinite(v).mean()) for n, v in
             [*zip(A_NAMES, A.T), *zip(B_NAMES, B.T), *zip(C_NAMES, C.T), *zip(BCH_NAMES, Bch.transpose(1, 0, 2))]}
    print(sample, "windows", len(out["a"]), "dev", int(out["dev"].sum()), "test", int((out["part"] == "test").sum()))
    print("share finite:", {k: round(v, 3) for k, v in cover.items()})
    return out


if __name__ == "__main__":
    build(sys.argv[1])
