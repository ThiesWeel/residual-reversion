"""Shared pieces of the CNN on CRSP residual spreads (DESIGN.md). Written by Claude, 30 November 2026.

The window fit, target, input and baselines are imported from narrative/cnn_oos/build.py (run 1's constants),
which is not changed. Private outputs (CRSP derived, per window): outputs/narrative/cnn_crsp/<source>/.
Aggregates: results/narrative/cnn_crsp/.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(ROOT)]
PRIVATE = ROOT / "outputs" / "narrative" / "cnn_crsp"
RES = ROOT / "results" / "narrative" / "cnn_crsp"

_spec = importlib.util.spec_from_file_location("oos_build", HERE.parent / "cnn_oos" / "build.py")
oos = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oos)                    # v1_fit, v3_fit, zscore_inputs with run 1's constants
N, M = oos.N, oos.M                              # 126, 106
STEP, V3_PRE, MIN_STRETCH = 5, 756, 126
FEATS = ["phi_clipped", "hit_rate", "zero_crossings", "trend_tstat_abs"]
SAMPLES = ("real", "sign_flip", "drift", "block")
CODES = {"real": 0, "sign_flip": 1, "drift": 2, "block": 3}
TRAIN_END, VAL_START, VAL_END, TEST_START = (np.datetime64(d) for d in ("2014-12-31", "2015-01-01", "2018-12-31", "2019-01-01"))


def stretches(finite: np.ndarray):
    """(start, length) of the runs of True of a 1d bool array with length >= MIN_STRETCH."""
    e = np.diff(np.r_[0, finite.astype(np.int8), 0])
    s, t = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
    keep = (t - s) >= MIN_STRETCH
    return list(zip(s[keep], (t - s)[keep]))


def n_windows(length: int) -> int:
    return (length - N) // STEP + 1


def transform(inc: np.ndarray, sample: str, key) -> np.ndarray:
    """The increments of one stretch under a sample: real, sign flip, drift preserving or 5 day block sign flip."""
    if sample == "real":
        return inc
    rng = np.random.default_rng([CODES[sample], *key])
    if sample == "sign_flip":
        return inc * np.where(rng.random(len(inc)) < 0.5, -1.0, 1.0)
    if sample == "block":
        s = np.where(rng.random(len(inc) // 5 + 1) < 0.5, -1.0, 1.0)
        return inc * np.repeat(s, 5)[:len(inc)]
    if sample == "drift":
        import pandas as pd
        mu = pd.Series(inc).rolling(252, center=True, min_periods=126).mean().bfill().ffill().values
        return mu + np.where(rng.random(len(inc)) < 0.5, -1.0, 1.0) * (inc - mu)
    raise ValueError(sample)


def stretch_windows(X: np.ndarray, dates: np.ndarray) -> dict:
    """Windows of one cumulated stretch X (its own index 0..L-1): the V1 and V3 fits, targets, features, trend."""
    starts = np.arange(0, len(X) - N + 1, STEP)
    W = X[starts[:, None] + np.arange(N)[None, :]]
    f1 = oos.v1_fit(W)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = np.where(starts >= V3_PRE, (X[starts] - X[np.maximum(starts - V3_PRE, 0)]) / V3_PRE, np.nan)
    f3 = oos.v3_fit(W, mu)
    sd = np.diff(W[:, :M], axis=1).std(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        drift_sd = np.where(sd > 0, np.abs(f1["slope"]) * M / sd, np.nan)
    return {"d107": dates[starts + M], "d126": dates[starts + N - 1], "X": oos.zscore_inputs(W),
            "v1_mae": f1["mae"], "v1_inwin": f1["inwin"], "v1_ok": f1["ok"],
            "v3_mae": f3["mae"], "v3_inwin": f3["inwin"], "v3_ok": f3["ok"],
            "phi_clipped": f1["phi"], "hit_rate": f1["hit_rate"], "zero_crossings": f1["zero_crossings"].astype(float),
            "trend_tstat_abs": np.abs(f1["trend_tstat"]), "drift_sd": drift_sd}


def split_of(ids: np.ndarray, d107: np.ndarray, d126: np.ndarray, seed: int = 42) -> np.ndarray:
    """train / val / test / unused per window: 80/10/10 by stock (seed 42), then the dates of DESIGN.md."""
    u = np.unique(ids)                                      # sorted
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    n = len(u)
    tr, va = set(u[:int(0.8 * n)]), set(u[int(0.8 * n):int(0.9 * n)])
    in_tr, in_va = np.isin(ids, list(tr)), np.isin(ids, list(va))
    in_te = ~in_tr & ~in_va
    d107, d126 = d107.astype("datetime64[D]"), d126.astype("datetime64[D]")
    out = np.full(len(ids), "unused", dtype=object)
    out[in_tr & (d126 <= TRAIN_END)] = "train"
    out[in_va & (d107 >= VAL_START) & (d126 <= VAL_END)] = "val"
    out[in_te & (d107 >= TEST_START)] = "test"
    return out
