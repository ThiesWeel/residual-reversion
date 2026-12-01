"""The CNN on CRSP residual spreads, second design (DESIGN.md): windows, filters, screen, target, inputs, model.
Written by Claude, 1 December 2026. Pure functions; the CRSP specific reading is in build2.py and context2.py.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cnnlib as cl  # noqa: E402  (stretches, transform, the cnn_oos import)

oos = cl.oos
N, STEP, PRE, JUMP_K, CTX_WIN = 126, 10, 252, 8.0, 20
PHI_CLIP = (0.01, 0.999)
TRAIN_END, VAL_START, VAL_END, TEST_START = (np.datetime64(d) for d in ("2014-12-31", "2015-01-01", "2018-12-31", "2019-01-01"))
PRIVATE = cl.PRIVATE / "v2"
RES = cl.RES / "v2"
INPUTS = {"vol": 3, "shape": 3, "nomkt": 2}
CTX = ["ctx_turnover", "ctx_caprank", "ctx_dispersion"]
FEATS = ["phi", "hit_rate", "zero_crossings", "tabs"]


def tau_of(phi):
    phi = np.asarray(phi, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((phi > 0) & (phi < 1), -1.0 / np.log(phi), np.inf)


def half_life(phi):
    return tau_of(phi) * np.log(2)


def screen(phi, which: str) -> np.ndarray:
    hl, tau = half_life(phi), tau_of(phi)
    if which == "hl10":
        return (hl < 10) & (hl >= 1)
    if which == "al":
        return (tau < 30) & (hl >= 1)
    raise ValueError(which)


def crps_gauss(e, s):
    return oos._crps_gauss(e, s)


def window_block(x: np.ndarray, starts: np.ndarray, H: int) -> dict:
    """Everything of the windows starting at `starts` (indices into the stretch's daily moves x, each >= PRE) that
    depends on the spread alone: filter, fit, target, Baseline 1, features, trend, and the raw fit day inputs."""
    M = N - H
    X = np.cumsum(x)
    W = X[starts[:, None] + np.arange(N)[None, :]]
    Wf = W[:, :M]
    sig = x[starts[:, None] - PRE + np.arange(PRE)[None, :]].std(1, ddof=1)
    fm = x[starts[:, None] + np.arange(M)[None, :]]                      # the fit days' moves (incl. into day 1)
    jump_ok = np.abs(fm).max(1) <= JUMP_K * sig
    Y = W - Wf.mean(1)[:, None]
    y0, y1 = Y[:, :M - 1], Y[:, 1:M]
    d0 = np.sum(y0 ** 2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.clip(np.sum(y0 * y1, 1) / d0, *PHI_CLIP)
    ein_ou, ein_rw = y1 - phi[:, None] * y0, y1 - y0
    s_ou, s_rw = np.sqrt((ein_ou ** 2).mean(1)), np.sqrt((ein_rw ** 2).mean(1))
    e_ou = Y[:, M:] - phi[:, None] * Y[:, M - 1:N - 1]
    e_rw = Y[:, M:] - Y[:, M - 1:N - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 1 - crps_gauss(e_ou, s_ou[:, None]).sum(1) / crps_gauss(e_rw, s_rw[:, None]).sum(1)
        b1 = 1 - crps_gauss(ein_ou, s_ou[:, None]).sum(1) / crps_gauss(ein_rw, s_rw[:, None]).sum(1)
    Yin = Y[:, :M]
    hit = np.mean(np.abs(Yin[:, 1:]) < np.abs(Yin[:, :-1]), 1)
    zero = np.sum(np.diff(np.sign(Yin), axis=1) != 0, 1).astype(float)
    Tc = np.arange(M, dtype=float) - (M - 1) / 2.0
    den = np.sum(Tc ** 2)
    slope = Wf @ Tc / den
    R = Wf - Wf.mean(1)[:, None] - slope[:, None] * Tc[None, :]
    sse = np.sum(R ** 2, 1)
    sd_moves = np.diff(Wf, axis=1).std(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(sse > 0, slope / np.sqrt(sse / (M - 2) / den), 0.0)
        drift_sd = np.where(sd_moves > 0, np.abs(slope) * M / sd_moves, np.nan)
    ok = (d0 >= 1e-14) & (s_ou > 0) & (s_rw > 0) & np.isfinite(y) & (sig > 0)
    return {"jump_ok": jump_ok, "ok": ok, "phi": phi, "y": y, "b1": b1, "hit_rate": hit, "zero_crossings": zero,
            "tabs": np.abs(tstat), "drift_sd": drift_sd, "sig_pre": sig, "Wf": Wf.astype(np.float32)}


def context_block(g0: np.ndarray, M: int, mvol, disp, turn_col, caprank_col) -> dict:
    """Market volatility ratio channel and the three context scalars, from global day indices g0 (window day 1).
    Uses days g0 - 252 .. g0 + M - 1 only."""
    pre = g0[:, None] - PRE + np.arange(PRE)[None, :]
    fit = g0[:, None] + np.arange(M)[None, :]
    last20 = g0[:, None] + M - CTX_WIN + np.arange(CTX_WIN)[None, :]
    import warnings
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mv_ratio = mvol[fit] / np.nanmean(mvol[pre], 1)[:, None]
        out = {"mvr": mv_ratio.astype(np.float32)}
        if turn_col is not None:
            out["ctx_turnover"] = np.log(np.nanmean(turn_col[last20], 1) / np.nanmean(turn_col[pre], 1))
            out["ctx_caprank"] = caprank_col[g0 + M - 1].astype(float)
            out["ctx_dispersion"] = np.log(np.nanmean(disp[last20], 1) / np.nanmean(disp[pre], 1))
    return out


def starts_of(L: int) -> np.ndarray:
    s = np.arange(0, L - N + 1, STEP)
    return s[s >= PRE]


def stock_split(ids, seed: int = 42) -> dict:
    """PERMNO -> 'train' / 'val' / 'test' (sorted unique ids, shuffled with seed 42, 80/10/10), as cnnlib.split_of."""
    u = np.unique(ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    n = len(u)
    out = {}
    for i, p in enumerate(u):
        out[int(p)] = "train" if i < int(0.8 * n) else ("val" if i < int(0.9 * n) else "test")
    return out


def part_of(stock_part: np.ndarray, d1: np.ndarray, dscore: np.ndarray, dlast: np.ndarray) -> np.ndarray:
    """train / val / test / unused per window from its stock's part and its dates (DESIGN.md, Split)."""
    out = np.full(len(stock_part), "unused", dtype=object)
    out[(stock_part == "train") & (dlast <= TRAIN_END)] = "train"
    out[(stock_part == "val") & (dscore >= VAL_START) & (dlast <= VAL_END)] = "val"
    out[(stock_part == "test") & (dscore >= TEST_START)] = "test"
    return out


def standardize(C: np.ndarray, train_rows: np.ndarray, clip: float = 5.0):
    """Each column with the training rows' mean and sd only, clipped at +/- clip sd; non finite -> 0 (the mean)."""
    mu = np.nanmean(C[train_rows], 0)
    sd = np.nanstd(C[train_rows], 0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.clip((C - mu) / sd, -clip, clip)
    return np.where(np.isfinite(Z), Z, 0.0).astype(np.float32), mu, sd


def channels(Wf, sig, mvr, kind: str):
    """Input channels (torch tensors or numpy arrays), per batch: (B, M) raw fit day spreads, (B,) sigma_pre,
    (B, M) market volatility ratio -> (B, C, M)."""
    try:
        import torch
        is_t = isinstance(Wf, torch.Tensor)
    except ImportError:
        is_t = False
    xp = torch if is_t else np
    mean = Wf.mean(1, keepdims=True) if not is_t else Wf.mean(1, keepdim=True)
    if kind == "shape":
        sd = Wf.std(1, keepdims=True) if not is_t else Wf.std(1, keepdim=True, correction=0)
        z = (Wf - mean) / xp.where(sd > 1e-12, sd, xp.ones_like(sd))
        dz = xp.zeros_like(z)
        dz[:, 1:] = z[:, 1:] - z[:, :-1]
        parts = [z, dz, dz * dz]
    else:
        s = sig[:, None]
        a = (Wf - mean) / s
        d = xp.zeros_like(a)
        d[:, 1:] = (Wf[:, 1:] - Wf[:, :-1]) / s
        parts = [a, d] if kind == "nomkt" else [a, d, mvr]
    return xp.stack(parts, 1) if not is_t else torch.stack(parts, dim=1)


def make_cnn(in_ch: int = 3, n_ctx: int = 0):
    """Phase3CNN (the PoC's), adapted only as the inputs require: in_ch input channels, n_ctx scalars concatenated
    with the 128 pooled features before the head."""
    import torch
    import torch.nn as nn

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.convs = nn.Sequential(
                nn.Conv1d(in_ch, 32, kernel_size=4, padding="same"), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=8, padding="same"), nn.BatchNorm1d(64), nn.ReLU(),
                nn.Conv1d(64, 128, kernel_size=16, padding="same"), nn.BatchNorm1d(128), nn.ReLU(),
                nn.Conv1d(128, 128, kernel_size=8, padding="same", dilation=2), nn.BatchNorm1d(128), nn.ReLU(),
            )
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.flat = nn.Flatten()
            self.head = nn.Sequential(nn.Linear(128 + n_ctx, 64), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x, ctx=None):
            h = self.flat(self.pool(self.convs(x)))
            if n_ctx:
                h = torch.cat([h, ctx], 1)
            return self.head(h).squeeze(-1)

    return CNN()
