"""The CNN on an out-of-sample target: windows, inputs, targets, features and filters (DESIGN.md).

Written by Claude. Series from your PoC functions (narrative/poc_lib.py, poc_drift_null.stock_series);
the sign flip null from poc_beyond_window.flipped. Every 126 day window every 5 days is split into days
1 to 106 (input and fit) and days 107 to 126 (target).

Per window: the input (days 1 to 106 z-scored, float32); for V1 (and V2, same fit) and V3 the primary
target (relative MAE gain over the 20 one step forecasts of days 107 to 126) and the secondary target
(relative CRPS skill with sigmas frozen from days 1 to 106), and Baseline 1 (the same fit's in-window
gain on days 1 to 106); your four window features on days 1 to 106; the V2 filter on the real window and
on a matched simulated random walk; dates for the split.

  python narrative/cnn_oos/build.py [real|null|both] [--config narrative/cnn_oos/cnn_config.yaml] [--name NAME]
Writes windows_<sample>.npz to the run's private folder (run 1: outputs/narrative/cnn_oos/). Every setting comes
from the config (apply_config); the module defaults are run 1's.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
import poc_lib as pl  # noqa: E402

PRIVATE = HERE.parents[1] / "outputs" / "narrative" / "cnn_oos"
N, M, H = 126, 106, 20                     # window, fit days, target days
STEP = 5
PHI_CLIP = (0.01, 0.999)
V2_CAP, V2_PRE_MIN, V3_PRE = 0.20, 252, 756
V2_MULT, V2_HALF, V2_RATIO = 2.0, 53, 3.0
SIM_SEED, NULL_SEED = 7, 31_000
YEAR = 252                                 # trading days per year, to annualize the drift


def apply_config(cfg: dict):
    """Set every window, fit, filter and seed setting from a config (cnn_config.yaml)."""
    global N, M, H, STEP, PHI_CLIP, V2_CAP, V2_PRE_MIN, V3_PRE, V2_MULT, V2_HALF, V2_RATIO, SIM_SEED, NULL_SEED
    fixed = {"series": ["ff_portfolios", "ff5_stock_residuals"], "input_scaling": "zscore_input_days",
             "input_channels": ["zscore", "diff", "diff_squared"], "v1_detrend": "in_window_line",
             "target_primary": "rel_mae_gain", "target_secondary": "rel_crps_skill", "null_model": "sign_flip"}
    for k, v in fixed.items():
        if cfg[k] != v:
            raise ValueError(f"{k} = {cfg[k]} is not implemented (only {v})")
    N, M = cfg["window_days"], cfg["input_days"]
    H = N - M
    if cfg["target_days"] != H:
        raise ValueError("target_days must equal window_days - input_days")
    STEP, PHI_CLIP = cfg["window_step"], tuple(cfg["phi_clip"])
    V2_CAP, V2_MULT, V2_PRE_MIN = cfg["v2_drift_cap"], cfg["v2_drift_multiple"], cfg["v2_pre_min_days"]
    V2_HALF, V2_RATIO, SIM_SEED = cfg["v2_half_split"], cfg["v2_half_ratio_max"], cfg["v2_sim_seed"]
    V3_PRE, NULL_SEED = cfg["v3_pre_days"], cfg["null_seed_base"]


def _crps_gauss(e, s):
    z = e / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def _scores(Y_in: np.ndarray, Y_out_prev: np.ndarray, Y_out: np.ndarray, phi: np.ndarray) -> dict:
    """In-window gain on Y_in, and the primary and secondary targets on (Y_out_prev -> Y_out)."""
    y0, y1 = Y_in[:, :-1], Y_in[:, 1:]
    ein_ou, ein_rw = y1 - phi[:, None] * y0, y1 - y0
    m_rw, m_ou = np.abs(ein_rw).mean(1), np.abs(ein_ou).mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        inwin = np.where(m_rw > 1e-14, (m_rw - m_ou) / m_rw, 0.0)
    s_ou, s_rw = np.sqrt((ein_ou ** 2).mean(1)), np.sqrt((ein_rw ** 2).mean(1))
    e_ou, e_rw = Y_out - phi[:, None] * Y_out_prev, Y_out - Y_out_prev
    t_rw, t_ou = np.abs(e_rw).mean(1), np.abs(e_ou).mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mae = np.where(t_rw > 1e-14, (t_rw - t_ou) / t_rw, np.nan)
        crps = 1 - _crps_gauss(e_ou, s_ou[:, None]).sum(1) / _crps_gauss(e_rw, s_rw[:, None]).sum(1)
    return {"inwin": inwin, "mae": mae, "crps": crps}


def v1_fit(W: np.ndarray) -> dict:
    """The PoC fit on days 1 to 106 (line, demeaned residual, phi), frozen and extended over days 107 to 126."""
    Tc = np.arange(M, dtype=float) - (M - 1) / 2.0
    den = np.sum(Tc ** 2)
    c = W[:, :M].mean(1)
    slope = W[:, :M] @ Tc / den
    k = np.arange(N, dtype=float) - (M - 1) / 2.0
    line = c[:, None] + slope[:, None] * k[None, :]
    R = W - line
    resid_in = R[:, :M]
    sse = np.sum(resid_in ** 2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(sse > 0, slope / np.sqrt(sse / (M - 2) / den), 0.0)
    Y = R - resid_in.mean(1)[:, None]
    y0, y1 = Y[:, :M - 1], Y[:, 1:M]
    d0 = np.sum(y0 ** 2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.clip(np.sum(y0 * y1, 1) / d0, *PHI_CLIP)
    sc = _scores(Y[:, :M], Y[:, M - 1:N - 1], Y[:, M:], phi)
    Yin = Y[:, :M]
    zero = np.sum(np.diff(np.sign(Yin), axis=1) != 0, 1)
    hit = np.mean(np.abs(Yin[:, 1:]) < np.abs(Yin[:, :-1]), 1)
    return {**sc, "phi": phi, "slope": slope, "trend_tstat": tstat, "zero_crossings": zero, "hit_rate": hit,
            "ok": np.isfinite(W).all(1) & (d0 >= 1e-14)}


def v3_fit(W: np.ndarray, mu: np.ndarray) -> dict:
    """No in-window trend: remove the pre-window drift mu * k, demean on days 1 to 106, phi as in V1."""
    k = np.arange(N, dtype=float)
    Z = W - mu[:, None] * k[None, :]
    Y = Z - Z[:, :M].mean(1)[:, None]
    y0, y1 = Y[:, :M - 1], Y[:, 1:M]
    d0 = np.sum(y0 ** 2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.clip(np.sum(y0 * y1, 1) / d0, *PHI_CLIP)
    return {**_scores(Y[:, :M], Y[:, M - 1:N - 1], Y[:, M:], phi), "ok": np.isfinite(mu) & (d0 >= 1e-14)}


def _half_slopes(V: np.ndarray):
    out = []
    for a, b in ((0, V2_HALF), (V2_HALF, M)):
        t = np.arange(b - a, dtype=float)
        t -= t.mean()
        out.append(V[:, a:b] @ t / np.sum(t ** 2))
    return out


def v2_pass(V: np.ndarray, slope: np.ndarray, mu_pre: np.ndarray) -> np.ndarray:
    """The V2 filter on days 1 to 106: drift cap and consistent half slopes."""
    cap = np.minimum(V2_CAP, V2_MULT * np.abs(mu_pre) * YEAR)
    s1, s2 = _half_slopes(V)
    big, small = np.maximum(np.abs(s1), np.abs(s2)), np.minimum(np.abs(s1), np.abs(s2))
    with np.errstate(divide="ignore", invalid="ignore"):
        consistent = (np.sign(s1) == np.sign(s2)) & (big <= V2_RATIO * small)
    return np.isfinite(mu_pre) & (np.abs(slope) * YEAR <= cap) & consistent


def zscore_inputs(W: np.ndarray) -> np.ndarray:
    V = W[:, :M]
    sd = V.std(1, keepdims=True)
    return np.where(sd > 1e-12, (V - V.mean(1, keepdims=True)) / np.where(sd > 1e-12, sd, 1), 0.0).astype(np.float32)


def series_windows(ticker: str, X: pd.Series, kind: str, rng) -> dict:
    vals = X.values.astype(float)
    starts, W = pl.windows_of(vals, N, STEP)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu_pre = np.where(starts >= V2_PRE_MIN, (vals[starts] - vals[0]) / np.maximum(starts, 1), np.nan)
        mu_3y = np.where(starts >= V3_PRE, (vals[starts] - vals[np.maximum(starts - V3_PRE, 0)]) / V3_PRE, np.nan)
    f1 = v1_fit(W)
    f3 = v3_fit(W, mu_3y)
    p2 = v2_pass(W[:, :M], f1["slope"], mu_pre)
    sd = np.diff(W[:, :M], axis=1).std(1)
    sim = np.cumsum(rng.standard_normal((len(W), M)) * sd[:, None], axis=1)
    sim_slope = v1_fit(np.c_[sim, np.zeros((len(W), N - M))])["slope"]
    p2_rw = v2_pass(sim, sim_slope, mu_pre)
    idx = X.index
    return {"ticker": np.repeat(ticker, len(W)), "kind": np.repeat(kind, len(W)), "start": idx[starts].values,
            "d107": idx[starts + M].values, "d126": idx[starts + N - 1].values,
            "mid": idx[np.minimum((2 * starts + N) // 2, len(X) - 1)].values, "X": zscore_inputs(W),
            "v1_mae": f1["mae"], "v1_crps": f1["crps"], "v1_inwin": f1["inwin"], "v1_ok": f1["ok"],
            "v3_mae": f3["mae"], "v3_crps": f3["crps"], "v3_inwin": f3["inwin"], "v3_ok": f3["ok"],
            "v2_pass": p2 & f1["ok"], "v2_rw_pass": p2_rw, "v2_has_history": np.isfinite(mu_pre),
            "phi_clipped": f1["phi"], "hit_rate": f1["hit_rate"], "zero_crossings": f1["zero_crossings"],
            "trend_tstat_abs": np.abs(f1["trend_tstat"])}


def all_series():
    from poc_drift_null import stock_series
    for tk, X in pl.ff_portfolio_series():
        yield tk, X, "ff"
    for tk, X in stock_series():
        yield tk, X, "stocks"


def build(sample: str, private: Path = PRIVATE) -> Path:
    from poc_beyond_window import flipped
    t0 = time.time()
    parts = []
    rng = np.random.default_rng(SIM_SEED)
    for i, (tk, X, kind) in enumerate(all_series()):
        if sample == "null":
            X = flipped(X, NULL_SEED + i)
        parts.append(series_windows(tk, X, kind, rng))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    private.mkdir(parents=True, exist_ok=True)
    path = private / f"windows_{sample}.npz"
    np.savez(path, **out)
    print(f"{sample}: {len(out['X']):,} windows from {len(parts)} series ({time.time() - t0:.0f}s)", flush=True)
    return path


if __name__ == "__main__":
    import argparse
    import cnn_cfg
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", default="both")
    ap.add_argument("--config", default=str(cnn_cfg.BASE))
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    cfg, _ = cnn_cfg.load(a.config)
    apply_config(cfg)
    name, priv, _ = cnn_cfg.paths(a.config)
    if a.name:
        priv = PRIVATE / a.name
    for s in (("real", "null") if a.which == "both" else (a.which,)):
        build(s, priv)
