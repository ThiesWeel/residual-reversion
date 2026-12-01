"""Window features for the judge models.

Every feature at date t is a function of data up to and including t only.
Groups (see vision_discussion.md and the feature menu):

G1  OU fit diagnostics on the window Y[t-W+1..t]
G2  morphology of the window, normalized by the window's own mean and std (W)
G3  raw scale side information (ablation only; breaks the affine invariance)
G4  residualization layer (rolling PCA spectrum and subspace drift)
G5  forecast-error history (J_last is added per horizon in dataset.py)

G1 and G2 are invariant to affine maps cY + d of the window (c > 0), as is the
target J; tests/test_features.py checks this.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import CFG, Config
from .ou import ar1_fit, is_invalid, rw_sig2

GROUPS = {
    "G1": ["b_hat", "invalid", "hl_over_W", "tstat_unit", "resid_acf1", "std_ratio",
           "trend_slope", "trend_tstat_abs", "hit_rate", "zero_cross_rate", "rel_dmae", "delta_bic"],
    "G2": ["z_last", "s_score", "skew", "exkurt", "max_abs_dz", "sq_acf1"],
    "G3": ["log_resid_vol", "log_total_vol", "idio_share"],
    "G4": ["evr_k", "lam1_share", "k_rmt", "innov_ratio", "proj_drift_1", "max_angle_1",
           "proj_drift_W", "max_angle_W", "r2_factor", "loading_drift_W"],
    "G5": ["J_last", "innov", "ewma_abs_innov", "cusum", "fit_det"],
}


def _extend_groups(cfg: Config):
    g2 = list(GROUPS["G2"])
    for k in cfg.drift_ks:
        g2 += [f"recent_mean_{k}", f"vol_ratio_{k}", f"ar_gap_{k}", f"slope_{k}"]
    g2 += [f"vr_{q}" for q in cfg.vr_qs]
    return {**GROUPS, "G2": g2}


def feature_groups(cfg: Config = CFG) -> dict:
    return _extend_groups(cfg)


def _acf1(u: np.ndarray) -> np.ndarray:
    uc = u - u.mean(1, keepdims=True)
    return (uc[:, 1:] * uc[:, :-1]).sum(1) / np.maximum((uc ** 2).sum(1), 1e-300)


def _trend(w: np.ndarray):
    n = w.shape[1]
    tt = np.arange(n) - (n - 1) / 2
    wc = w - w.mean(1, keepdims=True)
    slope = (wc * tt).sum(1) / (tt ** 2).sum()
    res = wc - slope[:, None] * tt
    se = np.sqrt((res ** 2).sum(1) / (n - 2) / (tt ** 2).sum())
    return slope, slope / np.maximum(se, 1e-300)


def window_features(Y: np.ndarray, x: np.ndarray, dY: np.ndarray, W: int, cfg: Config = CFG) -> dict:
    """Per-stock G1, G2, G3 and G5 (except J_last) features, arrays of length T.

    Y: cumulated residual index, x: excess simple returns, dY: residual log returns.
    """
    T = len(Y)
    out = {}

    def put(name, idx, val):
        arr = out.setdefault(name, np.full(T, np.nan))
        arr[idx] = val

    if T < W:
        return out
    win = sliding_window_view(Y, W)
    ok = np.isfinite(win).all(1)
    t_idx = np.arange(W - 1, T)[ok]
    w = win[ok]
    if len(w) == 0:
        return out
    n = W - 1

    fit = ar1_fit(w)
    a, b, sig2, e = fit["a"], fit["b"], fit["sig2"], fit["e"]
    bad = is_invalid(b)
    bc = np.clip(b, 1e-6, 1 - 1e-6)
    sigma_eq = np.sqrt(sig2 / (1 - bc ** 2))
    d = np.diff(w, axis=1)
    mu_w, sd_w = w.mean(1), np.maximum(w.std(1), 1e-300)
    sd_d = np.maximum(d.std(1), 1e-300)

    # G1: OU fit diagnostics
    put("b_hat", t_idx, b)
    put("invalid", t_idx, bad.astype(float))
    put("hl_over_W", t_idx, np.where(b >= 1, 10.0, np.minimum(np.log(2) / -np.log(bc) / W, 10.0)))
    put("tstat_unit", t_idx, (b - 1) / fit["se_b"])
    put("resid_acf1", t_idx, _acf1(e))
    put("std_ratio", t_idx, np.where(bad, 0.0, w.std(1) / sigma_eq))
    slope, tstat = _trend(w)
    put("trend_slope", t_idx, slope * W / sd_w)
    put("trend_tstat_abs", t_idx, np.abs(tstat))
    c = w - mu_w[:, None]
    put("hit_rate", t_idx, (np.abs(c[:, 1:]) < np.abs(c[:, :-1])).mean(1))
    put("zero_cross_rate", t_idx, (np.diff(np.sign(c), axis=1) != 0).mean(1))
    mae_ou, mae_rw = np.abs(e).mean(1), np.abs(d).mean(1)
    put("rel_dmae", t_idx, (mae_rw - mae_ou) / np.maximum(mae_rw, 1e-300))
    s2_ou_mle = (e ** 2).mean(1)
    s2_rw = rw_sig2(w)
    ll_ou = -0.5 * n * (np.log(2 * np.pi * s2_ou_mle) + 1)
    ll_rw = -0.5 * n * (np.log(2 * np.pi * s2_rw) + 1)
    put("delta_bic", t_idx, (-2 * ll_rw + 1 * np.log(n)) - (-2 * ll_ou + 3 * np.log(n)))

    # G2: morphology in window units
    put("z_last", t_idx, (w[:, -1] - mu_w) / sd_w)
    mu_ou = a / (1 - bc)
    put("s_score", t_idx, np.where(bad, 0.0, (w[:, -1] - mu_ou) / sigma_eq))
    dm = d - d.mean(1, keepdims=True)
    put("skew", t_idx, (dm ** 3).mean(1) / sd_d ** 3)
    put("exkurt", t_idx, (dm ** 4).mean(1) / sd_d ** 4 - 3)
    put("max_abs_dz", t_idx, np.abs(dm).max(1) / sd_d)
    put("sq_acf1", t_idx, _acf1(dm ** 2))
    for k in cfg.drift_ks:
        put(f"recent_mean_{k}", t_idx, (w[:, -k:].mean(1) - mu_w) / sd_w)
        put(f"vol_ratio_{k}", t_idx, d[:, -k:].std(1) / sd_d)
        put(f"ar_gap_{k}", t_idx, ar1_fit(w[:, -k:])["b"] - b)
        sk, _ = _trend(w[:, -k:])
        put(f"slope_{k}", t_idx, sk * k / sd_w)
    var_d = np.maximum(d.var(1), 1e-300)
    for q in cfg.vr_qs:
        put(f"vr_{q}", t_idx, (w[:, q:] - w[:, :-q]).var(1) / (q * var_d))

    # G3: raw scale (ablation only)
    xw = sliding_window_view(x, W)[ok]
    rw_ = sliding_window_view(dY, W)[ok]
    put("log_resid_vol", t_idx, np.log(sd_d))
    put("log_total_vol", t_idx, np.log(np.maximum(xw.std(1), 1e-300)))
    put("idio_share", t_idx, rw_.var(1) / np.maximum(xw.var(1), 1e-300))

    # G5: forecast-error history. The innovation at t uses parameters fitted at t-1.
    a_s, b_s, s_s = (np.full(T, np.nan) for _ in range(3))
    a_s[t_idx], b_s[t_idx], s_s[t_idx] = a, b, np.sqrt(sig2)
    innov = np.full(T, np.nan)
    innov[1:] = (Y[1:] - a_s[:-1] - b_s[:-1] * Y[:-1]) / s_s[:-1]
    out["innov"] = innov
    si = pd.Series(innov)
    out["ewma_abs_innov"] = si.abs().ewm(halflife=cfg.innov_halflife, min_periods=5).mean().values
    out["cusum"] = (si.rolling(cfg.cusum_k).sum() / np.sqrt(cfg.cusum_k)).values
    kk = cfg.fit_det_k
    put("fit_det", t_idx, (e[:, -kk:] ** 2).mean(1) / np.maximum((e ** 2).mean(1), 1e-300))
    return out
