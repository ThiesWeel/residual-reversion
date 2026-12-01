"""A synthetic stock market with a known factor structure and a planted residual of known strength.

Used by the tests and the story notebooks, so both run without CRSP. Daily excess returns are

    x_{i,t} = beta_i' f_t + u_{i,t},

with a market factor, industry factors (each stock loads on its own industry) and a few style
factors. The loadings can drift slowly over time, so no fixed window is exactly right. The
idiosyncratic part u is the return of a level that is a random walk plus an OU component:

    level_{i,t} = w_{i,t} + o_{i,t},   w a random walk,   o_{i,t} = b o_{i,t-1} + eta_{i,t},

scaled so that a share `ou_share` of the daily variance of u comes from the OU part. That is the
pi of reversion.two_component_vr, so a perfect residualization would give VR(q) =
(1 - pi) + pi (1 - b^q) / (q (1 - b)).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .universe import Panel


@dataclass
class SyntheticMarket:
    panel: Panel
    idio: pd.DataFrame        # the true idiosyncratic return u, the target of a residualization
    factors: pd.DataFrame     # the true factor returns
    loadings: np.ndarray      # (T, N, n_factors), the true loadings over time
    ou_share: float
    b: float


def simulate_market(T: int = 1500, N: int = 300, n_industries: int = 10, n_style: int = 3,
                    ou_share: float = 0.3, b: float = 0.8, idio_vol: float = 0.015,
                    loading_drift: float = 0.0, seed: int = 0) -> SyntheticMarket:
    """Daily returns of N stocks over T days. loading_drift is the daily sd of a random walk in the loadings."""
    rng = np.random.default_rng(seed)
    K = 1 + n_industries + n_style
    vols = np.r_[0.010, np.full(n_industries, 0.006), np.full(n_style, 0.004)]
    f = rng.standard_normal((T, K)) * vols

    industry = rng.integers(0, n_industries, N)
    B0 = np.zeros((N, K))
    B0[:, 0] = rng.normal(1.0, 0.3, N)
    B0[np.arange(N), 1 + industry] = rng.normal(1.0, 0.2, N)
    B0[:, 1 + n_industries:] = rng.normal(0.0, 0.5, (N, n_style))
    drift = np.cumsum(rng.standard_normal((T, N, K)) * loading_drift, axis=0) if loading_drift else 0.0
    B = B0[None] + drift * (B0[None] != 0)                     # drift only in loadings that exist

    sd = idio_vol * rng.uniform(0.6, 1.4, N)
    sig_w = np.sqrt(1.0 - ou_share)
    sig_o = np.sqrt(ou_share * (1.0 - b ** 2) / (2.0 * (1.0 - b))) if ou_share > 0 else 0.0
    o = np.zeros((T + 1, N))
    eta = rng.standard_normal((T + 1, N))
    for t in range(1, T + 1):
        o[t] = b * o[t - 1] + sig_o * eta[t]
    u = (sig_w * rng.standard_normal((T, N)) + np.diff(o, axis=0)) * sd

    x = np.einsum("tnk,tk->tn", B * np.ones((T, 1, 1)), f) + u
    dates = pd.bdate_range("2000-01-03", periods=T)
    cols = list(range(1, N + 1))
    rf = pd.Series(0.0001, dates)
    ret = pd.DataFrame(x + rf.values[:, None], dates, cols)
    market = pd.Series(f[:, 0] + rf.values, dates)
    eligible = pd.DataFrame(True, dates, cols)
    cap0 = np.exp(rng.normal(np.log(5e6), 1.0, N))                       # market caps, as in CRSP ($ thousands)
    cap = pd.DataFrame((cap0 * np.exp(np.cumsum(np.log1p(ret.values), axis=0))).astype(np.float32), dates, cols)
    panel = Panel(ret, eligible, np.tile(industry.astype(np.int8), (T, 1)), rf, market, cap)
    return SyntheticMarket(panel, pd.DataFrame(u, dates, cols),
                           pd.DataFrame(f, dates, ["market", *[f"ind{i}" for i in range(n_industries)],
                                                   *[f"style{i}" for i in range(n_style)]]),
                           B * np.ones((T, 1, 1)), ou_share, b)


@dataclass
class RegimeMarket:
    market: SyntheticMarket   # panel and true residual (idio) with the switching OU part
    stress: np.ndarray        # (T,) bool, the market wide regime; for checks only, no test uses it
    ou_on: np.ndarray         # (T, N) bool, the stock days on which the OU share is pi_stress
    scale: np.ndarray         # (T, N) the daily idiosyncratic sd (GARCH times the stress multiplier)


def simulate_market_regime(T: int = 1500, N: int = 300, n_industries: int = 10, n_style: int = 3,
                           pi_stress: float = 0.4, b: float = 0.9, planted_share: float = 1.0,
                           stress_share: float = 0.15, stress_len: float = 60.0,
                           garch_alpha: float = 0.06, garch_beta: float = 0.91, stress_var: float = 2.0,
                           idio_vol: float = 0.015, seed: int = 0) -> RegimeMarket:
    """simulate_market with a market wide calm/stress regime in the idiosyncratic part (Claude, 30 Nov 2026).

    Factors and loadings are those of simulate_market(ou_share=0, same seed); only u is replaced:
      * stress is a two state Markov chain with stationary share stress_share and mean stress spell
        stress_len days;
      * each stock's idiosyncratic variance is GARCH(1,1) (unit mean, persistence alpha + beta), times
        stress_var on stress days, normalized so its time average is (idio_vol * U(0.6, 1.4))^2;
      * in the first planted_share of the stocks the OU share is pi_stress on stress days and 0 on calm
        days: u_t = sqrt(1 - pi_t) s_t z_t + o_t - o_{t-1}, o_t = b o_{t-1} + sqrt(pi_t (1 + b) / 2) s_t eta_t,
        so within a stretch of constant s_t a share pi_t of the daily variance comes from the OU part
        (simulate_market's definition). The OU level left at the end of a stress spell decays in calm.
    Every random draw is independent of pi_stress, so calls that differ only in pi_stress share the
    regime path, the variance paths and the shocks.
    """
    base = simulate_market(T, N, n_industries, n_style, ou_share=0.0, b=b, idio_vol=idio_vol, seed=seed)
    rng = np.random.default_rng([seed, 20261130])
    p_off = 1.0 / stress_len
    p_on = p_off * stress_share / (1.0 - stress_share)
    stress = np.zeros(T, bool)
    s = rng.random() < stress_share
    flips = rng.random(T)
    for t in range(T):
        stress[t] = s
        s = (flips[t] >= p_off) if s else (flips[t] < p_on)
    z = rng.standard_normal((T, N))
    eta = rng.standard_normal((T + 1, N))
    sd = idio_vol * rng.uniform(0.6, 1.4, N)
    omega = 1.0 - garch_alpha - garch_beta
    h = np.empty((T, N))
    h[0] = 1.0
    for t in range(1, T):
        h[t] = omega + (garch_alpha * z[t - 1] ** 2 + garch_beta) * h[t - 1]
    mean_mult = (1.0 - stress_share) + stress_share * stress_var
    scale = sd * np.sqrt(h * np.where(stress, stress_var, 1.0)[:, None] / mean_mult)
    planted = np.arange(N) < int(round(planted_share * N))
    on = stress[:, None] & planted[None, :]
    pi = np.where(on, pi_stress, 0.0)
    o = np.zeros((T + 1, N))
    sig = np.sqrt(pi * (1.0 + b) / 2.0) * scale
    for t in range(T):
        o[t + 1] = b * o[t] + sig[t] * eta[t + 1]
    u = np.sqrt(1.0 - pi) * scale * z + np.diff(o, axis=0)
    p = base.panel
    x = p.ret.values - base.idio.values + u
    panel = Panel(pd.DataFrame(x, p.ret.index, p.ret.columns), p.eligible, p.industry, p.rf, p.market, p.cap)
    m = SyntheticMarket(panel, pd.DataFrame(u, p.ret.index, p.ret.columns), base.factors, base.loadings, pi_stress, b)
    return RegimeMarket(m, stress, on, scale)
