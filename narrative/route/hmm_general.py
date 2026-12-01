"""A config driven version of your level HMM (Cointegration-Algorithm/scripts/hmm_level.py). Written by Claude.

A line by line port of fit_hmm and its helpers, with every fixed choice turned into a setting: the
number and types of states (OU or random walk), the error distribution per state (Gaussian or Student t),
the GARCH bounds, the initial values, the restarts and their seeds, the EM iterations and tolerance, the
label order, and the forecast variance. With the Rerun 3 settings (hmm_config_rerun3.yaml) it reproduces
your functions exactly (tested in test_hmm_config.py against the stored Rerun 3 scores).

Student t states (not in your code): the emission is a Student t with the state's GARCH variance; the
M step for (mu, phi) keeps your weighted least squares, the GARCH M step uses the t likelihood with the
state's current degrees of freedom, and the degrees of freedom are then updated by weighted maximum
likelihood within their bounds (an ECM step).
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln, logsumexp
from scipy.stats import norm
from scipy.stats import t as student_t


class Settings:
    """The HMM part of a config, with the names used below."""

    def __init__(self, cfg: dict):
        self.types = list(cfg["states"])
        self.emissions = list(cfg["state_errors"])
        self.S = len(self.types)
        self.ou = [s for s, k in enumerate(self.types) if k == "ou"]
        self.rw = [s for s, k in enumerate(self.types) if k == "rw"]
        self.phi_lo, self.phi_hi = cfg["phi_bounds"]
        self.eps = cfg["eps"]
        self.max_iter, self.tol = cfg["em_max_iter"], cfg["em_tol"]
        self.restarts = cfg["restarts"]
        self.seed_mult, self.seed_add = cfg["restart_seed"]
        self.A_base, self.A_diag = cfg["init_transition"]
        self.init_phi = cfg["init_phi_range"]
        self.init_mu_sd = cfg["init_mu_sd_factor"]
        self.init_alpha, self.init_beta = cfg["init_garch_alpha"], cfg["init_garch_beta"]
        self.init_omega = cfg["init_garch_omega_factor"]
        self.g_omega_min, self.g_alpha_max, self.g_beta_max = cfg["garch_mstep_bounds"]
        self.g_maxiter, self.g_ftol = cfg["garch_mstep_maxiter"], cfg["garch_mstep_ftol"]
        self.rescale = cfg["garch_stationarity_rescale"]
        self.nu_init = cfg["t_nu_init"]
        self.nu_lo, self.nu_hi = cfg["t_nu_bounds"]
        self.label_order = cfg["label_order"]
        if len(self.emissions) != self.S:
            raise ValueError("state_errors needs one entry per state")
        if not self.ou:
            raise ValueError("at least one OU state is needed")


# ── GARCH and emissions ───────────────────────────────────────────────────────

def garch_variance(resid, omega, alpha, beta, st: Settings, h0=None):
    """Your compute_garch_variance, with the stationarity rescale as a setting."""
    T = len(resid)
    h = np.empty(T)
    ab = alpha + beta
    if ab >= 1.0:
        alpha = alpha / ab * st.rescale
        beta = beta / ab * st.rescale
        ab = st.rescale
    uncond = omega / max(1.0 - ab, st.eps)
    h[0] = uncond if h0 is None else max(h0, st.eps)
    for t in range(1, T):
        h[t] = omega + alpha * resid[t - 1] ** 2 + beta * h[t - 1]
        if not np.isfinite(h[t]) or h[t] <= 0:
            h[t] = uncond
    return h


def all_variances(u_obs, u_lag, mus, phis, gp, st: Settings):
    h = np.empty((st.S, len(u_obs)))
    for s in range(st.S):
        omega, alpha, beta = gp[s]
        h[s] = garch_variance(u_obs - mus[s] - phis[s] * u_lag, omega, alpha, beta, st)
    return np.maximum(h, st.eps)


def _t_logpdf(x, h, nu):
    s2 = h * (nu - 2.0) / nu
    return gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * s2) - (nu + 1) / 2 * np.log1p(x ** 2 / (nu * s2))


def state_logpdf(x, h, s, nus, st: Settings):
    """Log density of a residual x with variance h under state s's error distribution."""
    if st.emissions[s] == "gaussian":
        return norm.logpdf(x, loc=0.0, scale=np.sqrt(h))
    return _t_logpdf(x, h, nus[s])


def emission_log_probs(u_obs, u_lag, mus, phis, h, nus, st: Settings):
    logphi = np.empty_like(h)
    for s in range(st.S):
        if st.emissions[s] == "gaussian":            # exactly your form
            logphi[s] = norm.logpdf(u_obs, loc=mus[s] + phis[s] * u_lag, scale=np.sqrt(h[s]))
        else:
            logphi[s] = _t_logpdf(u_obs - mus[s] - phis[s] * u_lag, h[s], nus[s])
    return logphi


# ── forward backward (your functions, unchanged in substance) ────────────────

def forward_log(logphi, log_A, log_pi):
    S, T = logphi.shape
    log_alpha = np.empty((S, T))
    log_scale = np.empty(T)
    log_alpha[:, 0] = log_pi + logphi[:, 0]
    log_scale[0] = logsumexp(log_alpha[:, 0])
    if not np.isfinite(log_scale[0]):
        log_alpha[:, 0] = -np.log(S)
        log_scale[0] = 0.0
    else:
        log_alpha[:, 0] -= log_scale[0]
    for t in range(1, T):
        pre = log_alpha[:, t - 1, np.newaxis] + log_A
        log_alpha[:, t] = logsumexp(pre, axis=0) + logphi[:, t]
        log_scale[t] = logsumexp(log_alpha[:, t])
        if not np.isfinite(log_scale[t]):
            log_alpha[:, t] = -np.log(S)
            log_scale[t] = 0.0
        else:
            log_alpha[:, t] -= log_scale[t]
    return log_alpha, log_scale


def backward_log(logphi, log_A, log_scale):
    S, T = logphi.shape
    log_beta = np.zeros((S, T))
    for t in range(T - 2, -1, -1):
        inner = log_A + (logphi[:, t + 1] + log_beta[:, t + 1])
        log_beta[:, t] = logsumexp(inner, axis=1) - log_scale[t + 1]
    return log_beta


def e_step(u_obs, u_lag, mus, phis, h, A, pi, nus, st: Settings):
    S, T = st.S, len(u_obs)
    logphi = emission_log_probs(u_obs, u_lag, mus, phis, h, nus, st)
    log_A = np.log(A + st.eps)
    log_pi = np.log(pi + st.eps)
    log_alpha, log_scale = forward_log(logphi, log_A, log_pi)
    log_beta = backward_log(logphi, log_A, log_scale)
    log_ll = np.sum(log_scale)
    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=0, keepdims=True)
    gamma = np.exp(log_gamma)
    la, lb, lp = log_alpha[:, :-1], log_beta[:, 1:], logphi[:, 1:]
    xi_log = la[:, np.newaxis, :] + log_A[:, :, np.newaxis] + lp[np.newaxis, :, :] + lb[np.newaxis, :, :]
    norm_ = logsumexp(xi_log.reshape(S * S, T - 1), axis=0)
    xi = np.exp(xi_log - norm_[np.newaxis, np.newaxis, :])
    return gamma, xi, log_ll


# ── M step ────────────────────────────────────────────────────────────────────

def m_step_transition(xi, st: Settings):
    A = xi.sum(axis=2)
    return A / (A.sum(axis=1, keepdims=True) + st.eps)


def m_step_ar1(u_obs, u_lag, gamma_s, h_s, st: Settings):
    w = gamma_s / np.maximum(h_s, st.eps)
    sw = np.sum(w)
    if sw < st.eps:
        return 0.0, 0.9
    swx, swy = np.sum(w * u_lag), np.sum(w * u_obs)
    swxx, swxy = np.sum(w * u_lag ** 2), np.sum(w * u_lag * u_obs)
    det = sw * swxx - swx ** 2
    if abs(det) < 1e-12:
        return 0.0, 0.9
    mu = (swy * swxx - swx * swxy) / det
    phi = np.clip((sw * swxy - swx * swy) / det, st.phi_lo, st.phi_hi)
    return float(mu), float(phi)


def m_step_garch(u_obs, u_lag, mus, phis, gamma, gp, nus, st: Settings):
    new = []
    for s in range(st.S):
        resid = u_obs - mus[s] - phis[s] * u_lag
        w = gamma[s]

        def wnll(params):
            omega, alpha, beta = params
            if omega <= 0 or alpha <= 0 or beta <= 0 or alpha + beta >= 1.0:
                return 1e10
            h = np.maximum(garch_variance(resid, omega, alpha, beta, st), st.eps)
            if st.emissions[s] == "gaussian":
                ll = -0.5 * (np.log(2 * np.pi * h) + resid ** 2 / h)
            else:
                ll = _t_logpdf(resid, h, nus[s])
            return -np.sum(w * ll)

        best_nll = wnll(list(gp[s]))
        best = tuple(gp[s])
        try:
            res = minimize(wnll, list(gp[s]), method="L-BFGS-B",
                           bounds=[(st.g_omega_min, None), (1e-6, st.g_alpha_max), (1e-6, st.g_beta_max)],
                           options={"maxiter": st.g_maxiter, "ftol": st.g_ftol})
            if res.fun < best_nll:
                best = tuple(res.x)
        except Exception:
            pass
        new.append(best)
    return new


def m_step_nu(u_obs, u_lag, mus, phis, gamma, gp, nus, st: Settings):
    nus = nus.copy()
    for s in range(st.S):
        if st.emissions[s] != "student_t":
            continue
        resid = u_obs - mus[s] - phis[s] * u_lag
        h = np.maximum(garch_variance(resid, *gp[s], st), st.eps)
        r = minimize_scalar(lambda nu: -np.sum(gamma[s] * _t_logpdf(resid, h, nu)), bounds=(st.nu_lo, st.nu_hi),
                            method="bounded")
        nus[s] = float(r.x)
    return nus


def enforce_label_order(mus, phis, gp, A, pi, gamma, nus, st: Settings):
    """Your _enforce_label_order generalized: OU states sorted by mu; random walk states untouched."""
    if st.label_order != "ou_by_mu" or len(st.ou) < 2:
        return mus, phis, gp, A, pi, gamma, nus
    if len(st.ou) == 2:                                   # exactly your swap rule (strict >)
        if not mus[st.ou[0]] > mus[st.ou[1]]:
            return mus, phis, gp, A, pi, gamma, nus
        sorted_ou = [st.ou[1], st.ou[0]]
    else:
        sorted_ou = [st.ou[i] for i in np.argsort([mus[s] for s in st.ou], kind="stable")]
        if sorted_ou == st.ou:
            return mus, phis, gp, A, pi, gamma, nus
    perm = list(range(st.S))
    for dst, src in zip(st.ou, sorted_ou):
        perm[dst] = src
    mus, phis, nus = mus[perm], phis[perm], nus[perm]
    gp = [gp[p] for p in perm]
    A = A[perm, :][:, perm]
    pi = pi[perm]
    if gamma is not None:
        gamma = gamma[perm, :]
    return mus, phis, gp, A, pi, gamma, nus


# ── initialisation and EM ─────────────────────────────────────────────────────

def init_params(u_obs, u_lag, st: Settings, seed):
    rng = np.random.default_rng(seed)
    S = st.S
    A = np.zeros((S, S))
    for s in range(S):
        row = np.ones(S) * st.A_base
        row[s] += st.A_diag
        A[s] = rng.dirichlet(row)
    A = A / A.sum(axis=1, keepdims=True)
    pi = np.ones(S) / S
    mus, phis = np.zeros(S), np.ones(S)
    for s in st.ou:
        phis[s] = rng.uniform(*st.init_phi)
        mus[s] = rng.normal(0.0, np.std(u_obs) * st.init_mu_sd)
    if len(st.ou) == 2:                                   # your initial ordering
        a, b = st.ou
        if mus[a] > mus[b]:
            mus[a], mus[b] = mus[b], mus[a]
            phis[a], phis[b] = phis[b], phis[a]
    elif len(st.ou) > 2:
        order = [st.ou[i] for i in np.argsort([mus[s] for s in st.ou], kind="stable")]
        mus[st.ou], phis[st.ou] = mus[order].copy(), phis[order].copy()
    gp = []
    for s in range(S):
        var_s = np.var(u_obs - mus[s] - phis[s] * u_lag) + st.eps
        a0 = rng.uniform(*st.init_alpha)
        b0 = rng.uniform(*st.init_beta)
        if a0 + b0 >= 1.0:
            b0 = 0.95 - a0
        gp.append((var_s * rng.uniform(*st.init_omega), a0, b0))
    nus = np.full(S, float(st.nu_init))
    return A, pi, mus, phis, gp, nus


def fit_hmm(u_obs, u_lag, st: Settings, keep_restarts=False):
    """Your fit_hmm with settings. Returns a dict (A, pi, mu, phi, garch, nu, log_ll, gamma, restarts)."""
    best_ll, best, runs = -np.inf, None, []
    for restart in range(st.restarts):
        A, pi, mus, phis, gp, nus = init_params(u_obs, u_lag, st, seed=restart * st.seed_mult + st.seed_add)
        prev_ll = -np.inf
        iters = 0
        for it in range(st.max_iter):
            iters = it + 1
            h = all_variances(u_obs, u_lag, mus, phis, gp, st)
            gamma, xi, log_ll = e_step(u_obs, u_lag, mus, phis, h, A, pi, nus, st)
            if abs(log_ll - prev_ll) < st.tol:
                break
            prev_ll = log_ll
            A = m_step_transition(xi, st)
            pi = gamma[:, 0] / (gamma[:, 0].sum() + st.eps)
            new_mus, new_phis = mus.copy(), phis.copy()
            for s in st.ou:
                new_mus[s], new_phis[s] = m_step_ar1(u_obs, u_lag, gamma[s], h[s], st)
            for s in st.rw:
                new_mus[s], new_phis[s] = 0.0, 1.0
            mus, phis = new_mus, new_phis
            gp = m_step_garch(u_obs, u_lag, mus, phis, gamma, gp, nus, st)
            nus = m_step_nu(u_obs, u_lag, mus, phis, gamma, gp, nus, st)
            mus, phis, gp, A, pi, gamma, nus = enforce_label_order(mus, phis, gp, A, pi, gamma, nus, st)
        runs.append({"restart": restart, "log_ll": float(log_ll), "iterations": iters, "converged": iters < st.max_iter})
        if log_ll > best_ll:
            best_ll = log_ll
            best = {"A": A.copy(), "pi": pi.copy(), "mu": mus.copy(), "phi": phis.copy(), "garch": list(gp), "nu": nus.copy(),
                    "log_ll": log_ll, "gamma": gamma.copy()}
    best["restarts"] = runs
    return best


# ── forecasting and scoring ───────────────────────────────────────────────────

def _crps_numeric(y, w, m, v, nus, st: Settings, n=4001):
    """CRPS of a mixture with Student t components, by integrating (F(x) - 1{x >= y})^2 on a fine grid."""
    sd = np.sqrt(np.max(v))
    lo, hi = min(y, np.min(m)) - 12 * sd, max(y, np.max(m)) + 12 * sd
    x = np.linspace(lo, hi, n)
    F = np.zeros_like(x)
    for s in range(st.S):
        if st.emissions[s] == "gaussian":
            F += w[s] * norm.cdf(x, m[s], np.sqrt(v[s]))
        else:
            sc = np.sqrt(v[s] * (nus[s] - 2) / nus[s])
            F += w[s] * student_t.cdf((x - m[s]) / sc, nus[s])
    return float(np.trapezoid((F - (x >= y)) ** 2, x))


def score_mixture(y, w, m, v, nus, st: Settings, crps_mixture):
    """Log score and CRPS of the one step mixture: your Gaussian forms when every state is Gaussian."""
    if all(e == "gaussian" for e in st.emissions):
        lp = np.array([np.log(wk + st.eps) + norm.logpdf(y, mk, np.sqrt(vk)) for wk, mk, vk in zip(w, m, v)])
        return float(logsumexp(lp)), float(crps_mixture(y, w, m, np.sqrt(v)))
    lp = np.array([np.log(w[s] + st.eps) + state_logpdf(y - m[s], v[s], s, nus, st) for s in range(st.S)])
    return float(logsumexp(lp)), _crps_numeric(y, w, m, v, nus, st)


def hmm_days(u_tr, u_te, st: Settings, forms, crps_mixture, fit=None):
    """The test loop of your run_walk_forward (as hmm_lib.hmm_days), for the forecast variance forms asked for.

    'as_coded': your predict_one_step variance omega + (alpha + beta) h; 'corrected': h after the update."""
    u_obs, u_lag = u_tr[1:], u_tr[:-1]
    fit = fit or fit_hmm(u_obs, u_lag, st)
    A, mus, phis, gp, nus, gamma = fit["A"], fit["mu"], fit["phi"], fit["garch"], fit["nu"], fit["gamma"]
    h_train = all_variances(u_obs, u_lag, mus, phis, gp, st)
    out = {}
    for form in forms:
        h_last = h_train[:, -1].copy()
        if form == "corrected":
            eps_last = u_tr[-1] - mus - phis * u_tr[-2]
            h_last = np.maximum(np.array([gp[s][0] + gp[s][1] * eps_last[s] ** 2 + gp[s][2] * h_last[s]
                                          for s in range(st.S)]), st.eps)
        filt = gamma[:, -1].copy()
        u_now = u_tr[-1]
        ls, cr, dens = [], [], []
        for y in u_te:
            w = A.T @ filt
            w = np.maximum(w, 0)
            w /= w.sum() + st.eps
            m = mus + phis * u_now
            if form == "corrected":
                v = np.maximum(h_last, st.eps)
            else:
                v = np.maximum(np.array([gp[s][0] + gp[s][1] * h_last[s] + gp[s][2] * h_last[s] for s in range(st.S)]), st.eps)
            a, b = score_mixture(y, w, m, v, nus, st, crps_mixture)
            ls.append(a)
            cr.append(b)
            dens.append((w.copy(), m.copy(), v.copy()))
            h_new = np.empty(st.S)
            for s in range(st.S):
                e = y - mus[s] - phis[s] * u_now
                h_new[s] = gp[s][0] + gp[s][1] * e ** 2 + gp[s][2] * h_last[s]
            h_last = np.maximum(h_new, st.eps)
            sig = np.sqrt(v)
            if all(e == "gaussian" for e in st.emissions):
                lp = np.array([norm.logpdf(y, mus[s] + phis[s] * u_now, sig[s]) for s in range(st.S)])
            else:
                lp = np.array([state_logpdf(y - mus[s] - phis[s] * u_now, v[s], s, nus, st) for s in range(st.S)])
            f = w * np.exp(lp - lp.max())
            filt = f / (f.sum() + st.eps)
            u_now = y
        out[form] = (np.array(ls), np.array(cr), dens)
    out["fit"] = fit
    return out
