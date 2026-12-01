"""Helpers for the HMM procedure notebook (notebooks/hmm_procedure/hmm_procedure.ipynb). Written by Claude.

Everything is recomputed from the config the notebook holds (cfg), on one pair, so that a changed setting
shows its effect step by step. The heavy lifting is the same code as the full rerun: clean_screen
(apply_config), run_hmm_config.fold_scores and hmm_general.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import hmm_cfg  # noqa: E402

ROOT = HERE.parents[1]
STORED_SCREEN = ROOT / "results" / "narrative" / "route" / "clean_screen.csv"
SCREEN_KEYS = ("price_db", "price_table", "log_prices", "holiday_rows", "candidate_set", "min_screen_days", "min_test_days",
               "screen_start", "screen_end", "screen_eg_p", "screen_halflife_max", "screen_logic", "drop_hedge_ratio_below",
               "drop_stale_share_above", "error_unreversed_jump", "error_reversal_days", "error_spike_jump",
               "error_quiet_industry", "exclude_tickers", "test_start", "hedge_ratio_sign")
# settings whose Rerun 3 value is not what hmm_level.py did (from the config's "original" field)
NOT_ORIGINAL = ("price_table", "holiday_rows", "candidate_set", "min_screen_days", "min_test_days", "screen_start", "screen_end",
                "drop_hedge_ratio_below", "drop_stale_share_above", "error_unreversed_jump", "error_reversal_days",
                "error_spike_jump", "error_quiet_industry", "exclude_tickers", "test_start", "hedge_ratio_sign", "spread_variants", "hedge_ratio_b",
                "forecast_variance", "baselines", "local_mean_days", "best_ar_from", "tgarch_restarts", "tgarch_nu_bounds",
                "tgarch_seed_offset", "fold_seed", "scores")


def _plt():
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.style()
    return plt


def colours():
    import figstyle
    return figstyle.REAL, figstyle.NULL, figstyle.THIRD, figstyle.FOURTH, figstyle.TEXT2


# ── the screen and the pair ───────────────────────────────────────────────────

def screen(cfg) -> pd.DataFrame:
    """The clean screen under cfg. The stored Rerun 3 screen is reused when no screen setting changed except the sign
    rule of the hedge ratio (applied afterwards, it needs no new screen); otherwise the screen is rerun (about a minute)."""
    ref, _ = hmm_cfg.load(hmm_cfg.RERUN3)
    same = all(cfg.get(k) == ref.get(k) for k in SCREEN_KEYS if k != "hedge_ratio_sign")
    if same and STORED_SCREEN.exists():
        s = pd.read_csv(STORED_SCREEN)
        s["test_set"] = s.test_set.astype(object).where(s.test_set.notna(), False).astype(bool)
        if cfg.get("hedge_ratio_sign", "abs") == "signed":
            neg = s.test_set & (s.beta < cfg["drop_hedge_ratio_below"])
            s.loc[neg, "drops"] = s.loc[neg, "beta"].map(lambda b: f"hedge ratio {b:+.2f}")
            s.loc[neg, "test_set"] = False
        return s
    import clean_screen as cs
    cs.apply_config(cfg)
    return cs.main(out_dir=ROOT / "results" / "narrative" / "route" / "cfg_notebook", quiet=True)


def choose_pair(s: pd.DataFrame, prefer: tuple = ("AVB_UDR", "CPB_K", "D_DUK")) -> str:
    """A representative clean pair: two residential REITs with a hedge ratio near 1 that pass both cointegration tests
    (AVB/UDR), else the first clean one of the fallbacks, else the clean pair with a hedge ratio closest to 1."""
    clean = s[s.test_set.astype(bool)]
    for p in prefer:
        if p in set(clean.pair):
            return p
    return clean.assign(d=(clean.beta - 1).abs()).sort_values(["d", "pair"]).pair.iloc[0]


def decision_table(s: pd.DataFrame, pair: str) -> pd.DataFrame:
    el = s[s.eligible.astype(object).where(s.eligible.notna(), False).astype(bool)]
    passed = el[el.screen_pass.astype(object).where(el.screen_pass.notna(), False).astype(bool)]
    test = s[s.test_set.astype(bool)]
    r = s.set_index("pair").loc[pair]
    rows = [("candidates (pairs within an industry dataset)", len(s), "yes"),
            ("eligible (enough days in the screen and test periods)", len(el), "yes" if r.eligible else f"no: {r.reason}"),
            ("pass the screen on the screen period", len(passed), "yes" if r.get("screen_pass") else "no"),
            ("after the drop rules: the test set", len(test), "yes" if r.get("test_set") else f"no: {r.get('drops')}")]
    t = pd.DataFrame(rows, columns=["step", "pairs left", f"{pair}"])
    detail = {k: r.get(k) for k in ("industry", "beta", "alpha", "p_eg_ab", "p_eg_ba", "johansen_pass", "halflife_days",
                                    "panic_p", "stale_a", "stale_b", "screen_days", "test_days")}
    return t, pd.Series(detail, name=pair).to_frame()


def pair_row(s, pair) -> dict:
    r = s.set_index("pair").loc[pair]
    return {"pair": pair, "ticker_a": r.ticker_a, "ticker_b": r.ticker_b, "alpha": r.alpha, "beta": r.beta}


def load_pair(cfg, row) -> pd.DataFrame:
    import run_hmm_config as rc
    return rc.pair_data(cfg, row)


# ── plots of the data and the layout ──────────────────────────────────────────

def plot_legs(cfg, j, row):
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(j.index, j.a - j.a.iloc[0], color=REAL, linewidth=1, label=row["ticker_a"])
    ax.plot(j.index, j.b - j.b.iloc[0], color=NULL, linewidth=1, label=row["ticker_b"])
    ax.axvspan(pd.Timestamp(cfg["screen_start"]), pd.Timestamp(cfg["screen_end"]), color=GREY, alpha=0.12, linewidth=0,
               label="screen period")
    ax.axvspan(pd.Timestamp(cfg["test_start"]), j.index[-1], color=THIRD, alpha=0.08, linewidth=0, label="models (train and test)")
    ax.set_ylabel("log price change since the first day")
    ax.set_xlabel("date")
    ax.legend(fontsize=8)
    ax.set_title(f"{row['pair']}: both legs (log close)", loc="left")
    plt.show()


def plot_spreads(cfg, j, row):
    import run_hmm_config as rc
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    jt = j.loc[cfg["test_start"]:]
    fig, axes = plt.subplots(len(cfg["spread_variants"]), 1, figsize=(11, 2.8 * len(cfg["spread_variants"])), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, v in zip(axes, cfg["spread_variants"]):
        T = cfg["train_days"]
        u = rc.spread(cfg, jt, row, v, slice(0, T))
        ax.plot(jt.index, u, color=REAL if v == "a" else FOURTH, linewidth=0.8)
        ax.axvspan(jt.index[0], jt.index[T], color=GREY, alpha=0.15, linewidth=0)
        label = "hedge ratio 1" if v == "a" else f"log a - {row['alpha']:.2f} - {row['beta']:.2f} log b ({cfg['hedge_ratio_b']})"
        ax.set_title(f"spread {v}: {label}", loc="left", fontsize=9)
        ax.set_ylabel("spread (log)")
    axes[-1].set_xlabel("date (grey: the first training window)")
    plt.show()


def folds(cfg, n_days):
    T, step = cfg["train_days"], cfg["step_days"]
    out = []
    for k, te in enumerate(range(T, n_days - 2, step)):
        if min(step, n_days - te) < cfg["min_fold_days"]:
            break
        out.append((k, te - T, te, min(te + step, n_days)))
    return out


def plot_folds(cfg, jt, max_show=12):
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    f = folds(cfg, len(jt))
    fig, ax = plt.subplots(figsize=(11, 0.35 * min(len(f), max_show) + 1.2))
    for i, (k, a, b, c) in enumerate(f[:max_show]):
        ax.plot([jt.index[a], jt.index[b - 1]], [i, i], color=GREY, linewidth=5, solid_capstyle="butt")
        ax.plot([jt.index[b], jt.index[c - 1]], [i, i], color=THIRD, linewidth=5, solid_capstyle="butt")
    ax.set_yticks(range(min(len(f), max_show)), [f"fold {k}" for k, *_ in f[:max_show]], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("date")
    ax.set_title(f"walk-forward: {len(f)} folds; grey: {cfg['train_days']} training days, green: {cfg['step_days']} test days "
                 f"(first {min(len(f), max_show)} shown)", loc="left", fontsize=9)
    plt.show()
    return f


# ── one fold in detail ────────────────────────────────────────────────────────

def fold_arrays(cfg, jt, row, variant, fold):
    import run_hmm_config as rc
    f = folds(cfg, len(jt))[fold]
    k, a, te, c = f
    u_raw = rc.spread(cfg, jt, row, variant, slice(a, te))
    u = u_raw - float(np.mean(u_raw[a:te]))
    return u_raw, u[a:te], u[te:c], jt.index[a:te], jt.index[te:c]


def fit_fold(cfg, u_tr):
    import hmm_general as hg
    st = hg.Settings(cfg)
    return st, hg.fit_hmm(u_tr[1:], u_tr[:-1], st)


def params_table(fit, st) -> pd.DataFrame:
    rows = []
    for s in range(st.S):
        om, al, be = fit["garch"][s]
        phi, mu = fit["phi"][s], fit["mu"][s]
        rows.append({"state": s, "type": st.types[s], "errors": st.emissions[s], "mu": mu, "phi": phi,
                     "equilibrium mu/(1-phi)": mu / (1 - phi) if phi < 1 else np.nan,
                     "half life (days)": np.log(0.5) / np.log(phi) if 0 < phi < 1 else np.nan,
                     "omega": om, "alpha": al, "beta": be, "alpha+beta": al + be,
                     "nu": fit["nu"][s] if st.emissions[s] == "student_t" else np.nan,
                     "share of training days": float(fit["gamma"][s].mean())})
    return pd.DataFrame(rows).set_index("state")


def plot_states(fit, st, dates, u_tr):
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    cols = [REAL, NULL, THIRD, FOURTH, GREY]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    axes[0].plot(dates[1:], u_tr[1:], color=GREY, linewidth=0.8)
    axes[0].set_ylabel("spread, centred")
    g = fit["gamma"]
    bottom = np.zeros(g.shape[1])
    for s in range(st.S):
        axes[1].fill_between(dates[1:], bottom, bottom + g[s], color=cols[s % len(cols)], alpha=0.7, linewidth=0,
                             label=f"state {s} ({st.types[s]}, {st.emissions[s]})")
        bottom += g[s]
    axes[1].set_ylabel("smoothed state probability")
    axes[1].set_xlabel("date (training days of this fold)")
    axes[1].legend(fontsize=7, loc="upper right")
    plt.show()


# ── forecast densities on a calm and a volatile day ───────────────────────────

def baseline_paths(cfg, u_tr, u_te, fold):
    """The Student t AR(1)+GARCH and the random walk + GARCH forecasts of one fold: (mean, variance[, nu]) per day."""
    import hmm_lib as hl
    import run_hmm_step3 as r3
    hl.H["fit_garch"].__defaults__ = (cfg["baseline_garch_restarts"],)
    lag = np.r_[u_tr[-1], u_te[:-1]]
    # random walk + GARCH (as hl.rw_garch_days)
    np.random.seed(fold)
    resid = np.diff(u_tr)
    g = hl.H["fit_garch"](resid)
    h = hl._garch_init(resid, *g)
    rw = []
    for i, y in enumerate(u_te):
        rw.append((lag[i], h))
        h = max(g[0] + g[1] * (y - lag[i]) ** 2 + g[2] * h, hl.EPS)
    # Student t AR(1)+GARCH (as r3.ar1_tgarch_days)
    np.random.seed(cfg["tgarch_seed_offset"] + fold)
    y_ar, x_ar = u_tr[1:], u_tr[:-1]
    phi = float(np.clip(np.cov(x_ar, y_ar)[0, 1] / (np.var(x_ar) + hl.EPS), -0.9999, 0.9999))
    mu = float(np.mean(y_ar - phi * x_ar))
    resid = u_tr[1:] - mu - phi * u_tr[:-1]
    om, al, be, nu = r3.fit_tgarch(resid, cfg["tgarch_restarts"], cfg["tgarch_nu_bounds"])
    h = hl._garch_init(resid, om, al, be)
    tg = []
    for i, y in enumerate(u_te):
        m = mu + phi * lag[i]
        tg.append((m, h, nu))
        h = max(om + al * (y - m) ** 2 + be * h, hl.EPS)
    return rw, tg


def plot_densities(cfg, st, fit, u_tr, u_te, dates_te, fold):
    import hmm_general as hg
    import hmm_lib as hl
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    form = cfg["forecast_variance"][0]
    hm = hg.hmm_days(u_tr, u_te, st, (form,), hl.crps_mixture, fit=fit)
    dens = hm[form][2]
    rw, tg = baseline_paths(cfg, u_tr, u_te, fold)
    sd = np.array([np.sqrt(np.sum(w * (v + m ** 2)) - np.sum(w * m) ** 2) for w, m, v in dens])
    days = {"calm day": int(np.argmin(sd)), "volatile day": int(np.argmax(sd))}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, (title, i) in zip(axes, days.items()):
        w, m, v = dens[i]
        centre, wide = float(np.sum(w * m)), 6 * max(sd[i], np.sqrt(tg[i][1]), np.sqrt(rw[i][1]))
        x = np.linspace(centre - wide, centre + wide, 800)
        p = np.zeros_like(x)
        for s in range(st.S):
            if st.emissions[s] == "gaussian":
                p += w[s] * norm.pdf(x, m[s], np.sqrt(v[s]))
            else:
                sc = np.sqrt(v[s] * (fit["nu"][s] - 2) / fit["nu"][s])
                p += w[s] * student_t.pdf((x - m[s]) / sc, fit["nu"][s]) / sc
        tm, th, tnu = tg[i]
        tsc = np.sqrt(th * (tnu - 2) / tnu)
        ax.plot(x, p, color=REAL, label="HMM mixture")
        ax.plot(x, student_t.pdf((x - tm) / tsc, tnu) / tsc, color=FOURTH, label=f"Student t AR(1)+GARCH (nu {tnu:.1f})")
        ax.plot(x, norm.pdf(x, rw[i][0], np.sqrt(rw[i][1])), color=NULL, label="random walk + GARCH")
        ax.axvline(u_te[i], color=GREY, linestyle="--", linewidth=1, label="what happened")
        ax.set_title(f"{title}: {dates_te[i].date()} (HMM weights {np.round(w, 2).tolist()})", loc="left", fontsize=9)
        ax.set_xlabel("spread tomorrow (centred)")
    axes[0].set_ylabel("forecast density")
    axes[0].legend(fontsize=7)
    plt.show()


# ── scores per fold and the Student t comparison ──────────────────────────────

def run_folds(cfg, jt, row, variant, max_folds):
    import hmm_general as hg
    import run_hmm_config as rc
    st = hg.Settings(cfg)
    f = folds(cfg, len(jt))[:max_folds]
    daily, extras = [], []
    u_fixed = rc.spread(cfg, jt, row, variant) if (variant == "a" or cfg["hedge_ratio_b"] != "per_fold_ols") else None
    for k, a, te, c in f:
        u_raw = u_fixed if u_fixed is not None else rc.spread(cfg, jt, row, variant, slice(a, te))
        r, extra = rc.fold_scores(cfg, st, u_raw, te, k)
        for m, (ls, cr) in r.items():
            daily.append(pd.DataFrame({"fold": k, "model": m, "date": jt.index[te:te + len(ls)], "ls": ls, "crps": cr}))
        extras.append({"fold": k, **extra})
    return pd.concat(daily, ignore_index=True), extras


def fold_table(daily) -> pd.DataFrame:
    return daily.pivot_table(index="fold", columns="model", values="ls", aggfunc="mean").round(3)


def plot_t_comparison(daily):
    import hmm_lib as hl
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    w = daily.pivot_table(index="date", columns="model", values="ls")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    rows = []
    for base, col in (("ar1_garch", NULL), ("ar1_tgarch", FOURTH), ("rw_garch", GREY)):
        if base in w:
            d = (w["hmm"] - w[base]).dropna()
            ax.plot(d.index, d.cumsum(), color=col, label=f"HMM minus {base}")
            m, se, z, p = hl.dm_test(d.values)
            rows.append({"baseline": base, "mean daily lift": m, "DM z": z, "p": p, "days": len(d)})
    ax.axhline(0, color=GREY, linewidth=0.6)
    ax.set_ylabel("cumulative log score difference")
    ax.set_xlabel("date (test days of the folds run)")
    ax.legend(fontsize=8)
    plt.show()
    return pd.DataFrame(rows)


# ── points for you to check ───────────────────────────────────────────────────

def checks(cfg, meta, extras, st, tol=1e-6) -> pd.DataFrame:
    rows = []
    lo, hi = cfg["phi_bounds"]
    _, amax, bmax = cfg["garch_mstep_bounds"]
    nlo, nhi = cfg["t_nu_bounds"]
    for e in extras:
        h, k = e["hmm"], e["fold"]
        for s in range(st.S):
            if st.types[s] == "ou" and (h["phi"][s] <= lo + tol or h["phi"][s] >= hi - tol):
                rows.append((k, "fit on a boundary", f"state {s}: phi = {h['phi'][s]:.4f} (bounds {lo}, {hi})"))
            om, al, be = h["garch"][s]
            if al >= amax - tol or be >= bmax - tol:
                rows.append((k, "fit on a boundary", f"state {s}: GARCH alpha {al:.3f}, beta {be:.4f} (bounds {amax}, {bmax})"))
            if st.emissions[s] == "student_t" and (h["nu"][s] <= nlo + 1e-3 or h["nu"][s] >= nhi - 1e-3):
                rows.append((k, "fit on a boundary", f"state {s}: nu = {h['nu'][s]:.2f}"))
            if h["state_share"][s] < 0.02:
                rows.append((k, "state unused", f"state {s} ({st.types[s]}): {h['state_share'][s]:.1%} of training days"))
        if len(st.ou) >= 2:
            a, b = st.ou[:2]
            if abs(h["phi"][a] - h["phi"][b]) < 0.01 and abs(h["mu"][a] - h["mu"][b]) < 1e-3:
                rows.append((k, "states collapse", f"OU states {a} and {b} have nearly equal mu and phi"))
        lls = [r["log_ll"] for r in h["restarts"]]
        if len(lls) == 1:
            rows.append((k, "restarts", "one restart only: stability cannot be checked (set restarts above 1)"))
        elif max(lls) - min(lls) > 1.0:
            rows.append((k, "unstable restarts", f"log likelihoods over restarts range {min(lls):.1f} to {max(lls):.1f}"))
        if any(not r["converged"] for r in h["restarts"]):
            rows.append((k, "not converged", f"EM hit em_max_iter = {cfg['em_max_iter']} in some restart"))
        if "tgarch_nu" in e and (e["tgarch_nu"] <= cfg["tgarch_nu_bounds"][0] + 1e-3 or e["tgarch_nu"] >= cfg["tgarch_nu_bounds"][1] - 1e-3):
            rows.append((k, "fit on a boundary", f"Student t baseline: nu = {e['tgarch_nu']:.2f}"))
    ref, _ = hmm_cfg.load(hmm_cfg.RERUN3)
    for key in cfg:
        if key in NOT_ORIGINAL or (cfg[key] != ref.get(key) and "hmm_level" in meta.get(key, {}).get("chosen_by", "")):
            rows.append(("all", "differs from your hmm_level.py", f"{key} = {cfg[key]} (original: {meta.get(key, {}).get('original', '')})"))
    return pd.DataFrame(rows, columns=["fold", "check", "detail"])


# ── presentation helpers (added 30 Nov for the presentable version) ───────────

KEY_SETTINGS = ("screen_start", "screen_end", "screen_logic", "drop_hedge_ratio_below", "hedge_ratio_sign", "test_start",
                "spread_variants", "hedge_ratio_b", "centring", "train_days", "step_days", "states", "state_errors",
                "restarts", "em_max_iter", "garch_mstep_bounds", "forecast_variance", "baselines", "rule_baselines", "bh_q")


def key_table(cfg, meta, ref=None) -> pd.DataFrame:
    """The settings that matter most for reading the result, with what they do."""
    t = hmm_cfg.table(cfg, meta, ref)
    return t[t.setting.isin(KEY_SETTINGS)][["setting", "value", "differs_from_rerun3", "does"]].reset_index(drop=True)


def describe_fold(fit, st, cfg) -> str:
    """A few sentences on one fitted fold: what each state is, how much it is used, and whether the fit is trustworthy."""
    parts = []
    for s in range(st.S):
        phi, mu, share = fit["phi"][s], fit["mu"][s], float(fit["gamma"][s].mean())
        om, al, be = fit["garch"][s]
        vol = np.sqrt(om / max(1 - al - be, 1e-6)) if al + be < 1 else np.nan
        if st.types[s] == "rw":
            parts.append(f"state {s} is the random walk state and covers {share:.0%} of the training days")
        else:
            hl = np.log(0.5) / np.log(phi) if 0 < phi < 1 else np.nan
            parts.append(f"state {s} reverts with a half life of {hl:.1f} days towards {mu / (1 - phi):+.3f} and covers {share:.0%}")
        if np.isfinite(vol):
            parts[-1] += f" (long run daily sd {vol:.4f})"
    r = fit["restarts"]
    conv = sum(x["converged"] for x in r)
    _, amax, bmax = cfg["garch_mstep_bounds"]
    bound = [s for s in range(st.S) if fit["garch"][s][1] >= amax - 1e-6 or fit["garch"][s][2] >= bmax - 1e-6]
    text = "; ".join(parts) + "."
    text += f" EM converged in {conv} of {len(r)} restart(s) (cap {cfg['em_max_iter']} iterations)."
    if bound:
        text += f" The GARCH parameters of state(s) {', '.join(map(str, bound))} sit on their bounds, so the bounds, not the data, shape them."
    return text


def _shares(per, alpha):
    import hmm_lib as hl
    rows = []
    per = per.assign(base_kind=per.baseline.str.split(":").str[0])
    for (variant, base, metric), g in per.groupby(["variant", "base_kind", "metric"]):
        rej = hl.bh(g.p.values, alpha)
        better, worse = rej & (g.dm_z.values > 0), rej & (g.dm_z.values < 0)
        lo, hi = hl.wilson(int(better.sum()), len(g))
        rows.append({"variant": variant, "baseline": base, "metric": metric, "pairs": len(g), "share_better": better.mean(),
                     "lo90": lo, "hi90": hi, "share_worse": worse.mean(), "median_lift": float(np.median(g.lift))})
    return pd.DataFrame(rows)


def overview(cfg, s) -> tuple:
    """Rerun 3's stored per pair tests (its model settings), on the pairs and spread variants of cfg: shares of pairs
    where the HMM is significantly better or worse than each baseline after BH, and the decision rule."""
    import hmm_summary3 as h3
    per = pd.read_csv(ROOT / "results" / "narrative" / "route" / "hmm3_per_pair.csv")
    pairs = set(s[s.test_set.astype(bool)].pair)
    per = per[per.pair.isin(pairs) & per.variant.isin(cfg["spread_variants"]) & (per.hmm == "hmm")]
    return _shares(per, cfg["bh_q"]), h3.rule(per), len(pairs)


BASE_NAMES = {"ar1_garch": "AR(1)+GARCH", "ar1_trend_garch": "AR(1)+GARCH, linear trend",
              "ar1_localmean_garch": "AR(1)+GARCH, 63 day local mean", "best_ar": "best AR, chosen on the first half",
              "rw_garch": "random walk + GARCH", "ar1_tgarch": "Student t AR(1)+GARCH"}


def plot_overview(sh):
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    order = ["ar1_garch", "ar1_trend_garch", "ar1_localmean_garch", "best_ar", "rw_garch", "ar1_tgarch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, metric, title in zip(axes, ("log_score", "crps"), ("log score (the shape of the forecast)", "CRPS (where it is centred)")):
        g = sh[sh.metric == metric].set_index("baseline").reindex(order).dropna(subset=["pairs"])
        y = np.arange(len(g))[::-1]
        ax.errorbar(g.share_better, y, xerr=[g.share_better - g.lo90, g.hi90 - g.share_better], fmt="o", color=REAL,
                    capsize=3, label="HMM significantly better")
        ax.plot(g.share_worse, y, "s", color=NULL, label="HMM significantly worse")
        ax.axvline(0.5, color=GREY, linestyle="--", linewidth=0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_yticks(y, [BASE_NAMES.get(b, b) for b in g.index], fontsize=8)
        ax.set_xlabel("share of the clean pairs (BH 10%)")
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].legend(fontsize=7, loc="lower right")
    plt.show()
