"""Helpers for the CNN procedure notebook (notebooks/cnn_procedure/cnn_procedure.ipynb).

The step by step figures recompute one series and one window from the current config with the same functions
the run uses (build.py); results come from the stored predictions, histories and analysis files of run 1;
the quick retrain calls train.run on a small share of the training tickers.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT)]
import cnn_cfg  # noqa: E402

PRIVATE = ROOT / "outputs" / "narrative" / "cnn_oos"
RES = ROOT / "results" / "narrative" / "cnn_oos"
POC = Path(os.environ.get("RR_POC_DIR", ROOT.parent / "poc"))   # the PoC folder (not in this repo)


def _plt():
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.style()
    return plt


def colours():
    import figstyle
    return figstyle.REAL, figstyle.NULL, figstyle.THIRD, figstyle.FOURTH, figstyle.TEXT2


# ── (b) the decision table ────────────────────────────────────────────────────

DECISIONS = [
    ("Input length", "the network sees days 1 to 106 of each 126 day window", "narrative/cnn_oos/build.py", r"^N, M, H = ",
     "the whole 126 day window", "you (instructions)", "a longer target (fewer input days), or a separate future window"),
    ("Input scaling", "z-scored with the mean and sd of days 1 to 106 only", "narrative/cnn_oos/build.py", r"^def zscore_inputs",
     "z-scored over all 126 days", "you (instructions)", "scaling by a longer history"),
    ("Target", "relative MAE gain of 20 one step OU forecasts over the random walk, parameters frozen from days 1 to 106",
     "narrative/cnn_oos/build.py", r"^def _scores", "the in-window relative MAE gain (the label)", "you (instructions)",
     "a likelihood or CRPS target as the primary"),
    ("Detrending V1", "the least squares line on days 1 to 106, extended", "narrative/cnn_oos/build.py", r"^def v1_fit",
     "the line on all 126 days", "you (instructions)", "no detrending"),
    ("Detrending V2", "V1 on windows passing a drift cap and a slope consistency filter", "narrative/cnn_oos/build.py",
     r"^def v2_pass", "none", "you (instructions; thresholds yours, reading of 'whichever is smaller' from the design)",
     "other thresholds; filtering on the target days (look-ahead)"),
    ("Detrending V3", "the mean daily change over the 756 days before the window, no in-window line",
     "narrative/cnn_oos/build.py", r"^def v3_fit", "none", "you (instructions)", "1 or 5 years of history"),
    ("Target clip", "training targets clipped to their 1st and 99th percentiles", "narrative/cnn_oos/train.py",
     r"lo, hi = np.percentile", "a fixed clip [-0.05, 0.30]", "design (DESIGN.md)", "your fixed clip, or no clip"),
    ("Split by dates", "train and validation need their last target day before 2020; test its first target day from 2020",
     "narrative/cnn_oos/train.py", r"^def split", "by the window midpoint", "you (instructions)", "a gap between the periods"),
    ("Ticker split", "your seed 42 split, 80/10/10", str(POC / "train_phase3_C.py"), r"rng = np.random.default_rng\(42\)",
     "the same", "you (the PoC)", "a different seed or a time only split"),
    ("Architecture", "your Phase3CNN unchanged", str(POC / "train_phase3_C.py"), r"^class Phase3CNN", "the same", "you (the PoC)",
     "a TCN, or a smaller network"),
    ("Training", "Huber 0.02, Adam 1e-3, cosine to 1e-5, at most 30 epochs, patience 5, batch 512",
     "narrative/cnn_oos/train.py", r"^def train_cnn", "the same", "you (the PoC)", "a tuned schedule"),
    ("Early stopping", "on the validation tickers, before the cutoff; never on test", "narrative/cnn_oos/train.py",
     r"if vl < best", "the same", "you (the PoC)", "a time based validation fold"),
    ("Training seed", "one seed (0)", "narrative/cnn_oos/train.py", r"^CLIP_PCT, SEED", "unseeded", "design (run 1)",
     "several seeds and their spread"),
    ("Baseline 1", "the in-window gain of the same fit as the prediction", "narrative/cnn_oos/train.py", r"\"baseline1\": b1",
     "none", "you (instructions)", "a fitted mapping from the in-window gain"),
    ("Baseline 2", "your four features; linear regression (rank, R^2), balanced logistic (AUC)", "narrative/cnn_oos/train.py",
     r"lin = LinearRegression", "a balanced logistic regression", "design (DESIGN.md) on your features", "gradient boosting"),
    ("Null", "sign flip of every series, windows rebuilt, its own CNN", "narrative/cnn_oos/build.py", r"X = flipped\(X",
     "none", "you (instructions)", "a block bootstrap null"),
    ("Intervals", "2,000 draws of test months, real and null drawn together", "narrative/cnn_oos/report.py", r"^def boot",
     "none", "design (DESIGN.md)", "a block bootstrap over tickers"),
    ("Decision rule", "CNN beats both baselines and the null (90% intervals of the differences above 0), on V1",
     "narrative/cnn_oos/report.py", r"\"cnn_counts\"", "none", "you (instructions); locked", "one sided tests with a correction"),
]


def _line(path, pattern):
    p = Path(path) if Path(path).is_absolute() else ROOT / path
    try:
        for i, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(pattern, l):
                return f"{p.name}:{i}"
    except OSError:
        pass
    return f"{p.name}"


def decision_table() -> pd.DataFrame:
    return pd.DataFrame([{"decision": d, "what was done": w, "file:line": _line(f, pat), "your PoC": poc, "who decided": who,
                          "alternative not taken": alt} for d, w, f, pat, poc, who, alt in DECISIONS])


# ── (c) step by step ──────────────────────────────────────────────────────────

def one_series(i=0):
    import poc_lib as pl
    for j, (tk, X) in enumerate(pl.ff_portfolio_series()):
        if j == i:
            return tk, X


def plot_series_windows(tk, X, cfg, k_window, show=4):
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    N, step = cfg["window_days"], cfg["window_step"]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(X.index, X.values, color=REAL, linewidth=0.8)
    for n in range(show):
        s = k_window * step + n * 40 * step
        if s + N >= len(X):
            break
        ax.axvspan(X.index[s], X.index[s + cfg["input_days"] - 1], color=GREY, alpha=0.18, linewidth=0)
        ax.axvspan(X.index[s + cfg["input_days"]], X.index[s + N - 1], color=THIRD, alpha=0.35, linewidth=0)
    ax.set_ylabel("log index (excess returns)")
    ax.set_xlabel("date")
    ax.set_title(f"{tk}: windows of {N} days every {step} days (a few shown); grey: input days, green: target days",
                 loc="left", fontsize=9)
    plt.show()


def window(X, cfg, k_window):
    s = k_window * cfg["window_step"]
    return X.index[s:s + cfg["window_days"]], X.values[s:s + cfg["window_days"]].astype(float), s


def explain_window(dates, w, cfg):
    """Fit V1 on the input days, freeze, and score the target days; returns the numbers and draws the figure."""
    import build as b
    b.apply_config(cfg)
    M, N = cfg["input_days"], cfg["window_days"]
    f = b.v1_fit(w[None, :])
    Tc = np.arange(M) - (M - 1) / 2
    k = np.arange(N) - (M - 1) / 2
    c, slope, phi = w[:M].mean(), f["slope"][0], f["phi"][0]
    line = c + slope * k
    R = w - line
    Y = R - R[:M].mean()
    ein_ou, ein_rw = Y[1:M] - phi * Y[:M - 1], Y[1:M] - Y[:M - 1]
    s_ou, s_rw = np.sqrt(np.mean(ein_ou ** 2)), np.sqrt(np.mean(ein_rw ** 2))
    prev, act = Y[M - 1:N - 1], Y[M:]
    f_ou, f_rw = phi * prev, prev
    e_ou, e_rw = act - f_ou, act - f_rw
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.plot(dates, w, color=REAL, linewidth=1, label="log index")
    ax.plot(dates[:M], line[:M], color=FOURTH, label=f"line fitted on days 1 to {M}")
    ax.plot(dates[M - 1:], line[M - 1:], color=FOURTH, linestyle="--", label="the line, frozen and extended")
    ax.fill_between(dates, line + R[:M].mean() - np.std(Y[:M]), line + R[:M].mean() + np.std(Y[:M]), color=FOURTH, alpha=0.1,
                    linewidth=0, label="+/- 1 sd of the detrended input days")
    ax.axvspan(dates[M], dates[-1], color=THIRD, alpha=0.12, linewidth=0)
    ax.set_ylabel("log index")
    ax.set_title(f"the window; phi = {phi:.3f} (fitted on days 1 to {M}, frozen)", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    t = np.arange(M + 1, N + 1)
    ax.plot(t, act, "o-", color=REAL, markersize=3, label="actual (detrended)")
    ax.plot(t, f_ou, "s", color=THIRD, markersize=4, label="OU forecast: phi times yesterday")
    ax.plot(t, f_rw, "x", color=NULL, markersize=5, label="random walk forecast: yesterday")
    for i in range(len(t)):
        ax.plot([t[i] - 0.15, t[i] - 0.15], [f_ou[i], act[i]], color=THIRD, linewidth=1)
        ax.plot([t[i] + 0.15, t[i] + 0.15], [f_rw[i], act[i]], color=NULL, linewidth=1)
    ax.axhline(0, color=GREY, linewidth=0.6)
    ax.set_xlabel("day of the window (target days)")
    ax.set_ylabel("detrended level")
    ax.set_title("one step forecasts on the target days; vertical lines: errors", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    plt.show()
    mae_ou, mae_rw = np.abs(e_ou).mean(), np.abs(e_rw).mean()
    return pd.Series({"phi": phi, "slope per day": slope, "sigma OU (input days)": s_ou, "sigma RW (input days)": s_rw,
                      "MAE OU (target days)": mae_ou, "MAE RW (target days)": mae_rw,
                      "target: (MAE_RW - MAE_OU) / MAE_RW": (mae_rw - mae_ou) / mae_rw,
                      "the same from build.py": f["mae"][0], "secondary: CRPS skill": f["crps"][0],
                      "Baseline 1: in-window gain": f["inwin"][0]})


def variants_table(X, s, cfg):
    """The same window under V1, V2 (with its filter quantities) and V3."""
    import build as b
    b.apply_config(cfg)
    vals = X.values.astype(float)
    N, M = cfg["window_days"], cfg["input_days"]
    W = vals[s:s + N][None, :]
    mu_pre = (vals[s] - vals[0]) / s if s >= cfg["v2_pre_min_days"] else np.nan
    mu_3y = (vals[s] - vals[s - cfg["v3_pre_days"]]) / cfg["v3_pre_days"] if s >= cfg["v3_pre_days"] else np.nan
    f1, f3 = b.v1_fit(W), b.v3_fit(W, np.array([mu_3y]))
    s1, s2 = b._half_slopes(W[:, :M])
    cap = min(cfg["v2_drift_cap"], cfg["v2_drift_multiple"] * abs(mu_pre) * 252) if np.isfinite(mu_pre) else np.nan
    p2 = bool(b.v2_pass(W[:, :M], f1["slope"], np.array([mu_pre]))[0])
    return pd.DataFrame({
        "V1 (in-window line)": {"target": f1["mae"][0], "in-window gain": f1["inwin"][0], "used": True},
        "V2 (filter)": {"target": f1["mae"][0], "in-window gain": f1["inwin"][0], "used": p2,
                        "annualized drift |b|*252": abs(f1["slope"][0]) * 252, "cap": cap, "half slopes": f"{s1[0]:.5f}, {s2[0]:.5f}"},
        "V3 (pre-window drift)": {"target": f3["mae"][0], "in-window gain": f3["inwin"][0], "used": bool(f3["ok"][0]),
                                  "drift per day (3 years before)": mu_3y}})


def plot_flip(tk, X, cfg, k_window, seed=None):
    from poc_beyond_window import flipped
    import build as b
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    seed = cfg["null_seed_base"] if seed is None else seed
    Xf = flipped(X, seed)
    d, w, s = window(X, cfg, k_window)
    _, wf, _ = window(Xf, cfg, k_window)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    axes[0].plot(X.index, X.values, color=REAL, linewidth=0.7, label="real")
    axes[0].plot(Xf.index, Xf.values, color=NULL, linewidth=0.7, label="sign flipped")
    axes[0].axvspan(d[0], d[-1], color=GREY, alpha=0.2, linewidth=0)
    axes[0].legend(fontsize=7)
    axes[0].set_ylabel("log index")
    axes[1].plot(d, w - w[0], color=REAL, label="real window")
    axes[1].plot(d, wf - wf[0], color=NULL, label="the same window, sign flipped")
    axes[1].axvspan(d[cfg["input_days"]], d[-1], color=THIRD, alpha=0.12, linewidth=0)
    axes[1].legend(fontsize=7)
    axes[1].set_ylabel("change since the window start")
    plt.show()
    b.apply_config(cfg)
    fr, ff = b.v1_fit(w[None, :]), b.v1_fit(wf[None, :])
    return pd.DataFrame({"real": {"phi": fr["phi"][0], "target": fr["mae"][0], "in-window gain": fr["inwin"][0]},
                         "sign flip": {"phi": ff["phi"][0], "target": ff["mae"][0], "in-window gain": ff["inwin"][0]}})


def split_timeline(cfg, sample="real", private=PRIVATE):
    import train as tr
    tr.apply_config(cfg)
    tr.WINDOWS = private
    D = tr.load(sample)
    sp = tr.split(D)
    ok, _, _, _ = tr.variant_rows(D, "v1")
    lab = np.where(ok, sp, "not used")
    lab = np.where(lab == "unused", "dropped (other tickers or crossing the cutoff)", lab)
    df = pd.DataFrame({"month": pd.to_datetime(D["d107"]).to_period("Y").astype(str), "split": lab})
    t = df.groupby(["month", "split"]).size().unstack(fill_value=0)
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    cols = {"train": REAL, "val": FOURTH, "test": THIRD, "dropped (other tickers or crossing the cutoff)": GREY, "not used": NULL}
    fig, ax = plt.subplots(figsize=(11, 3.6))
    bottom = np.zeros(len(t))
    for c in [c for c in cols if c in t]:
        ax.bar(t.index, t[c].values, bottom=bottom, color=cols[c], label=c, width=0.8)
        bottom += t[c].values
    ax.set_xticks(range(0, len(t), 3), t.index[::3], rotation=45, fontsize=7)
    ax.set_ylabel("windows (by year of the first target day)")
    ax.legend(fontsize=7)
    ax.set_title(f"the split on a timeline (V1, {sample}); cutoff {cfg['cutoff']}", loc="left", fontsize=9)
    plt.show()
    return pd.Series(lab).value_counts()


def architecture(cfg):
    import torch
    import poc_lib as pl
    model = pl.train_defs()["Phase3CNN"]()
    rows = []
    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: rows.append((n, type(mod).__name__, tuple(o.shape),
                                                                      sum(p.numel() for p in mod.parameters(recurse=False)))))
             for n, m in model.named_modules() if len(list(m.children())) == 0]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, cfg["input_days"]))
    for h in hooks:
        h.remove()
    t = pd.DataFrame(rows, columns=["layer", "type", "output shape (batch, channels, days)", "parameters"])
    return t, sum(p.numel() for p in model.parameters())


def loss_curves(names=("v1_real", "v1_null", "v3_real", "v3_null"), extra=None):
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    cols = {"v1_real": REAL, "v1_null": NULL, "v3_real": THIRD, "v3_null": FOURTH}
    for n in names:
        f = RES / f"train_{n}.json"
        if f.exists():
            h = pd.DataFrame(json.loads(f.read_text())["history"])
            ax.plot(h.epoch, h.val_loss, "o-", color=cols.get(n, GREY), label=f"{n}: validation loss (run 1)")
    if extra is not None and extra.exists():
        h = pd.DataFrame(json.loads(extra.read_text())["history"])
        ax.plot(h.epoch, h.val_loss, "s--", color=GREY, label="v1_real retrained: validation")
        if "train_loss" in h:
            ax.plot(h.epoch, h.train_loss, "^:", color=GREY, label="v1_real retrained: training")
    ax.set_xlabel("epoch")
    ax.set_ylabel("Huber loss")
    ax.set_title("loss curves (run 1 stored only the validation loss; the retrain also the training loss)", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    plt.show()


# ── (d) results ───────────────────────────────────────────────────────────────

def results_tables():
    m = pd.read_csv(RES / "metrics.csv", keep_default_na=False)
    v = pd.read_csv(RES / "verdict.csv")
    d = pd.read_csv(RES / "differences.csv")
    wide = m[m.metric.isin(["spearman", "r2", "auc"])].pivot_table(index=["variant", "model"], columns=["sample", "metric"],
                                                                   values="value").round(3)
    return wide, d[d.metric == "spearman"].round(3), v


def plot_binned(variant="v1", bins=10):
    plt = _plt()
    REAL, NULL, THIRD, FOURTH, GREY = colours()
    fig, ax = plt.subplots(figsize=(8, 4))
    for s, col, lab in (("real", REAL, "real"), ("null", NULL, "sign flip null")):
        p = pd.read_parquet(PRIVATE / f"pred_{variant}_{s}.parquet")
        b = pd.qcut(p.cnn.rank(method="first"), bins, labels=False)
        g = p.groupby(b).agg(pred=("cnn", "mean"), target=("target", "mean"), sd=("target", "std"), n=("target", "size"))
        ax.errorbar(g.pred, g.target, yerr=1.645 * g.sd / np.sqrt(g.n), fmt="o-", color=col, capsize=3, label=lab)
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], color=GREY, linewidth=0.6, linestyle=":")
    ax.set_xlabel("CNN prediction (mean per decile of the prediction)")
    ax.set_ylabel("actual target (mean, 90% interval)")
    ax.set_title(f"{variant.upper()}: test windows binned by the CNN's prediction", loc="left", fontsize=9)
    ax.legend(fontsize=8)
    plt.show()


# ── (e) quick retrain ─────────────────────────────────────────────────────────

def quick_retrain(cfg, frac=0.05, epochs=3, variant="v1", sample="real"):
    """Retrain on a share of the training tickers with the current config and with run 1's, same subset; compare."""
    import train as tr
    from scipy.stats import spearmanr
    ref, _ = cnn_cfg.load(cnn_cfg.RUN1)
    out = {}
    for label, c in (("run 1 settings", ref), ("current settings", cfg)):
        if label == "current settings" and not cnn_cfg.diff(cfg, ref):
            out[label] = out["run 1 settings"]
            continue
        tr.apply_config(c)
        tr.WINDOWS = PRIVATE
        pred, info = tr.run(variant, sample, train_frac=frac, max_epochs=epochs, write=False)
        out[label] = {"train windows": info["train"], "epochs run": len(info["history"]),
                      "CNN rank corr. (test)": spearmanr(pred.cnn, pred.target).statistic,
                      "Baseline 2 rank corr. (test)": spearmanr(pred.baseline2_linear, pred.target).statistic,
                      "best validation loss": min(h["val_loss"] for h in info["history"])}
    tr.apply_config(cfg)
    return pd.DataFrame(out)


# ── 3. the trend analysis (stored) ────────────────────────────────────────────

def trend_tables():
    dec = pd.read_csv(RES / "trend_deciles.csv", keep_default_na=False)
    part = pd.read_csv(RES / "trend_partial.csv", keep_default_na=False)
    brk = pd.read_csv(RES / "trend_breakdown.csv", keep_default_na=False)
    return dec, part, brk
