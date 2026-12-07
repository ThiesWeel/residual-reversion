"""Figures, tables and quoted numbers for notebooks/02_assessing_ou.ipynb, one call each.

Reads only aggregate results (results/narrative/cnn_crsp/v2/): fold level and test period summaries, no per stock
rows, no identifiers. The notebook builder that used these (make_cnn_tcn_presentation.py) and its text test are archived in
archive/notebook_builders/; notebooks/02_assessing_ou.ipynb is now edited by hand.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = "results/narrative/cnn_crsp/v2"
COLORS = {"cnn": "#2a6fdb", "tcn": "#d9822b", "closure": "#59636e", "real": "#1f2328", "null": "#d9822b"}
LAB = {"base": "Base (half life 1 to 10 days)", "closure_scalars": "Plus closure, phi and gap as scalars",
       "n60": "Window 60 days", "h5": "H 5", "h20": "H 20", "screen_none": "Screen: none",
       "screen_al": "Screen: A&L, tau < 30", "screen_hl5": "Screen: half life < 5", "shape": "Input: shape only",
       "context": "Input: plus context"}
ORDER = list(LAB)
XLIM = (-0.06, 0.08)          # axis range of the difference plots; rows outside are marked
MAX_LAG = 60                  # lags shown in the attribution plot
MINUS = "−"
STATE = TEST = CHK = None


def load(results=RESULTS):
    """The three aggregate files. A missing file is an error: the notebook shows stored results only."""
    global STATE, TEST, CHK
    R = ROOT / results
    STATE = json.loads((R / "explore" / "state.json").read_text(encoding="utf-8"))
    TEST = json.loads((R / "explore" / "test_pick.json").read_text(encoding="utf-8"))
    CHK = json.loads((R / "checks" / "checks.json").read_text(encoding="utf-8"))
    return STATE, TEST, CHK


def setup(results=RESULTS):
    """Notebook setup: paths for the model code, plot style, quiet warnings, then the stored results."""
    import matplotlib.pyplot as plt
    warnings.filterwarnings("ignore")
    sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT)]
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#d8dee4", "axes.axisbelow": True, "font.size": 9})
    pd.set_option("display.width", 100)
    return load(results)


def s3(x):
    return f"{x:+.3f}".replace("-", MINUS)


def _iv(d):
    """(mean, lo, hi) from a [mean, lo, hi] list or a {mean, lo90, hi90} dict."""
    return tuple(d[:3]) if isinstance(d, list) else (d["mean"], d["lo90"], d["hi90"])


def _pct(x):
    return f"{100 * x:.0f}%"


# ------------------------------------------------------------------ numbers quoted in the text
def numbers(results=RESULTS):
    S, T, C = load(results)
    N = {"ci": "90%"}
    cfg = T["cfg"]
    N.update(H=str(cfg["H"]), N_win=str(cfg["N"]), M=str(cfg["N"] - cfg["H"]))
    met, dif = T["metrics"], T["differences"]
    N.update(clo_real=f"{met['real']['closure_spearman'][0]:.3f}", clo_null=f"{met['sign_flip']['closure_spearman'][0]:.3f}",
             cnn_real=f"{met['real']['cnn_spearman'][0]:.3f}", cnn_null=f"{met['sign_flip']['cnn_spearman'][0]:.3f}",
             y_pos_real=_pct(met["real"]["share_y_pos"][0]), y_pos_null=_pct(met["sign_flip"]["share_y_pos"][0]))
    for key, name in (("clo", "closure real minus null"), ("mc_real", "cnn minus closure, real"),
                      ("mc_null", "cnn minus closure, null"), ("rmn", "cnn real minus null"),
                      ("rmn_trend", "cnn real minus null, given trend")):
        m, lo, hi = _iv(dif[name])
        N.update({key: s3(m), f"{key}_lo": s3(lo), f"{key}_hi": s3(hi)})
    N.update(test_windows=f"{T['real_counts']['test']['windows']:,}", test_stocks=str(T["real_counts"]["test"]["stocks"]),
             dev_windows=f"{S['cnn']['base']['counts_real']['windows']:,}")

    pick = S["cnn"]["screen_al"]["summary"]
    N.update(clo_dev=s3(pick["closure_real_minus_null"]["mean"]), pick_lo=f"{pick['cnn_real_minus_null']['lo90']:+.4f}",
             pick_mc_real=s3(pick["cnn_minus_closure_real"]["mean"]), pick_mc_null=s3(pick["cnn_minus_closure_null"]["mean"]))
    gaps = [r["summary"]["cnn_minus_closure_real"]["mean"] - r["summary"]["cnn_minus_closure_null"]["mean"]
            for a in ("cnn", "tcn") for v, r in S[a].items() if v != "screen_hl5"]
    N["edge_gap_max"] = f"{max(gaps):.3f}"
    q = qualifying()
    N.update(n_qualify=str(int(q.qualifies.sum())), n_rows=str(len(q)))
    tcn = S["tcn"]
    N.update(n_tcn=str(len(tcn)), tcn_al_lo=f"{tcn['screen_al']['summary']['cnn_real_minus_null']['lo90']:+.5f}".replace("-", MINUS),
             tcn_null_ge=str(sum(r["summary"]["cnn_minus_closure_null"]["mean"] >= r["summary"]["cnn_minus_closure_real"]["mean"]
                                 for r in tcn.values())))

    row = C["rows"][0]
    K = C["checks_12"][row]["checks"]
    o, d1, dm = K["original"], K["from day M+1 (day 1 move left out)"], K["demeaned by date"]
    N.update(ck_cnn_orig=s3(o["model"]["real_minus_null"]["mean"]), ck_cnn_day1=s3(d1["model"]["real_minus_null"]["mean"]),
             ck_clo_orig=s3(o["closure"]["real_minus_null"]["mean"]), ck_clo_day1=s3(d1["closure"]["real_minus_null"]["mean"]),
             ck_clo_dm=s3(dm["closure"]["real_minus_null"]["mean"]), ck_cnn_dm=s3(dm["model"]["real_minus_null"]["mean"]),
             ck_day1_fall=_pct(1 - d1["model"]["real_minus_null"]["mean"] / o["model"]["real_minus_null"]["mean"]),
             ck_mc_orig=s3(o["model_minus_closure"]["real"]["mean"]), ck_mc_day1=s3(d1["model_minus_closure"]["real"]["mean"]),
             ck_mc_dm=s3(dm["model_minus_closure"]["real"]["mean"]),
             ck_mc_orig_null=s3(o["model_minus_closure"]["sign_flip"]["mean"]),
             ck_mc_dm_null=s3(dm["model_minus_closure"]["sign_flip"]["mean"]),
             ck_per_date=f"{C['checks_12'][row]['median_windows_per_group']:.0f}")
    A = C["attribution"]
    N.update(ig_corr=f"{C['profile_correlations'][f'{row}:real vs {row}:sign_flip']:.2f}",
             ig_last5_real=_pct(A[f"{row}:real"]["last5"]), ig_last5_null=_pct(A[f"{row}:sign_flip"]["last5"]))
    return N


def qualifying():
    """The pick rule applied to every row of the search (the notebook shows the same code)."""
    rows = []
    for arch in ("cnn", "tcn"):
        for v, r in STATE[arch].items():
            s = r["summary"]
            larger = s["cnn_minus_closure_real"]["mean"] > s["cnn_minus_closure_null"]["mean"]
            above = s["cnn_real_minus_null"]["lo90"] > 0
            rows.append({"model": arch.upper(), "variant": LAB[v], "qualifies": larger and above})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ tables
def window_counts():
    """Development windows for the setups that change the windows (the others, and the TCN, use the base windows)."""
    rows = {}
    for v in ("base", "n60", "h5", "h20", "screen_al", "screen_hl5"):
        c, n = STATE["cnn"][v]["counts_real"], STATE["cnn"][v]["counts_sign_flip"]
        rows[LAB[v]] = {"windows": f"{c['windows']:,}", "after filters, real": f"{c['pass_jump_and_screen']:,}",
                        "after filters, null": f"{n['pass_jump_and_screen']:,}", "stocks": f"{c['stocks']:,}"}
    return pd.DataFrame(rows).T.rename_axis("setup")


def null_table():
    """Test period: the target and the closure baseline, real against null."""
    m = TEST["metrics"]
    rows = {"mean target": ("mean_y", "{:+.3f}"), "share of windows that close": ("share_y_pos", "{:.0%}"),
            "closure baseline, rank correlation": ("closure_spearman", "{:+.3f}")}
    t = pd.DataFrame({lab: {k: f.format(m[s][key][0]).replace("-", MINUS) for k, s in (("real", "real"), ("null", "sign_flip"))}
                      for lab, (key, f) in rows.items()}).T
    return t


def exploration_table():
    """Point estimates per row; the intervals are in the forest plot."""
    rows = []
    for v in ORDER:
        for a in ("cnn", "tcn"):
            r = STATE[a].get(v)
            if r is None:
                continue
            s = r["summary"]
            rows.append({"variant": LAB[v], "model": a.upper(), "minus closure, real": s3(s["cnn_minus_closure_real"]["mean"]),
                         "minus closure, null": s3(s["cnn_minus_closure_null"]["mean"]),
                         "real minus null": s3(s["cnn_real_minus_null"]["mean"])})
    return pd.DataFrame(rows).set_index(["variant", "model"])


def test_conditions():
    """The decision rule of DESIGN.md on the test period."""
    D, V = TEST["differences"], TEST["verdict"]
    f = lambda d: "{:+.3f} ({:+.3f} to {:+.3f})".format(*_iv(d)).replace("-", MINUS)
    rows = [("1a. beats the closure baseline, real", "cnn minus closure, real", "beats_closure"),
            ("1b. beats four window features, real", "cnn minus four features, real", "beats_four_features"),
            ("2. real minus null above 0", "cnn real minus null", "beats_null"),
            ("3. as 2, given trend strength", "cnn real minus null, given trend", "beats_null_given_trend")]
    return pd.DataFrame({"90% interval": [f(D[k]) for _, k, _ in rows], "result": ["pass" if V[v] else "fail" for *_, v in rows]},
                        index=[r[0] for r in rows]).rename_axis("condition")


CHECK_NAMES = {"original": "original target", "skip day 1, as asked (|Y_M| to days M+2..M+H)": "day 1 diluted",
               "from day M+1 (day 1 move left out)": "day 1 left out", "demeaned by date": "demeaned by date"}


def checks_table():
    """Point estimates per check; the real minus null intervals are in the figure."""
    row = CHK["rows"][0]
    K = CHK["checks_12"][row]["checks"]
    t = pd.DataFrame({CHECK_NAMES[k]: {("real minus null", "CNN"): s3(c["model"]["real_minus_null"]["mean"]),
                                       ("real minus null", "closure"): s3(c["closure"]["real_minus_null"]["mean"]),
                                       ("CNN minus closure", "real"): s3(c["model_minus_closure"]["real"]["mean"]),
                                       ("CNN minus closure", "null"): s3(c["model_minus_closure"]["sign_flip"]["mean"])}
                      for k, c in K.items()}).T
    return t.rename_axis("version")


# ------------------------------------------------------------------ figures
def _plt():
    import matplotlib.pyplot as plt
    return plt


def target_figure(Yt, M, H, phi_hat):
    """One synthetic window: fit days, scored days and the OU path the closure baseline uses."""
    plt = _plt()
    N = len(Yt)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(range(M), Yt[:M], color=COLORS["real"], lw=1.2, label="fit days")
    ax.plot(range(M - 1, N), Yt[M - 1:], color=COLORS["cnn"], lw=1.8, label=f"scored days (H = {H})")
    ax.plot(range(M - 1, N), Yt[M - 1] * phi_hat ** np.arange(0, H + 1), "--", color=COLORS["closure"], lw=1.5,
            label=f"OU path of the closure baseline, phi hat {phi_hat:.2f}")
    ax.axhline(0, color=COLORS["closure"], lw=0.8)
    ax.annotate("gap at the last fit day", (M - 1, Yt[M - 1]), (M - 45, Yt[M - 1] * 0.95),
                arrowprops=dict(arrowstyle="->", color=COLORS["closure"]), color=COLORS["closure"])
    ax.set_xlabel("day in the window")
    ax.set_ylabel("spread minus fit day mean")
    ax.set_title("Synthetic OU window: the target is how far the scored days come back toward 0", loc="left")
    ax.legend(frameon=False, loc="lower left")
    plt.tight_layout()
    plt.show()


def exploration_forest():
    """Every row of the search: minus closure (real filled, null hollow) and real minus null, 90% intervals."""
    plt = _plt()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    vs = [v for v in ORDER if v != "screen_none"]
    ypos = {v: len(vs) - 1 - i for i, v in enumerate(vs)}
    off = {"cnn": 0.17, "tcn": -0.17}
    for a in ("cnn", "tcn"):
        for v in vs:
            r = STATE[a].get(v)
            if r is None:
                axes[0].text(XLIM[0] + 0.002, ypos[v] + off[a], "TCN dropped before running", va="center", fontsize=9,
                             color=COLORS["closure"])
                continue
            s = r["summary"]
            for ax, keys in ((axes[0], ("cnn_minus_closure_real", "cnn_minus_closure_null")), (axes[1], ("cnn_real_minus_null",))):
                y = ypos[v] + off[a]
                offscale = []
                for k in keys:
                    d = s[k]
                    filled = k != "cnn_minus_closure_null"
                    if XLIM[0] <= d["mean"] <= XLIM[1]:
                        ax.plot([max(d["lo90"], XLIM[0]), min(d["hi90"], XLIM[1])], [y, y], color=COLORS[a], lw=1.5,
                                alpha=0.9 if filled else 0.5)
                        ax.plot(d["mean"], y, "o", ms=6, color=COLORS[a] if filled else "white", mec=COLORS[a], mew=1.5)
                    else:
                        offscale.append(f"{'null' if k.endswith('null') else 'real'} {d['mean']:+.3f}")
                if offscale:
                    ax.text(XLIM[0] + 0.002, y, f"{a.upper()} off scale: " + ", ".join(offscale), va="center", ha="left",
                            fontsize=9, color=COLORS[a], bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for ax in axes:
        ax.axvline(0, color=COLORS["closure"], lw=1)
        ax.set_xlim(*XLIM)
        ax.set_xlabel("difference in rank correlation (90% interval over folds)")
    axes[0].set_yticks(list(ypos.values()), [LAB[v] for v in vs])
    axes[0].set_title("Minus closure baseline: filled real, hollow null", loc="left")
    axes[1].set_title("Real minus null", loc="left")
    axes[1].legend([Line2D([], [], color=COLORS["cnn"], marker="o"), Line2D([], [], color=COLORS["tcn"], marker="o")],
                   ["CNN", "TCN"], frameon=False, loc="lower right")
    plt.tight_layout()
    plt.show()


def test_figure():
    """Test period, the pick: rank correlation with the target, real against null."""
    plt = _plt()
    m = TEST["metrics"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    items = [("CNN", "cnn_spearman"), ("CNN, given trend", "cnn_partial_trend"), ("closure baseline", "closure_spearman")]
    for i, (lab, k) in enumerate(items):
        for j, (s, col, name) in enumerate((("real", COLORS["real"], "real"), ("sign_flip", COLORS["null"], "null"))):
            v = m[s][k]
            y = len(items) - 1 - i + (0.15 if j == 0 else -0.15)
            ax.plot([v[1], v[2]], [y, y], color=col, lw=2)
            ax.plot(v[0], y, "o", ms=7, color=col, mec="white", mew=1.2, label=name if i == 0 else None)
    ax.set_yticks(range(len(items)), [lab for lab, _ in items][::-1])
    ax.set_xlabel("rank correlation with the target, test period (90% interval over months)")
    ax.set_title("Test period, the pick: real against null", loc="left")
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    plt.show()


def checks_figure():
    """Real minus null for the CNN pick and the closure baseline under each check, 90% intervals over folds."""
    plt = _plt()
    row = CHK["rows"][0]
    K = CHK["checks_12"][row]["checks"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ks = list(K)
    for i, k in enumerate(ks):
        for j, (who, col) in enumerate((("model", COLORS["cnn"]), ("closure", COLORS["closure"]))):
            s = K[k][who]["real_minus_null"]
            y = len(ks) - 1 - i + (0.15 if j == 0 else -0.15)
            ax.plot([s["lo90"], s["hi90"]], [y, y], color=col, lw=2)
            ax.plot(s["mean"], y, "o", ms=7, color=col, mec="white", mew=1.2,
                    label=("CNN pick" if who == "model" else "closure baseline") if i == 0 else None)
    ax.axvline(0, color=COLORS["closure"], lw=1)
    ax.set_yticks(range(len(ks)), [CHECK_NAMES[k] for k in ks][::-1])
    ax.set_xlabel("real minus null, rank correlation (90% interval over folds)")
    ax.set_title("Checks 1 and 2: real minus null survives demeaning by date", loc="left")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.tight_layout()
    plt.show()


def attribution_figure():
    """Integrated gradients of the CNN pick by lag and by input channel, the real model against the null model."""
    plt = _plt()
    row = CHK["rows"][0]
    P = CHK["attribution"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [2.2, 1]})
    for key, col, lab in ((f"{row}:real", COLORS["real"], "trained on real"), (f"{row}:sign_flip", COLORS["null"], "trained on the null")):
        lag = np.array(P[key]["by_lag"])[:MAX_LAG]
        a1.plot(np.arange(len(lag)), lag, color=col, lw=1.6, label=f"{lab}: last day {P[key]['last1']:.0%}, last 5 {P[key]['last5']:.0%}")
    a1.set_xlabel("lag (days before the last fit day)")
    a1.set_ylabel("share of attribution")
    a1.set_title("Integrated gradients by lag, CNN pick", loc="left")
    a1.legend(frameon=False)
    w = 0.38
    for j, (key, col) in enumerate(((f"{row}:real", COLORS["real"]), (f"{row}:sign_flip", COLORS["null"]))):
        a2.bar(np.arange(3) + (j - 0.5) * w, P[key]["by_channel"], width=w, color=col, label="real" if j == 0 else "null")
    a2.set_xticks(range(3), ["spread level", "daily move", "market volatility"])
    a2.set_title("By input channel", loc="left")
    a2.legend(frameon=False)
    plt.tight_layout()
    plt.show()
