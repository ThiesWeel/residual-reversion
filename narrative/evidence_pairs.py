"""E7's pair data figures: the data behind the pairs layer and the HMM, and one example per part (Claude).

Describes the data; fixes nothing. Prices come from your Yahoo DuckDB (public prices; allowed in the
public notebooks), read through narrative/route/pairs_data.py; quality and composition tables from
results/narrative/route/pairs_data_quality.csv and pairs_composition.csv. The HMM example reads the
stored daily scores of the rerun (outputs/narrative/hmm/, local).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "route"))
import pairs_data as pdat  # noqa: E402
from evidence_figs import FOURTH, GREY, NAR, NULL, REAL, THIRD, _plt, need, save  # noqa: E402

ROUTE = NAR / "route"
HMM_OUT = HERE.parent / "outputs" / "narrative" / "hmm"
SCAN = pdat.COINT / "results" / "coint_scan_20260410_2048.csv"
STEP = 63
BROAD = {"Gold Miners": "Precious metal miners", "Silver Miners": "Precious metal miners",
         "Electric Utilities": "Utilities", "Multi Utilities": "Utilities", "Gas Distribution Utilities": "Utilities",
         "Residential REITs": "REITs", "Office REITs": "REITs", "Industrial REITs": "REITs", "Retail REITs": "REITs",
         "Oil and Gas Exploration and Production": "Oil and gas", "Exploration & Production": "Oil and gas",
         "Natural Gas EandP": "Oil and gas", "Oil and Gas Refining and Marketing": "Oil and gas",
         "Household Products": "Consumer staples", "Packaged Foods": "Consumer staples",
         "Beverages Non Alcoholic": "Consumer staples", "Consumer Discretionary": "Consumer discretionary"}


def _load(pair: str) -> pd.DataFrame:
    import duckdb
    t = pdat.pair_tables().set_index("pair").loc[pair]
    con = duckdb.connect(str(pdat.DB), read_only=True)
    d = pdat.load(con, t.source_table, t.ticker_a, t.ticker_b)
    con.close()
    return d


def eg_per_fold(d: pd.DataFrame) -> pd.Series:
    """HMM variant (b) as the HMM saw it: per fold, the Engle Granger line from the 504 training days,
    applied to that fold's 63 test days."""
    out = pd.Series(np.nan, index=d.index)
    la, lb = d.a.values, d.b.values
    for te in range(pdat.TRAIN, len(d) - 2, STEP):
        tr = slice(te - pdat.TRAIN, te)
        X = np.column_stack([np.ones(pdat.TRAIN), lb[tr]])
        al, be = np.linalg.lstsq(X, la[tr], rcond=None)[0]
        sl = slice(te, min(te + STEP, len(d)))
        out.iloc[sl] = la[sl] - al - be * lb[sl]
    return out


def composition() -> pd.DataFrame:
    c = need(ROUTE / "pairs_composition.csv")
    c["sector"] = c.industry_a.map(BROAD).fillna("Share classes (GOOG/GOOGL)")
    return c


# ── shared data section ───────────────────────────────────────────────────────

def e7_data_legs(pairs=("EQR_ESS", "GOOG_GOOGL", "AEM_NGD", "CTRA_MTDR")):
    plt = _plt()
    fig, axes = plt.subplots(3, len(pairs), figsize=(3.6 * len(pairs), 7.4), sharex="col")
    for j, p in enumerate(pairs):
        d = _load(p)
        a, b = p.split("_")
        ax = axes[0, j]
        ax.plot(d.index, d.a - d.a.iloc[0], color=REAL, linewidth=1, label=a)
        ax.plot(d.index, d.b - d.b.iloc[0], color=NULL, linewidth=1, label=b)
        ax.set_title(p.replace("_", "/"), loc="left", fontsize=10)
        ax.legend(fontsize=7)
        axes[1, j].plot(d.index, d.a - d.b, color=REAL, linewidth=0.8)
        axes[1, j].axvspan(d.index[0], d.index[pdat.TRAIN], color=GREY, alpha=0.15, linewidth=0)
        axes[2, j].plot(d.index, eg_per_fold(d), color=FOURTH, linewidth=0.8)
        axes[2, j].axhline(0, color=GREY, linewidth=0.6)
        axes[2, j].set_xlabel("date")
    axes[0, 0].set_ylabel("log price change\nsince the first day")
    axes[1, 0].set_ylabel("spread, hedge ratio 1\nlog a - log b")
    axes[2, 0].set_ylabel("spread, Engle Granger\nper fold (test days)")
    fig.suptitle("Both legs and the two spreads the HMM saw (grey: the first 504 training days, before any test day)",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E7_data_legs")


def e7_data_grid():
    plt = _plt()
    q = need(ROUTE / "pairs_data_quality.csv")
    q = q[q.hmm].sort_values("pair")
    import duckdb
    con = duckdb.connect(str(pdat.DB), read_only=True)
    n = len(q)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 1.55 * rows), sharex=True)
    for ax, r in zip(axes.flat, q.itertuples()):
        d = pdat.load(con, r.table, r.ticker_a, r.ticker_b)
        s = d.a - d.b
        ax.plot(d.index, s, color=REAL, linewidth=0.6)
        ax.axvspan(d.index[0], d.index[pdat.TRAIN], color=GREY, alpha=0.25, linewidth=0)
        ax.axvspan(d.index[pdat.TRAIN], d.index[-1], color=THIRD, alpha=0.08, linewidth=0)
        mark = " *" if isinstance(r.flags, str) and r.flags else ""
        ax.set_title(r.pair.replace("_", "/") + mark, loc="left", fontsize=8, pad=2)
        ax.tick_params(labelsize=6)
        ax.set_yticks([])
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    con.close()
    fig.suptitle("All 44 HMM spreads (log a - log b, hedge ratio 1), 2006 to 2026. Grey: the first training window; "
                 "green: the test days, each predicted by a model fitted on the 504 days before it. *: flagged in the quality table",
                 x=0.01, ha="left", fontsize=9.5)
    fig.supxlabel("date", fontsize=9)
    fig.supylabel("spread (log, own scale per panel)", fontsize=9)
    return save(fig, "E7_data_grid")


def e7_screen_timeline():
    plt = _plt()
    q = need(ROUTE / "pairs_data_quality.csv")
    c = need(ROUTE / "pairs_composition.csv").set_index("pair")
    q = q[q.hmm].sort_values("start", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    for i, r in q.iterrows():
        s0, s1 = pd.Timestamp(c.loc[r.pair, "start_date"]), pd.Timestamp(c.loc[r.pair, "end_date"])
        ax.plot([s0, s1], [i + 0.22, i + 0.22], color=NULL, linewidth=3, solid_capstyle="butt",
                label="days the screen tested on" if i == 0 else None)
        t0, t1 = pd.Timestamp(r.start), pd.Timestamp(r.hmm_test_start)
        ax.plot([t0, t1], [i - 0.18, i - 0.18], color=GREY, linewidth=3, solid_capstyle="butt",
                label="HMM: first training window" if i == 0 else None)
        ax.plot([t1, pd.Timestamp(r.end)], [i - 0.18, i - 0.18], color=THIRD, linewidth=3, solid_capstyle="butt",
                label="HMM: test days" if i == 0 else None)
    ax.set_yticks(range(len(q)), [p.replace("_", "/") for p in q.pair], fontsize=7)
    ax.set_xlabel("date")
    ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("The screen used every day the HMM was later tested on: the pairs were selected with look-ahead",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E7_screen_timeline")


def e7_composition():
    plt = _plt()
    c = composition()
    h = c[c.hmm]
    legs = pd.concat([h.ticker_a, h.ticker_b]).value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.4]})
    s = h.sector.value_counts().sort_values()
    axes[0].barh(s.index, s.values, color=REAL)
    axes[0].set_xlabel("number of the 44 pairs")
    axes[0].set_title("sector of both legs", loc="left", fontsize=10)
    multi = legs[legs > 1].sort_values()
    axes[1].barh(multi.index, multi.values, color=FOURTH)
    axes[1].set_xlabel("number of the 44 pairs this ticker is a leg of")
    axes[1].set_title(f"{len(multi)} tickers are a leg of more than one pair", loc="left", fontsize=10)
    fig.suptitle(f"The {len(h)} pairs come from {h.sector.nunique()} groups, and many share a leg, so they are not {len(h)} independent tests",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E7_composition")


def quality_table(which: str = "hmm") -> pd.DataFrame:
    q = need(ROUTE / "pairs_data_quality.csv")
    q = q[q[which]].sort_values("pair")
    t = pd.DataFrame({
        "pair": q.pair.str.replace("_", "/"),
        "period": q.start.astype(str) + " to " + q.end.astype(str),
        "days": q.days,
        "missing days": q.missing_days,
        "unchanged days a / b (%)": [f"{a:.1%} / {b:.1%}".replace("%", "") for a, b in zip(q.stale_share_a, q.stale_share_b)],
        "largest move a (date)": [f"{x:+.2f} ({d})" for x, d in zip(q.max_jump_a, q.max_jump_date_a)],
        "largest move b (date)": [f"{x:+.2f} ({d})" for x, d in zip(q.max_jump_b, q.max_jump_date_b)],
        "both legs whole period": np.where((q.first_a == q.first_b) & (q.last_a == q.last_b) & (q.nan_a + q.nan_b == 0), "yes", "no"),
        "screen hedge ratio": q.screen_beta.round(2),
        "flags": q["flags"].fillna(""),
    })
    return t.reset_index(drop=True)


# ── Part A: cointegration ─────────────────────────────────────────────────────

def e7_coint_example(pairs=("EQR_ESS", "KO_PEP")):
    plt = _plt()
    if not SCAN.exists():
        from evidence_figs import MissingInput
        raise MissingInput(str(SCAN))
    s = pd.read_csv(SCAN, parse_dates=["date"])
    fig, axes = plt.subplots(2, len(pairs), figsize=(11, 5.2), sharex=True)
    for j, p in enumerate(pairs):
        g = s[s.pair == p]
        axes[0, j].plot(g.date, g.eg_pvalue, color=REAL, linewidth=1)
        axes[0, j].axhline(0.05, color=NULL, linestyle="--", linewidth=1, label="5% threshold")
        axes[0, j].fill_between(g.date, 0, 1, where=g.valid.astype(bool), color=THIRD, alpha=0.15, linewidth=0,
                                transform=axes[0, j].get_xaxis_transform(), label="cointegrated by this test")
        axes[0, j].set_title(p.replace("_", "/"), loc="left", fontsize=10)
        axes[1, j].plot(g.date, g.beta, color=FOURTH, linewidth=1)
        axes[1, j].set_xlabel("window end date")
    axes[0, 0].set_ylabel("Engle Granger p-value\n(504 day window)")
    axes[1, 0].set_ylabel("hedge ratio in the window")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Rolling cointegration of two of your pairs: valid only in stretches, with a hedge ratio that moves",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E7_coint_example")


# ── Part B: the pairs layer ───────────────────────────────────────────────────

def e7_layer_data(pairs=("KO_PEP", "COP_DVN")):
    sys.path.insert(0, str(HERE))
    import pairs_reversal_check as prc
    plt = _plt()
    fig, axes = plt.subplots(3, len(pairs), figsize=(11, 7), sharex=True)
    for j, p in enumerate(pairs):
        d = _load(p)
        a, b = p.split("_")
        beta = prc.rolling_ols_beta(d.a, d.b)
        axes[0, j].plot(d.index, d.a - d.a.iloc[0], color=REAL, linewidth=1, label=a)
        axes[0, j].plot(d.index, d.b - d.b.iloc[0], color=NULL, linewidth=1, label=b)
        axes[0, j].legend(fontsize=7)
        axes[0, j].set_title(p.replace("_", "/"), loc="left", fontsize=10)
        axes[1, j].plot(d.index, beta, color=FOURTH, linewidth=1)
        axes[2, j].plot(d.index, d.a - beta * d.b, color=REAL, linewidth=0.8)
        axes[2, j].set_xlabel("date")
    axes[0, 0].set_ylabel("log price change\nsince the first day")
    axes[1, 0].set_ylabel("rolling 252 day\nhedge ratio")
    axes[2, 0].set_ylabel("the layer's spread\nlog a - beta_t log b")
    fig.suptitle("The pairs layer's data: two legs, a hedge ratio re-estimated every day, and the spread built from it",
                 x=0.01, ha="left", fontsize=11)
    return save(fig, "E7_layer_data")


# ── Part C: the HMM ───────────────────────────────────────────────────────────

def e7_hmm_example(pair: str = "EQR_ESS", variant: str = "a"):
    plt = _plt()
    f = HMM_OUT / f"{pair}_{variant}_s{STEP}.parquet"
    if not f.exists():
        from evidence_figs import MissingInput
        raise MissingInput(str(f))
    d = pd.read_parquet(f)
    w = d.pivot_table(index="date", columns="model", values=["ls", "crps"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True)
    px = _load(pair)
    axes[0].plot(px.index, px.a - px.b, color=REAL, linewidth=0.8)
    axes[0].axvspan(px.index[0], px.index[pdat.TRAIN], color=GREY, alpha=0.15, linewidth=0)
    axes[0].set_ylabel("spread, hedge ratio 1")
    for base, col, lab in (("ar1_garch", FOURTH, "HMM minus AR(1)+GARCH"), ("rw_garch", NULL, "HMM minus random walk + GARCH")):
        axes[1].plot(w.index, (w["ls"]["hmm"] - w["ls"][base]).cumsum(), color=col, label=lab)
        axes[2].plot(w.index, (w["crps"][base] - w["crps"]["hmm"]).cumsum(), color=col, label=lab)
    for ax in axes[1:]:
        ax.axhline(0, color=GREY, linewidth=0.6)
        ax.legend(fontsize=8)
    axes[1].set_ylabel("cumulative log score\ndifference (nats)")
    axes[2].set_ylabel("cumulative CRPS\nadvantage (log units)")
    axes[2].set_xlabel("date (test days)")
    fig.suptitle(f"What is compared, on {pair.replace('_', '/')}: the daily scores of the HMM against each baseline, added up "
                 "(rising: the HMM is better)", x=0.01, ha="left", fontsize=10.5)
    return save(fig, "E7_hmm_example")
