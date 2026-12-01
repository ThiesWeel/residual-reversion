"""The pair data behind E7's pairs layer and HMM parts: description and quality checks (Claude).

Describes the data; changes nothing. Source: your Yahoo Finance DuckDB
Cointegration-Algorithm/duckdb_database/market_data.ddb, one table per pair
(pp_cointegrated_<A>_<B>_<years>, columns Date, Close_<A>, Close_<B>, ...: log closing prices),
industries from its ticker_metadata table, the screen from data/parquets/coint_flags.csv.

  python narrative/route/pairs_data.py
Writes per pair aggregates (no prices) to results/narrative/route/pairs_data_quality.csv and
pairs_composition.csv.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COINT = HERE.parents[2] / "Cointegration-Algorithm"
DB = COINT / "duckdb_database" / "market_data.ddb"
FLAGS = COINT / "data" / "parquets" / "coint_flags.csv"
OUT = HERE.parents[1] / "results" / "narrative" / "route"
TRAIN = 504                     # the HMM's training window (hmm_lib.TRAIN)
LAYER_PAIRS = ["EQR_ESS", "CPT_MAA", "AVB_ESS", "ESS_MAA", "EQR_MAA", "KO_PEP", "CL_KMB", "HSY_MDLZ",
               "GIS_K", "DUK_SO", "AEP_NEE", "NEE_SO", "FRT_KIM", "KIM_REG", "MCD_YUM", "COP_DVN"]
JUMP = 0.25                     # |daily log return| flagged for a look
STALE_SHARE = 0.02              # share of days without a price change flagged
STALE_RUN = 5                   # consecutive unchanged days flagged


def screen() -> pd.DataFrame:
    """All 295 screened pairs with the screen's results; `hmm` marks the 44 distinct pairs that pass.

    GOOG/GOOGL is listed twice (tables 2014_2025 and 2014_2026); both HMM tasks wrote one output file, and
    that file ends on 2026-03-31, so the HMM used the 2014_2026 table: the last listing is kept."""
    f = pd.read_csv(FLAGS)
    f["hmm"] = f.coint_pass.astype(bool) & ~f.duplicated("pair", keep="last")
    return f


def pair_tables() -> pd.DataFrame:
    """The 44 HMM pairs and the 16 pairs layer pairs, one row per pair, with their table and role."""
    f = screen()
    h = f[f.hmm][["pair", "ticker_a", "ticker_b", "source_table"]].assign(hmm=True)
    rows = []
    for p in LAYER_PAIRS:
        a, b = p.split("_")
        rows.append({"pair": p, "ticker_a": a, "ticker_b": b, "source_table": f"pp_cointegrated_{p}_2006_2024"})
    lay = pd.DataFrame(rows).assign(layer=True)
    t = h.merge(lay, on=["pair", "ticker_a", "ticker_b", "source_table"], how="outer")
    t["hmm"] = t.hmm.fillna(False).astype(bool)
    t["layer"] = t.layer.fillna(False).astype(bool)
    return t.sort_values("pair").reset_index(drop=True)


def load(con, table: str, ta: str, tb: str) -> pd.DataFrame:
    df = con.execute(f"SELECT Date, Close_{ta} AS a, Close_{tb} AS b FROM {table} ORDER BY Date").fetchdf()
    return df.set_index(pd.to_datetime(df.Date)).drop(columns="Date")


def _longest_run(x: np.ndarray) -> int:
    best = run = 0
    for v in x:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def quality(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:
    """Per pair: coverage, missing days, stale prices, largest jumps."""
    cal = calendar[(calendar >= df.index.min()) & (calendar <= df.index.max())]
    out = {"start": df.index.min().date(), "end": df.index.max().date(), "days": len(df),
           "missing_days": int(len(cal.difference(df.index))), "duplicate_dates": int(df.index.duplicated().sum())}
    for leg in ("a", "b"):
        x = df[leg]
        r = x.diff()
        ok = x.notna()
        out[f"nan_{leg}"] = int((~ok).sum())
        out[f"first_{leg}"], out[f"last_{leg}"] = x[ok].index.min().date(), x[ok].index.max().date()
        zero = (r == 0).values[1:]
        out[f"stale_share_{leg}"] = float(zero.mean())
        out[f"stale_run_{leg}"] = _longest_run(zero)
        big = r.abs().nlargest(3)
        out[f"max_jump_{leg}"] = float(r.loc[big.index[0]])
        out[f"max_jump_date_{leg}"] = big.index[0].date()
        out[f"jumps_over_{int(JUMP * 100)}pct_{leg}"] = int((r.abs() > JUMP).sum())
        # a jump that is reversed the next day is more likely a data error than a real move
        nxt = r.shift(-1)
        spike = (r.abs() > JUMP) & ((r + nxt).abs() < 0.5 * r.abs())
        out[f"reversed_jumps_{leg}"] = int(spike.sum())
    return out


def flags(q: dict) -> str:
    f = []
    if q["missing_days"] > 0.01 * q["days"]:
        f.append(f"{q['missing_days']} missing days")
    for leg, name in (("a", q["ticker_a"]), ("b", q["ticker_b"])):
        if q[f"stale_share_{leg}"] > STALE_SHARE or q[f"stale_run_{leg}"] >= STALE_RUN:
            f.append(f"{name} stale ({q[f'stale_share_{leg}']:.1%}, run {q[f'stale_run_{leg}']})")
        if q[f"reversed_jumps_{leg}"]:
            f.append(f"{name} jump reversed next day")
        elif abs(q[f"max_jump_{leg}"]) > 0.4:
            f.append(f"{name} jump {q[f'max_jump_{leg}']:+.2f} on {q[f'max_jump_date_{leg}']}")
        if q[f"nan_{leg}"]:
            f.append(f"{name} {q[f'nan_{leg}']} empty prices")
    if q["duplicate_dates"]:
        f.append("duplicate dates")
    if q.get("screen_beta") is not None and abs(q["screen_beta"]) < 0.3:
        f.append(f"screen hedge ratio {q['screen_beta']:+.2f}: the legs barely co-move")
    return "; ".join(f)


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    t = pair_tables()
    con = duckdb.connect(str(DB), read_only=True)
    data = {r.pair: load(con, r.source_table, r.ticker_a, r.ticker_b) for r in t.itertuples()}
    meta = con.execute("SELECT ticker, industry FROM ticker_metadata").fetchdf()
    con.close()
    calendar = pd.DatetimeIndex(sorted(set().union(*[d.index for d in data.values()])))
    sb = screen().query("hmm or not coint_pass").drop_duplicates("pair", keep="last").set_index("pair").beta
    rows = []
    for r in t.itertuples():
        q = {"screen_beta": float(sb.get(r.pair, np.nan)), "pair": r.pair, "ticker_a": r.ticker_a, "ticker_b": r.ticker_b, "hmm": r.hmm, "layer": r.layer,
             "table": r.source_table, **quality(data[r.pair], calendar)}
        d = data[r.pair]
        q["hmm_test_start"] = d.index[TRAIN].date() if len(d) > TRAIN else None
        q["flags"] = flags(q)
        rows.append(q)
    qual = pd.DataFrame(rows)
    ind = dict(zip(meta.ticker, meta.industry))
    s = screen()
    comp = t.merge(s.drop_duplicates("pair", keep="last")[["pair", "beta", "start_date", "end_date", "eg_pass", "johansen_pass",
                                              "halflife_days", "coint_pass"]], on="pair", how="left")
    comp["industry_a"] = comp.ticker_a.map(ind)
    comp["industry_b"] = comp.ticker_b.map(ind)
    legs = pd.concat([comp[comp.hmm].ticker_a, comp[comp.hmm].ticker_b]).value_counts()
    comp["shared_legs_hmm"] = [int(legs.get(a, 0) > 1) + int(legs.get(b, 0) > 1) if h else np.nan
                               for a, b, h in zip(comp.ticker_a, comp.ticker_b, comp.hmm)]
    return qual, comp


if __name__ == "__main__":
    q, c = build()
    OUT.mkdir(parents=True, exist_ok=True)
    q.to_csv(OUT / "pairs_data_quality.csv", index=False)
    c.to_csv(OUT / "pairs_composition.csv", index=False)
    pd.set_option("display.width", 250)
    print(q[["pair", "hmm", "layer", "start", "end", "days", "missing_days", "hmm_test_start", "flags"]].to_string())
    print(c[["pair", "hmm", "layer", "industry_a", "industry_b", "beta", "start_date", "end_date", "shared_legs_hmm"]].to_string())
