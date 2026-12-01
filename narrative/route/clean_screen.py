"""Rerun 3, the clean screen: candidates, eligibility, screen on 2006 to 2014, drops (HMM_DESIGN.md R3-1 to R3-5).

Written by Claude. Your screen's functions are taken unchanged from
Cointegration-Algorithm/scripts/cointegration_screen.py (parsed, so its module code does not run).
Prices from the per ticker tables of your Yahoo DuckDB; nothing is written there.

  python narrative/route/clean_screen.py
Writes results/narrative/route/clean_screen.csv (every candidate, with eligibility, screen results and
drop reasons), clean_pairs.csv (the test set) and clean_screen_events.csv (large moves in the screen and
test periods). Per pair aggregates only.
"""
import ast
import itertools
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

HERE = Path(__file__).resolve().parent
COINT = HERE.parents[2] / "Cointegration-Algorithm"
DB = COINT / "duckdb_database" / "market_data.ddb"
SCREEN_FILE = COINT / "scripts" / "cointegration_screen.py"
OUT = HERE.parents[1] / "results" / "narrative" / "route"

SCREEN = ("2006-01-01", "2014-12-31")
TEST_START = "2015-01-01"
TRAIN, STEP = 504, 63
MIN_SCREEN, MIN_TEST = TRAIN, TRAIN + STEP
DROP_NONPOSITIVE = True
BETA_MIN, STALE_MAX = 0.3, 0.05
BETA_SIGNED = False  # Rerun 3 dropped |beta| < BETA_MIN; signed also drops a negative hedge ratio
E1_JUMP, E2_JUMP, QUIET, REVERSE_DAYS = 0.4, 0.25, 0.05, 5
EXCLUDE_TICKERS = {"NGD"}             # R3-5 item 4


def load_screen_functions() -> dict:
    """The test functions and thresholds of cointegration_screen.py, without running its module code."""
    tree = ast.parse(SCREEN_FILE.read_text(encoding="utf-8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
            ("eg_both_directions", "johansen_trace", "halflife_ar1", "panic_simplified")]
    keep += [n for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)]
    ns = {"np": np, "coint": coint, "adfuller": adfuller, "coint_johansen": coint_johansen}
    exec(compile(ast.Module(keep, type_ignores=[]), str(SCREEN_FILE), "exec"), ns)
    return ns


S = load_screen_functions()


def apply_config(cfg: dict):
    """Set the screen, eligibility and drop settings from a config (hmm_config.yaml); the defaults above are Rerun 3's."""
    global SCREEN, TEST_START, MIN_SCREEN, MIN_TEST, BETA_MIN, STALE_MAX, E1_JUMP, E2_JUMP, QUIET, REVERSE_DAYS
    global EXCLUDE_TICKERS, DB, DROP_NONPOSITIVE, BETA_SIGNED
    if cfg["candidate_set"] != "within_industry_datasets" or cfg["price_table"] != "{ticker}_daily" or not cfg["log_prices"]:
        raise ValueError("only the Rerun 3 candidate set, price table and log prices are implemented")
    if cfg["screen_logic"] != "(engle_granger or johansen) and halflife":
        raise ValueError("only your screen logic is implemented")
    DB = HERE.parents[2] / cfg["price_db"]
    DROP_NONPOSITIVE = cfg["holiday_rows"] == "drop_nonpositive"
    SCREEN = (cfg["screen_start"], cfg["screen_end"])
    TEST_START = cfg["test_start"]
    MIN_SCREEN, MIN_TEST = cfg["min_screen_days"], cfg["min_test_days"]
    BETA_MIN, STALE_MAX = cfg["drop_hedge_ratio_below"], cfg["drop_stale_share_above"]
    BETA_SIGNED = cfg.get("hedge_ratio_sign", "abs") == "signed"
    E1_JUMP, E2_JUMP = cfg["error_unreversed_jump"], cfg["error_spike_jump"]
    QUIET, REVERSE_DAYS = cfg["error_quiet_industry"], cfg["error_reversal_days"]
    EXCLUDE_TICKERS = set(cfg["exclude_tickers"])
    S["EG_PTHRESH"], S["HL_MAX_DAYS"] = cfg["screen_eg_p"], cfg["screen_halflife_max"]


def candidates(con) -> pd.DataFrame:
    m = con.execute("SELECT dataset_name, industry, tickers FROM preprocessed_datasets").fetchdf()
    m = m[~m.dataset_name.str.startswith("pp_cointegrated")]
    rows = []
    for r in m.itertuples():
        for a, b in itertools.combinations(sorted(set(r.tickers)), 2):
            rows.append({"pair": f"{a}_{b}", "ticker_a": a, "ticker_b": b, "industry": r.industry, "dataset": r.dataset_name})
    c = pd.DataFrame(rows)
    return c.drop_duplicates("pair").reset_index(drop=True)


def leg(con, t: str) -> pd.Series:
    where = f'WHERE "Close_{t}" > 0' if DROP_NONPOSITIVE else ""
    d = con.execute(f'SELECT Date, "Close_{t}" AS c FROM {t.lower()}_daily {where} ORDER BY Date').fetchdf()
    # rows with a close of 0 are placeholders on US market holidays from 2018 on (41 to 56 per ticker): dropped
    s = pd.Series(np.log(d.c.values.astype(float)), pd.to_datetime(d.Date))
    return s[~s.index.duplicated()].dropna()


def ols(la, lb):
    X = np.column_stack([np.ones(len(lb)), lb])
    alpha, beta = np.linalg.lstsq(X, la, rcond=None)[0]
    return float(alpha), float(beta)


def events(x: pd.Series, industry_med: pd.Series) -> list:
    """Large daily moves of one leg, classified by R3-5 item 3."""
    r = x.diff()
    out = []
    for d in r.index[r.abs() > E2_JUMP]:
        i = r.index.get_loc(d)
        move = float(r.iloc[i])
        nxt = float(r.iloc[i + 1]) if i + 1 < len(r) else 0.0
        later = float(r.iloc[i + 1:i + 1 + REVERSE_DAYS].sum())
        quiet = bool(industry_med.get(d, np.nan) < QUIET)
        e1 = abs(move) > E1_JUMP and abs(move + later) > 0.5 * abs(move) and quiet
        e2 = abs(move) > E2_JUMP and abs(move + nxt) < 0.5 * abs(move) and quiet
        out.append({"date": d.date(), "move": move, "next_day": nxt, "industry_median_abs_move": float(industry_med.get(d, np.nan)),
                    "E1_unreversed_error": e1, "E2_reversed_spike": e2})
    return out


def main(out_dir: Path = OUT, quiet: bool = False):
    con = duckdb.connect(str(DB), read_only=True)
    c = candidates(con)
    tickers = sorted(set(c.ticker_a) | set(c.ticker_b))
    legs, missing = {}, []
    for t in tickers:
        try:
            legs[t] = leg(con, t)
        except Exception:
            missing.append(t)
    con.close()
    med = {}
    for ds, g in c.groupby("dataset"):
        ts = sorted(set(g.ticker_a) | set(g.ticker_b))
        R = pd.DataFrame({t: legs[t].diff().abs() for t in ts if t in legs})
        med[ds] = {t: R.drop(columns=t).median(axis=1) for t in R.columns}
    rows, ev = [], []
    leg_errors = {}
    for r in c.itertuples():
        row = {"pair": r.pair, "ticker_a": r.ticker_a, "ticker_b": r.ticker_b, "industry": r.industry}
        if r.ticker_a in missing or r.ticker_b in missing:
            rows.append({**row, "eligible": False, "reason": "no price table"})
            continue
        j = pd.concat([legs[r.ticker_a], legs[r.ticker_b]], axis=1, join="inner").dropna()
        j.columns = ["a", "b"]
        scr = j.loc[SCREEN[0]:SCREEN[1]]
        tst = j.loc[TEST_START:]
        row.update({"screen_days": len(scr), "test_days": len(tst), "first_day": j.index.min().date(), "last_day": j.index.max().date()})
        if len(scr) < MIN_SCREEN or len(tst) < MIN_TEST:
            rows.append({**row, "eligible": False, "reason": "too few days in the screen or test period"})
            continue
        la, lb = scr.a.values, scr.b.values
        alpha, beta = ols(la, lb)
        spread = la - alpha - beta * lb
        eg_pass, p_ab, p_ba = S["eg_both_directions"](la, lb)
        joh_pass, joh_stat, joh_crit = S["johansen_trace"](la, lb)
        hl, phi = S["halflife_ar1"](spread)
        panic_pass, panic_p = S["panic_simplified"](la, lb)
        hl_ok = bool(np.isfinite(hl) and hl < S["HL_MAX_DAYS"])
        passed = bool((eg_pass or joh_pass) and hl_ok)
        row.update({"eligible": True, "alpha": alpha, "beta": beta, "eg_pass": eg_pass, "p_eg_ab": p_ab, "p_eg_ba": p_ba,
                    "johansen_pass": joh_pass, "joh_stat": joh_stat, "joh_crit5": joh_crit, "halflife_days": hl,
                    "halflife_ok": hl_ok, "panic_p": panic_p, "panic_suspect": not panic_pass, "screen_pass": passed})
        drops = []
        if passed:
            if (beta < BETA_MIN) if BETA_SIGNED else (abs(beta) < BETA_MIN):
                drops.append(f"hedge ratio {beta:+.2f}")
            for t, x in (("a", scr.a), ("b", scr.b)):
                tk = getattr(r, f"ticker_{t}")
                stale = float((x.diff().iloc[1:] == 0).mean())
                row[f"stale_{t}"] = stale
                if stale > STALE_MAX:
                    drops.append(f"{tk} stale {stale:.1%}")
                if tk not in leg_errors:
                    e_scr = events(legs[tk].loc[SCREEN[0]:SCREEN[1]], med[r.dataset][tk])
                    e_tst = events(legs[tk].loc[TEST_START:], med[r.dataset][tk])
                    leg_errors[tk] = any(e["E1_unreversed_error"] or e["E2_reversed_spike"] for e in e_scr)
                    ev += [{"ticker": tk, "period": "screen", **e} for e in e_scr]
                    ev += [{"ticker": tk, "period": "test", **e} for e in e_tst]
                if leg_errors[tk]:
                    drops.append(f"{tk} data error in the screen period")
            if {r.ticker_a, r.ticker_b} & EXCLUDE_TICKERS:
                drops.append("NGD excluded (R3-5 item 4)")
        row["drops"] = "; ".join(drops)
        row["test_set"] = passed and not drops
        rows.append(row)
    s = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    s.to_csv(out_dir / "clean_screen.csv", index=False)
    s[s.test_set.fillna(False).astype(bool)][["pair", "ticker_a", "ticker_b", "industry", "alpha", "beta", "screen_days",
                                              "test_days"]].to_csv(out_dir / "clean_pairs.csv", index=False)
    pd.DataFrame(ev).drop_duplicates().to_csv(out_dir / "clean_screen_events.csv", index=False)
    if quiet:
        return s
    el = s[s.eligible.fillna(False).astype(bool)]
    print(f"candidates {len(s)}, no price table {int((s.reason == 'no price table').sum())}, eligible {len(el)}, "
          f"pass the screen {int(el.screen_pass.sum())}, test set {int(s.test_set.fillna(False).sum())}")
    print("missing tables:", missing)
    print(el[el.screen_pass][["pair", "industry", "beta", "halflife_days", "drops"]].to_string())


if __name__ == "__main__":
    main()
