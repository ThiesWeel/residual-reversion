"""Step 2 of HMM_DESIGN.md: the clean rerun. Written by Claude; the HMM and two baselines are yours
(hmm_level.py), via narrative/route/hmm_lib.py.

Tasks (D-H1 as decided 2026-11-29): the 45 pairs that pass the static screen (coint_flags.csv,
coint_pass), spread variants (a) and (b), the 63 day step of hmm_level.py (main); and the three
original pairs with a 21 day step (secondary). Each task writes the
score of every test day for every model to outputs/narrative/hmm/<pair>_<variant>_s<step>.parquet
(local only; scores, no prices). Finished tasks are skipped, so the run can resume after a stop.

  python narrative/route/run_hmm_step2.py [--workers 10]
"""
import argparse
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hmm_lib as hl

PRIVATE = HERE.parents[1] / "outputs" / "narrative" / "hmm"
PAIRS_OUT = HERE.parents[1] / "results" / "narrative" / "route" / "hmm_pairs.csv"
MODELS = ("hmm", "hmm_corrected", "ar1_garch", "ar1_trend_garch", "ar1_localmean_garch", "rw_garch")
ORIGINAL = [("EQR_ESS", "pp_cointegrated_EQR_ESS_2006_2024", "EQR", "ESS"),
            ("CPT_MAA", "pp_cointegrated_CPT_MAA_2006_2024", "CPT", "MAA"),
            ("COP_DVN", "pp_cointegrated_COP_DVN_2006_2024", "COP", "DVN")]


def pair_list() -> list:
    f = pd.read_csv(hl.COINT / "data" / "parquets" / "coint_flags.csv")
    f = f[f.coint_pass.astype(bool)]
    return [(r.pair, r.source_table, r.ticker_a, r.ticker_b) for r in f.itertuples()]


def run_task(task) -> str:
    pair, table, ta, tb, variant, step = task
    out = PRIVATE / f"{pair}_{variant}_s{step}.parquet"
    if out.exists():
        return f"{out.name} exists"
    t0 = time.time()
    con = duckdb.connect(str(hl.DB), read_only=True)
    dates, la, lb = hl.load_pair(con, table, ta, tb)
    con.close()
    T = len(la)
    rows = []
    for fold, train_end in enumerate(range(hl.TRAIN, T - 2, step)):
        n_test = min(step, T - train_end)
        if n_test < 3:
            break
        u = hl.spread_variant(la, lb, slice(train_end - hl.TRAIN, train_end), variant)
        try:
            r = hl.fold_scores(u, train_end, step, seed=fold)
        except Exception as e:                       # a failed fold is recorded, not hidden
            rows.append(pd.DataFrame({"fold": [fold], "model": ["error"], "day": [-1], "ls": [np.nan], "crps": [np.nan],
                                      "note": [repr(e)[:200]]}))
            continue
        for m in MODELS:
            ls, cr = r[m]
            rows.append(pd.DataFrame({"fold": fold, "model": m, "day": train_end + np.arange(len(ls)), "ls": ls, "crps": cr, "note": ""}))
        rows.append(pd.DataFrame({"fold": fold, "model": "hmm_crps_original_formula", "day": train_end + np.arange(len(ls)),
                                  "ls": np.nan, "crps": r["hmm_crps_original_formula"], "note": ""}))
    d = pd.concat(rows, ignore_index=True)
    d["date"] = pd.to_datetime(np.asarray(dates)[np.clip(d.day.values, 0, T - 1)])
    d["pair"], d["variant"], d["step"] = pair, variant, step
    PRIVATE.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out)
    return f"{out.name} {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="only the first n tasks (smoke test)")
    args = ap.parse_args()
    pairs = pair_list()
    PAIRS_OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs, columns=["pair", "table", "ticker_a", "ticker_b"]).to_csv(PAIRS_OUT, index=False)
    tasks = [(p, t, a, b, v, 63) for p, t, a, b in pairs for v in ("a", "b")]
    tasks += [(p, t, a, b, v, 21) for p, t, a, b in ORIGINAL for v in ("a", "b")]
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"{len(pairs)} pairs, {len(tasks)} tasks", flush=True)
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for msg in pool.imap_unordered(run_task, tasks):
                print(msg, flush=True)
    else:
        for t in tasks:
            print(run_task(t), flush=True)


if __name__ == "__main__":
    main()
