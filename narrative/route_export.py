"""Copy the aggregate results of your own earlier code into results/narrative/route/.

The results themselves are yours: Cointegration-Algorithm (2025 and 2026) and the
PoC (May 2026). Only aggregate tables and figures are copied or summarized: no prices, no spreads,
no per day rows. Files with per pair parameters or per fold rows are reduced to counts and means.
A manifest lists every output with its source.

  python narrative/route_export.py
"""
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
COINT = HERE.parents[1] / "Cointegration-Algorithm"
POC = Path(os.environ.get("RR_POC_DIR", HERE.parents[2] / "poc"))   # the PoC folder (not in this repo)
CODEBASE = HERE.parents[1] / "07_codebase"
OUT = HERE.parent / "results" / "narrative" / "route"

COPY = {   # output name: (source, what it is)
    "coint_summary.csv": (COINT / "results" / "coint_summary_20260410_2048.csv",
                          "rolling Engle-Granger validity per pair (scripts/cointegration_scan.py), April 2026"),
    "cross_pair_summary.csv": (COINT / "results" / "cross_pair_summary_20260410_2113.csv",
                               "pairs ML layer, mean fold AUC per pair and window (scripts/run_models_all_pairs.py)"),
    "validity_split_504d.csv": (COINT / "results" / "validity_split_504d_20260410_2148.csv",
                                "pairs ML layer AUC on cointegration valid and invalid folds (scripts/analyze_validity_split.py)"),
    "hmm_level_summary.csv": (COINT / "results" / "hmm_level_summary_20260416_2149.csv",
                              "3-state level HMM against single regime models, out of sample (scripts/hmm_level.py)"),
    "hmm_nh_level_summary.csv": (COINT / "results" / "hmm_nh_level_summary_20260416_2219.csv",
                                 "non-homogeneous against plain level HMM (scripts/hmm_nh_level.py)"),
    "walkforward_nh_summary.csv": (COINT / "results" / "walkforward_nh_summary_20260415_2335.csv",
                                   "NH-HMM walk-forward (scripts/run_walkforward_nh.py)"),
    "meta_gate_results.md": (CODEBASE / "poc_meta_gate_results.md",
                             "q_t gate and meta-gate results, April 2026 (scripts/qt_meta_gate.py)"),
    "gate_v4_summary.csv": (COINT / "results" / "qt_exp" / "gate_v4_summary_20260415_0421.csv", "q_t gate, summary"),
    "v6_bootstrap.csv": (COINT / "results" / "qt_exp" / "v6_bootstrap_20260415_1319.csv", "q_t feature set routing, bootstrap"),
    "poc_summary.md": (POC / "results" / "phase3_C" / "summary.md", "PoC CNN against the logistic baseline (train_phase3_C.py)"),
    "poc_history.json": (POC / "models" / "history_phase3_C.json", "PoC training history"),
    "poc_eval.png": (POC / "figures" / "phase3_C" / "eval.png", "PoC calibration and score distribution, test set"),
    "poc_detrended_comparison.png": (POC / "phase3_detrended_comparison.png", "PoC notebook figure: detrended windows check"),
    "poc_real_vs_synthetic.png": (POC / "phase3_real_vs_synthetic.png", "PoC notebook figure: real against synthetic AR(1) diagnostics"),
}


def screen_counts() -> pd.DataFrame:
    """Static cointegration screen (scripts/cointegration_screen.py): pass counts, not per pair rows."""
    f = pd.read_csv(COINT / "data" / "parquets" / "coint_flags.csv")
    cols = ["eg_pass", "johansen_pass", "halflife_ok", "panic_suspect", "coint_pass"]
    out = pd.DataFrame({"test": cols, "pairs_passing": [int(f[c].astype(bool).sum()) for c in cols]})
    out["pairs_screened"] = len(f)
    out["share"] = out.pairs_passing / len(f)
    both = int((f.eg_pass.astype(bool) & f.johansen_pass.astype(bool)).sum())
    return pd.concat([out, pd.DataFrame([{"test": "eg_and_johansen", "pairs_passing": both,
                                          "pairs_screened": len(f), "share": both / len(f)}])], ignore_index=True)


def oos_summary() -> pd.DataFrame:
    """Single regime against HMM families (scripts/run_oos_all_pairs.py): means per model and pair."""
    o = pd.read_csv(COINT / "data" / "parquets" / "oos_results.csv")
    return (o.groupby(["category", "pair", "model"])
             .agg(n_folds=("fold", "size"), mean_ls=("mean_ls", "mean"), mean_crps=("mean_crps", "mean"))
             .reset_index())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, (src, what) in COPY.items():
        if not src.exists():
            print(f"missing: {src}")
            continue
        shutil.copy2(src, OUT / name)
        manifest.append({"file": name, "source": src.relative_to(HERE.parents[2]).as_posix(), "what": what,
                         "how": "copied"})
    screen_counts().to_csv(OUT / "coint_screen_counts.csv", index=False)
    manifest.append({"file": "coint_screen_counts.csv", "source": "Cointegration-Algorithm/data/parquets/coint_flags.csv",
                     "what": "static cointegration screen, pass counts", "how": "counted (per pair rows not copied)"})
    oos_summary().to_csv(OUT / "oos_results_summary.csv", index=False)
    manifest.append({"file": "oos_results_summary.csv", "source": "Cointegration-Algorithm/data/parquets/oos_results.csv",
                     "what": "single regime against HMM families, out of sample", "how": "mean per pair and model"})
    pd.DataFrame(manifest).to_csv(OUT / "MANIFEST.csv", index=False)
    print(pd.DataFrame(manifest)[["file", "how"]].to_string(index=False))


if __name__ == "__main__":
    main()
