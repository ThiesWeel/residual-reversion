"""Create notebooks/hmm_procedure/hmm_procedure.ipynb ONCE. Written by Claude.

The notebook is yours to edit: this script refuses to run if the notebook exists, and no other builder
touches it. It is executed once after creation, so it opens with outputs.

  python narrative/route/make_hmm_procedure_notebook.py [--no-execute]
"""
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "notebooks" / "hmm_procedure" / "hmm_procedure.ipynb"

CELLS = [
    ("md", """# The HMM procedure: every step on one pair, from the config

*Created once by Claude on 30 November 2026 (`narrative/route/make_hmm_procedure_notebook.py`, which refuses to overwrite it). This notebook is yours to edit.*

**What it is for.** The full rerun (`narrative/route/run_hmm_config.py`) takes every setting from one config file. This notebook shows that config, lets you change settings in one cell, walks through the whole procedure on one pair with your settings, and saves a config for a full rerun, with a reason for every change.

**How to use it.** Run the cells in order. Change settings only in the cell marked **EDIT HERE**. The walk through fits one pair; `MAX_FOLDS` limits the number of folds so that it runs in a few minutes. The decision rule of Rerun 3 (R3-9) is locked and cannot be changed here."""),
    ("code", """import sys
from pathlib import Path
ROOT = Path.cwd().parents[1]
sys.path[:0] = [str(ROOT / "narrative" / "route"), str(ROOT / "narrative"), str(ROOT)]
import pandas as pd
from IPython.display import display
import hmm_cfg, hmm_walk as hw
pd.set_option("display.max_colwidth", 90); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)

cfg, meta = hmm_cfg.load()                  # narrative/route/hmm_config.yaml
REF, _ = hmm_cfg.load(hmm_cfg.RERUN3)       # Rerun 3, read only
display(hmm_cfg.table(cfg, meta, REF))"""),
    ("md", """## EDIT HERE

Override any setting in Python, then run this cell: it prints what differs from Rerun 3. Examples (remove the `#` to use one):"""),
    ("code", """# ── EDIT HERE ─────────────────────────────────────────────────────────────────
# cfg["states"] = ["ou", "rw", "ou"]                       # e.g. ["ou", "ou"] or ["ou", "rw", "ou", "ou"]
# cfg["state_errors"] = ["student_t", "student_t", "student_t"]   # one entry per state: gaussian or student_t
# cfg["restarts"] = 5                                      # EM restarts per fold (your code: 1)
# cfg["em_max_iter"] = 100                                 # EM iterations (your code: 20)
# cfg["forecast_variance"] = ["corrected", "as_coded"]     # the first one is the main model
# cfg["step_days"] = 21                                    # test days per fold

PAIR = None          # None: EQR/ESS if it is a clean pair, else the clean pair with the most history
VARIANT = "a"        # the spread variant of the walk through ("a" or "b")
MAX_FOLDS = 6        # folds to run in the walk through (each takes about 10 to 30 seconds)
FOLD = 0             # the fold shown in detail
# ───────────────────────────────────────────────────────────────────────────────
hmm_cfg.check_locked(cfg)
changes = hmm_cfg.diff(cfg, REF)
print("settings that differ from Rerun 3:" if changes else "no setting differs from Rerun 3")
for k, old, new in changes:
    print(f"  {k}: {old}  ->  {new}")"""),
    ("md", """## 1. The decision table: how the pair got into the test set

The candidates, the screen on the screen period, and the drop rules, with the current settings (the stored Rerun 3 screen is reused when no screen setting changed; otherwise the screen is rerun, about a minute)."""),
    ("code", """S = hw.screen(cfg)
PAIR = PAIR or hw.choose_pair(S)
steps, detail = hw.decision_table(S, PAIR)
display(steps); display(detail)
ROW = hw.pair_row(S, PAIR)"""),
    ("md", "## 2. The raw data: both legs"),
    ("code", """J = hw.load_pair(cfg, ROW)
hw.plot_legs(cfg, J, ROW)
JT = J.loc[cfg["test_start"]:]
print(f"{len(J)} days in all; {len(JT)} from {cfg['test_start']} (the models' data)")"""),
    ("md", "## 3. Both spreads"),
    ("code", "hw.plot_spreads(cfg, J, ROW)"),
    ("md", "## 4. The walk-forward layout"),
    ("code", """F = hw.plot_folds(cfg, JT)
print(f"{len(F)} folds; the walk through runs the first {min(MAX_FOLDS, len(F))}")"""),
    ("md", """## 5. One fold in detail

The HMM fitted on the fold's training days with the current settings: the parameters per state, the transition matrix, the smoothed state probabilities, and every restart."""),
    ("code", """U_RAW, U_TR, U_TE, D_TR, D_TE = hw.fold_arrays(cfg, JT, ROW, VARIANT, FOLD)
ST, FIT = hw.fit_fold(cfg, U_TR)
display(hw.params_table(FIT, ST).round(5))
print("transition matrix (row: from, column: to)"); display(pd.DataFrame(FIT["A"]).round(3))
print("restarts"); display(pd.DataFrame(FIT["restarts"]))
hw.plot_states(FIT, ST, D_TR, U_TR)"""),
    ("md", """## 6. Forecast densities on a calm and a volatile day

From the fold above: the HMM's one step mixture against the Student t AR(1)+GARCH and the random walk + GARCH, on the test day where the HMM's forecast is narrowest and where it is widest."""),
    ("code", "hw.plot_densities(cfg, ST, FIT, U_TR, U_TE, D_TE, FOLD)"),
    ("md", "## 7. Scores per fold (mean daily log score; higher is better)"),
    ("code", """DAILY, EXTRAS = hw.run_folds(cfg, JT, ROW, VARIANT, MAX_FOLDS)
display(hw.fold_table(DAILY))"""),
    ("md", """## 8. The Student t comparison

Cumulative daily log score difference of the HMM against each single regime baseline over the folds run, with a Diebold Mariano test on these days only (one pair: not the decision rule, which needs all pairs)."""),
    ("code", "display(hw.plot_t_comparison(DAILY))"),
    ("md", """## Points for you to check

Fits on a boundary, states that collapse or go unused, unstable or unconverged restarts, and settings that differ from your original `hmm_level.py`."""),
    ("code", "display(hw.checks(cfg, meta, EXTRAS, ST))"),
    ("md", """## Save for a rerun

Give a reason for **every** changed setting in `REASONS` (setting: reason). Saving refuses without them, and refuses a changed decision rule. It writes `narrative/route/hmm_config_rerun4.yaml` with the changes and reasons as a header, and prints the command for the full rerun. The runner records the changes and reasons in `HMM_DESIGN.md` ("Rerun 4") before it starts."""),
    ("code", """REASONS = {
    # "restarts": "check whether the fits are stable across starting values",
}
SAVE = False         # set to True to save
if SAVE:
    path = hmm_cfg.save_rerun(cfg, meta, REASONS, ROOT / "narrative" / "route" / "hmm_config_rerun4.yaml", name="Rerun 4")
    print(f"saved {path}")
    print("full rerun:  python narrative/route/run_hmm_config.py --config narrative/route/hmm_config_rerun4.yaml --workers 3")
else:
    print("not saved (set SAVE = True); changes that would need a reason:", [k for k, _, _ in hmm_cfg.diff(cfg, REF)])"""),
]


def main():
    if NB.exists():
        sys.exit(f"{NB} exists; it is yours to edit and is never overwritten.")
    cells = [nbformat.v4.new_markdown_cell(t) if kind == "md" else nbformat.v4.new_code_cell(t) for kind, t in CELLS]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NB.parent.mkdir(parents=True, exist_ok=True)
    if "--no-execute" not in sys.argv:
        from nbconvert.preprocessors import ExecutePreprocessor
        ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB.parent)}})
    nbformat.write(nb, NB)
    imgs = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    errs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    print(f"created {NB}: {len(nb.cells)} cells, {imgs} images, {len(errs)} errors")


if __name__ == "__main__":
    main()
