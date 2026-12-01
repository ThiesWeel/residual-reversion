"""Create notebooks/cnn_procedure/cnn_procedure.ipynb ONCE. Written by Claude.

The notebook is yours to edit: this script refuses to run if the notebook exists, and no other builder touches
it. It is executed once after creation, so it opens with outputs.

  python narrative/cnn_oos/make_cnn_procedure_notebook.py [--no-execute]
"""
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "notebooks" / "cnn_procedure" / "cnn_procedure.ipynb"

CELLS = [
    ("md", """# The CNN on an out-of-sample target: every step, from the config

*Created once by Claude on 30 November 2026 (`narrative/cnn_oos/make_cnn_procedure_notebook.py`, which refuses to overwrite it). This notebook is yours to edit.*

**What it is for.** Run 1 (`narrative/cnn_oos/`: `build.py`, `train.py`, `report.py`, `analysis.py`) takes every setting from one config. This notebook shows the config, lets you change settings in one cell, walks through the procedure step by step on one portfolio and one window, shows the stored results, offers a quick retrain on a small subset to see the effect of a change, and saves a config for a full rerun with a reason for every change. The decision rule is locked."""),
    ("code", """import sys
from pathlib import Path
ROOT = Path.cwd().parents[1]
sys.path[:0] = [str(ROOT / "narrative" / "cnn_oos"), str(ROOT / "narrative"), str(ROOT)]
import pandas as pd
from IPython.display import display
import cnn_cfg, cnn_walk as cw
pd.set_option("display.max_colwidth", 90); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)

cfg, meta = cnn_cfg.load()                 # narrative/cnn_oos/cnn_config.yaml
REF, _ = cnn_cfg.load(cnn_cfg.RUN1)        # run 1, read only
display(cnn_cfg.table(cfg, meta, REF))"""),
    ("md", "## EDIT HERE\n\nOverride any setting, then run this cell: it prints what differs from run 1. Examples (remove the `#`):"),
    ("code", """# ── EDIT HERE ─────────────────────────────────────────────────────────────────
# cfg["input_days"] = 96; cfg["target_days"] = 30        # a longer target (both must add up to window_days)
# cfg["target_clip_percentiles"] = [0.5, 99.5]           # a looser clip
# cfg["v3_pre_days"] = 252                               # one year of drift history in V3
# cfg["huber_delta"] = 0.1                               # a wider Huber loss
# cfg["torch_seed"] = 1                                  # another training seed

SERIES = 0           # which portfolio the walk through shows (index in your portfolio files)
WINDOW = 600         # which window of it (window number; the start is WINDOW * window_step days in)
QUICK = True         # run the quick retrain (section e)
QUICK_FRAC, QUICK_EPOCHS = 0.05, 3
# ───────────────────────────────────────────────────────────────────────────────
cnn_cfg.check_locked(cfg)
changes = cnn_cfg.diff(cfg, REF)
print("settings that differ from run 1:" if changes else "no setting differs from run 1")
for k, old, new in changes:
    print(f"  {k}: {old}  ->  {new}")"""),
    ("md", "## (b) The decisions\n\nEvery decision, what was done, where in the code, what your PoC did, who decided, and the alternative not taken."),
    ("code", "display(cw.decision_table())"),
    ("md", "## (c) Step by step\n\n### One portfolio's log index, and how windows are cut from it"),
    ("code", """TK, X = cw.one_series(SERIES)
cw.plot_series_windows(TK, X, cfg, WINDOW)
print(f"{TK}: {len(X)} days, {(len(X) - cfg['window_days']) // cfg['window_step'] + 1} windows")"""),
    ("md", "### One window: the fit on days 1 to 106, frozen, and the one step forecasts on days 107 to 126"),
    ("code", """DATES, W, START = cw.window(X, cfg, WINDOW)
display(cw.explain_window(DATES, W, cfg).to_frame("value"))"""),
    ("md", """### How the target number comes out

$$\\text{target} = \\frac{\\text{MAE}_{RW} - \\text{MAE}_{OU}}{\\text{MAE}_{RW}}, \\qquad e^{OU}_k = Z_k - \\phi Z_{k-1}, \\quad e^{RW}_k = Z_k - Z_{k-1},$$

with $Z$ the window minus the frozen line, $k$ over the 20 target days, each forecast from the actual previous value. The table above gives the two MAEs and the target, and checks it against `build.py`. Positive: OU beat the random walk after the window."""),
    ("md", "### The same window under V1, V2 and V3"),
    ("code", "display(cw.variants_table(X, START, cfg))"),
    ("md", "### The same series and window after the sign flip"),
    ("code", "display(cw.plot_flip(TK, X, cfg, WINDOW))"),
    ("md", "### The split on a timeline"),
    ("code", "display(cw.split_timeline(cfg).to_frame('windows'))"),
    ("md", "### The architecture, layer by layer, for one input of 106 days"),
    ("code", """ARCH, NPAR = cw.architecture(cfg)
display(ARCH); print(f"{NPAR:,} parameters")"""),
    ("md", "### Training and validation loss"),
    ("code", "cw.loss_curves(extra=cw.RES / 'run1_check' / 'train_v1_real.json')"),
    ("md", "## (d) Results (stored, run 1)\n\nThe metrics on the test windows, the differences behind the decision rule, and the verdict."),
    ("code", """WIDE, DIFF, VERDICT = cw.results_tables()
display(WIDE); display(DIFF); display(VERDICT)
cw.plot_binned("v1"); cw.plot_binned("v3")"""),
    ("md", """## (e) Quick retrain

On a small share of the training tickers and a few epochs, the CNN is trained with run 1's settings and with yours, on the same subset, and scored on the same test windows. Small: it shows the direction of an effect, not its size."""),
    ("code", """if QUICK:
    display(cw.quick_retrain(cfg, QUICK_FRAC, QUICK_EPOCHS))
else:
    print("set QUICK = True in the EDIT HERE cell")"""),
    ("md", """## (f) Save for a rerun

Give a reason for **every** changed setting in `REASONS`. Saving refuses without them, and refuses a changed decision rule. It writes `narrative/cnn_oos/cnn_config_run2.yaml` with the changes and reasons as a header, and prints the commands for the full rerun."""),
    ("code", """REASONS = {
    # "target_clip_percentiles": "check whether the clip shapes the result",
}
SAVE = False
if SAVE:
    path = cnn_cfg.save_run(cfg, meta, REASONS, ROOT / "narrative" / "cnn_oos" / "cnn_config_run2.yaml", name="Run 2")
    print(f"saved {path}")
    for step in ("build.py both", "train.py", "report.py", "analysis.py"):
        print(f"python narrative/cnn_oos/{step.split()[0]} {' '.join(step.split()[1:])} --config narrative/cnn_oos/cnn_config_run2.yaml".replace("  ", " "))
else:
    print("not saved (set SAVE = True); changes that would need a reason:", [k for k, _, _ in cnn_cfg.diff(cfg, REF)])"""),
    ("md", """## Deeper analysis: is it trend strength?

From the stored predictions and windows of run 1 (`narrative/cnn_oos/analysis.py`). Trend strength per test window on days 1 to 106: the absolute t-statistic of the slope, $|t|$, and the drift in daily sd units, $|b| \\cdot 106 / \\sigma$. Per decile of $|t|$: the mean target, the CNN's mean prediction, the CNN's rank correlation within the decile, and the share of windows where OU wins. Then the CNN's rank correlation with the target after controlling for both trend measures (a partial rank correlation), real against null with the month bootstrap, and the same for Baseline 2 refitted without its trend feature. Last, the CNN's rank correlation by series kind and by test year."""),
    ("code", """DEC, PART, BRK = cw.trend_tables()
display(DEC.round(3))
display(PART.round(3))
display(BRK.pivot_table(index=["by", "group"], columns=["variant", "sample"], values="cnn_spearman").round(3))
from IPython.display import Image
display(Image(str(ROOT / "results" / "narrative" / "evidence" / "E1_oos_trend.png")))"""),
    ("md", "## Points for you to check"),
    ("code", """import json
pts = []
for k, v in cfg.items():
    o = meta[k]["original"]
    if o and not o.startswith("the same") and not o.startswith("none") and not k.startswith("rule_"):
        pts.append(("differs from your PoC", k, f"{v}  (your PoC: {o})"))
for n in ("v1_real", "v1_null", "v2_real", "v2_null", "v3_real", "v3_null"):
    j = json.loads((cw.RES / f"train_{n}.json").read_text())
    pts.append(("target clipping", n, f"clipped to [{j['clip'][0]:.3f}, {j['clip'][1]:.3f}] (2% of training targets by construction)"))
    if n.startswith("v2"):
        pts.append(("size of V2", n, f"{j['train']:,} training, {j['val']:,} validation, {j['test']:,} test windows"))
for what, why in (("one training seed per run", "no spread over seeds; the real minus null gap could be compared with it"),
                  ("overlapping windows", "windows start every 5 days, so neighbouring test windows share 121 of 126 days; the month bootstrap keeps months together, not tickers"),
                  ("V2 thresholds", "20% cap, twice the long-run drift, 53 day halves, a factor of 3: chosen in your instructions, not tuned; the filter passes matched random walks about as often as real windows"),
                  ("V3 history", "756 days (3 years) before the window; windows without it are dropped"),
                  ("Baseline 2 model", "linear regression for the rank correlation, your balanced logistic regression for the AUC"),
                  ("the null target is more predictable than the real one", "see the trend analysis above: whether trend strength explains it")):
    pts.append(("looks arbitrary or open", what, why))
chk = cw.PRIVATE / "run1_check" / "pred_v1_real.parquet"
if chk.exists():
    from scipy.stats import spearmanr
    a, b = pd.read_parquet(cw.PRIVATE / "pred_v1_real.parquet"), pd.read_parquet(chk)
    pts.append(("training is not bit reproducible", "deterministic = false",
                f"retraining V1 real with run 1's config and seed gave a CNN rank correlation of {spearmanr(b.cnn, b.target).statistic:.3f} "
                f"against {spearmanr(a.cnn, a.target).statistic:.3f}; the two networks' predictions correlate "
                f"{a.cnn.corr(b.cnn):.2f} (GPU kernels are not deterministic). The decision rule's intervals do not include this."))
display(pd.DataFrame(pts, columns=["check", "setting", "detail"]))"""),
]


def main():
    global NB
    if "--trial" in sys.argv:                     # a test build outside notebooks/, so the real one is made only once
        NB = Path(sys.argv[sys.argv.index("--trial") + 1]) / "cnn_procedure_trial.ipynb"
        NB.parent.mkdir(parents=True, exist_ok=True)
        if NB.exists():
            NB.unlink()
    elif NB.exists():
        sys.exit(f"{NB} exists; it is yours to edit and is never overwritten.")
    cells = [nbformat.v4.new_markdown_cell(t) if kind == "md" else nbformat.v4.new_code_cell(t) for kind, t in CELLS]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NB.parent.mkdir(parents=True, exist_ok=True)
    if "--no-execute" not in sys.argv:
        from nbconvert.preprocessors import ExecutePreprocessor
        run_dir = NB.parent if "--trial" not in sys.argv else ROOT / "notebooks" / "cnn_procedure"
        run_dir.mkdir(parents=True, exist_ok=True)
        ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(run_dir)}})
    nbformat.write(nb, NB)
    imgs = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    errs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    print(f"created {NB}: {len(nb.cells)} cells, {imgs} images, {len(errs)} errors")
    for e in errs:
        print(e.get("ename"), e.get("evalue"))


if __name__ == "__main__":
    main()
