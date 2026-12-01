# Notes on the runs (2026-11-29)

*Written by Claude. Companion to `RUNS.md`, which is appended automatically and keeps only the table.*

* **Defaults unchanged.** Before the detrended reruns, the default commands were rerun and compared with a backup of the earlier outputs (`outputs/crsp/environment/_backup_20261129/`). `skill_diagnostics_pca18.csv`, `meta_*`, `univariate_*` and the episode and row files are identical. `models_*.csv` differ only in the row `gbdt_c` (up to 0.18 percentage points of log loss gain). That row comes from `HistGradientBoostingClassifier`, whose early stopping uses an unseeded random validation split, so it differs from run to run. This is in `e6_models.py` as it was, not caused by the new flags.
* **The dependence rerun reproduces the original.** The rows with fit `none` in `dependence_methods_detrended.csv` equal all 9,440 rows of the original `dependence_methods.csv` (largest difference 0).
* **Order in `RUNS.md`.** Rows are appended when a command finishes, and several jobs ran in parallel, so the table is not in start order. The start time is in the first column.
* **Machine load.** Many runs overlapped, so run times are upper bounds. For example, `e8 --detrend joint` took 523 s while other jobs ran, against about 130 s for the other e8 runs.
* **The string `null`.** pandas reads the word `null` in a CSV as missing. The existing e8 files use `kind = null` (read them with `keep_default_na=False`). The new files use `sign_flip` instead.
* **Stopped run.** The synthetic power curve for D2 (b) (`power_check.py synthetic --trend local --d2 b`) was stopped by Claude Code because the machine ran low on memory while the session was idle. It has no row in `RUNS.md` and no output. It has not been restarted.
