# Archive

Superseded code, kept for the record. Nothing here is part of the current pipeline, nothing here is imported by it, and pytest does not collect it. Files are kept as they were when archived; their relative paths and imports point to their old locations, so they do not run as they are. The v0 files still import the package under its old name `ou_judge`.

## v0: the 95 stock OU judge (October 2026)

The question was: when does a crude, always fittable OU model beat a random walk out of sample, and can a model tell in advance? It used a balanced panel of 95 stocks (2006 to 2024), a fixed k = 6 rolling PCA, AR(1) fits on 60 and 126 day windows, and LightGBM and CNN "judges" scored on log score differences. It was dropped once a visual check showed that the OU fit mostly tracked window shape. The question was then reframed as "when does residual reversion appear at all", on a point in time CRSP universe.

| Folder | What it holds |
|---|---|
| `v0/package/` | `judges`, `cnn`, `features`, `dataset`, `explain`, `analysis`, `ou`, `variants`, `viz`, plus a trade pipeline (`trades`, `trade_features`, `trade_pipeline`). `residuals_drift.py` and `data_load_ohlcv.py` were split out of modules that are still current. |
| `v0/scripts/` | dataset building, judge training, CNN selection, trade models, walk-forward test, and the notebook generators for the above |
| `v0/notebooks/` | `ou_fit_check.ipynb` (the visual check that ended v0) and the judge analysis notebook |
| `v0/tests/` | the 20 v0 tests that were in `tests/test_core.py`; they passed when archived (2026-11-19) |
| `v0/results/` | v0 judge and phase 0 aggregates (formerly `results/history/`) |

## The market level plan (November 2026), archived 2 December 2026

The eight step plan: residualization choice, market level reversion and reversal returns, monthly labels, the predictability ceiling, ridge and TCN prediction, reliability. Superseded by the per stock work in `narrative/` and the README.

| Folder | What it holds |
|---|---|
| `market_level/package/` | `labels`, `reliability`, `report`, `reversal`, `clusters` |
| `market_level/scripts/` | `run_ceiling`, `run_baselines`, `run_placebo`, `run_tcn`, `run_reliability`, `run_reversal_test`, `run_reversion_replication`, `run_onatski_dynamic`, `reproduce`, `make_results`, and the builders of the method and overview notebooks |
| `market_level/tests/` | their tests, and the number test of `README_v0.md` |
| `market_level/notebooks/` | `methods/01` to `07` and `00_project_overview.ipynb` |
| `market_level/docs/` | `README_v0.md`, `label_definitions.md`, `research_log.md`, `codebase.md` |
| `market_level/results/` | the aggregate tables and figures of the plan (formerly the top level of `results/`) |

## Other archived pieces (2 December 2026)

| Folder | What it holds |
|---|---|
| `story/` | the story notebooks (the original idea, told as one argument) and their builder |
| `cnn_crsp_v1/` | design v1 of the CNN on CRSP residual spreads (V1 to V3 detrending variants): design, build, train, report, figure, the v1 windows notebook builder |
| `run_drivers/` | shell scripts that ran the long jobs one after another and appended to a private run log |
| `environment/` | `e8b` and `e8c`, direction and persistence diagnostics |
| `notebook_builders/` | the one time builders of the first HMM and CNN procedure notebooks |

* `notebooks/03_hmm.ipynb`: the HMM on pair spreads (Yahoo Finance data), archived on 7 December 2026 because it sits outside the PCA residual story. Its builder is `notebook_builders/make_hmm_presentation.py`, checked by `notebook_builders/test_presentations.py`.
* `notebooks/01_methods_old.ipynb`, `01a_common_factors.ipynb`, `_style_sample.ipynb`, `evidence/` (E0 to E7), `cnn_procedure/` and `hmm_procedure/`: earlier notebooks, archived on 7 December 2026. Methods v2 became `notebooks/01_methods.ipynb`.
* `notebook_builders/` also holds, since 7 December 2026, the builders that are no longer used: `make_hmm_presentation.py` and its test `test_presentations.py` (the archived HMM notebook), `make_cnn_tcn_presentation.py` (the CNN and TCN notebook, merged by hand into `notebooks/02_assessing_ou.ipynb`), and `make_evidence_notebooks.py` and `make_private_examples.py` (the archived evidence notebooks).
