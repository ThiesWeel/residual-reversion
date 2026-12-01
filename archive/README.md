# Archive

Superseded code, kept for the record. Nothing here is part of the current pipeline, nothing here is imported by it, and pytest does not collect it. The files still import the package under its old name `ou_judge`, so they do not run as they are.

## v0: the 95 stock OU judge (October 2026)

The question was: when does a crude, always fittable OU model beat a random walk out of sample, and can a model tell in advance? It used a balanced panel of 95 stocks (2006 to 2024), a fixed k = 6 rolling PCA, AR(1) fits on 60 and 126 day windows, and LightGBM and CNN "judges" scored on log score differences. It was dropped once a visual check showed that the OU fit mostly tracked window shape. The question was then reframed as "when does residual reversion appear at all", on a point in time CRSP universe.

| Folder | What it holds |
|---|---|
| `v0/package/` | `judges`, `cnn`, `features`, `dataset`, `explain`, `analysis`, `ou`, `variants`, `viz`, plus a trade pipeline (`trades`, `trade_features`, `trade_pipeline`). `residuals_drift.py` and `data_load_ohlcv.py` were split out of modules that are still current. |
| `v0/scripts/` | dataset building, judge training, CNN selection, trade models, walk-forward test, and the notebook generators for the above |
| `v0/notebooks/` | `ou_fit_check.ipynb` (the visual check that ended v0) and the judge analysis notebook |
| `v0/tests/` | the 20 v0 tests that were in `tests/test_core.py`; they passed when archived (2026-11-19) |
