# Code

The main files are shown in full on this site, under Code in the menu, and every file is on [GitHub](https://github.com/ThiesWeel/residual-reversion). The links below open the file's page here.

## The pipeline

* [`residual_reversion/universe.py`](code/universe.md). The point-in-time universe, the largest 25% of US common stocks at each previous close, delisted stocks included.
* [`residual_reversion/factor_residuals.py`](code/factor_residuals.md). The two-stage rolling PCA residuals for a changing universe.
* [`residual_reversion/residualizers.py`](code/residualizers.md). The 16 residualization methods compared in Methods.
* [`residual_reversion/factor_count.py`](code/factor_count.md). The rules that count the number of factors.
* [`residual_reversion/reversion.py`](code/reversion.md). OU fits, half lives and reversion measures.
* [`residual_reversion/synthetic.py`](code/synthetic.md). Synthetic markets with planted factors and OU reversion.
* [`residual_reversion/config.py`](code/config.md). The run settings.

## The tests of the notebooks

* [`narrative/power_check.py`](code/power_check.md). The null test and its power on simulated markets with planted reversion.
* [`narrative/detrend.py`](code/detrend.md). The OU fits with and without a trend.
* [`narrative/regime_history/run_paths.py`](code/run_paths.md). The path run of the regime history notebook.
* [`narrative/cnn_crsp/cnn2lib.py`](code/cnn2lib.md) and [`explore_t2.py`](code/explore_t2.md). The CNN and TCN that predict closure.
* [`narrative/cnn_assess/features.py`](code/features.md), [`search.py`](code/search.md) and [`confirm_early.py`](code/confirm_early.md). The judges of OU's error and the paired test, with the search log [`SEARCH.md`](https://github.com/ThiesWeel/residual-reversion/blob/main/narrative/cnn_assess/SEARCH.md).

## Design notes

Each run had its decision rule written before it ran.

* [`narrative/cnn_crsp/DESIGN.md`](https://github.com/ThiesWeel/residual-reversion/blob/main/narrative/cnn_crsp/DESIGN.md)
* [`narrative/regime_history/DESIGN.md`](https://github.com/ThiesWeel/residual-reversion/blob/main/narrative/regime_history/DESIGN.md)
* [`narrative/cnn_assess/DESIGN.md`](https://github.com/ThiesWeel/residual-reversion/blob/main/narrative/cnn_assess/DESIGN.md)
* [`narrative/RUNS.md`](https://github.com/ThiesWeel/residual-reversion/blob/main/narrative/RUNS.md), the log of every run.

## Tests

* [`tests/`](https://github.com/ThiesWeel/residual-reversion/tree/main/tests), unit tests, and [`tests/test_readme_public_numbers.py`](https://github.com/ThiesWeel/residual-reversion/blob/main/tests/test_readme_public_numbers.py), which checks every number on the overview page against its results file.
