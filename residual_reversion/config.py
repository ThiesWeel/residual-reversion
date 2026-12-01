"""Paths and settings.

CRSP data is licensed and not part of the repository. Point RR_CRSP_DB at a DuckDB file
built by scripts/wrds_download.py; the default is the author's local layout. The two
public series (the daily risk-free rate from Ken French's data library, and VIX) ship in data/public/.
"""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRSP_DB_PATH = Path(os.environ.get("RR_CRSP_DB", ROOT.parent / "wrds_database" / "crsp.duckdb"))
RF_PATH = ROOT / "data" / "public" / "rf_daily.csv"
VIX_PATH = ROOT / "data" / "public" / "vix_daily.csv"
OUT_DIR = Path(os.environ.get("RR_OUT_DIR", ROOT / "outputs" / "crsp"))
RESULTS_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Config:
    """The balanced comparison panel and the time split.

    Balanced panel: common stocks with a return on every day of the sample, worth at least
    min_cap_start dollars on the first day. It has survivorship bias and is kept only to
    show how much reversion that bias creates; the main results use PanelConfig.
    """
    start: str = "2006-01-03"
    end: str = "2024-12-31"
    min_cap_start: float = 1e9

    # Time split: training up to train_end, validation up to val_end, test after.
    train_end: str = "2014-12-31"
    val_end: str = "2018-12-31"


CFG = Config()


@dataclass(frozen=True)
class PanelConfig:
    # Daily point-in-time universe. The year before the first signal is only rolling-window history.
    start: str = "1999-01-04"
    end: str = "2025-12-31"
    top: float = 0.25          # share of common stocks by market cap
    window: int = 252          # PCA and beta window
    min_obs: int = 126         # least returns in the window for a stock outside the core
