"""Load the stock panel from the CRSP database, and the daily risk-free rate and VIX from
the public files in data/public/. Stocks are labelled by CRSP permno."""
import duckdb
import numpy as np
import pandas as pd

from .config import CFG, CRSP_DB_PATH, RF_PATH, VIX_PATH, Config

# Legacy shrcd in (10, 11) and exchcd in (1, 2, 3), regular way and actively trading.
COMMON_STOCK = """sharetype = 'NS' and securitytype = 'EQTY' and securitysubtype = 'COM' and usincflg = 'Y'
    and issuertype in ('ACOR', 'CORP') and primaryexch in ('N', 'A', 'Q')
    and conditionaltype = 'RW' and tradingstatusflg = 'A'"""


def _pivot(df: pd.DataFrame, value: str) -> pd.DataFrame:
    out = df.pivot(index="dlycaldt", columns="permno", values=value).astype(float)
    out.index = pd.to_datetime(out.index)
    out.index.name, out.columns.name = None, None
    return out


def load_prices(cfg: Config = CFG, db_path=CRSP_DB_PATH) -> pd.DataFrame:
    """Total return index (dividends and splits included), dates x permno, balanced panel.

    A stock qualifies if it is a common stock with a return on every trading day of the
    sample and is worth at least cfg.min_cap_start on the first day. Requiring the whole
    sample means stocks that delist or list later are left out, so the panel has
    survivorship bias; the size rule itself uses no later information.
    """
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        period = [cfg.start, cfg.end]
        days = con.execute("select count(distinct dlycaldt) from dsf_v2 where dlycaldt between ? and ?",
                           period).fetchone()[0]
        df = con.execute(f"""
            with panel as (
                select permno from dsf_v2
                where dlycaldt between ? and ? and {COMMON_STOCK}
                group by permno
                having count(dlyret) = ? and arg_min(dlycap, dlycaldt) * 1000 >= ?
            )
            select permno, dlycaldt, dlyret from dsf_v2
            where permno in (select permno from panel) and dlycaldt between ? and ?
        """, [*period, days, cfg.min_cap_start, *period]).df()
    finally:
        con.close()
    return (1.0 + _pivot(df, "dlyret")).cumprod()


def load_rf(index: pd.DatetimeIndex, path=RF_PATH) -> pd.Series:
    """Daily simple risk-free rate (decimal), aligned to `index` by forward fill.

    The RF column of Ken French's daily factor file (one-month T-bill), converted from percent.
    It is the only Fama-French series used: residuals come from PCA, not from FF factors.
    """
    df = pd.read_csv(path, parse_dates=["Date"])
    rf = df.set_index("Date")["RF"].astype(float).sort_index()
    return rf.reindex(rf.index.union(index)).ffill().reindex(index)


def load_vix(index: pd.DatetimeIndex, path=VIX_PATH) -> pd.Series:
    """Daily VIX close, aligned to `index` by forward fill (the file ends 2025-10-09)."""
    df = pd.read_csv(path, parse_dates=["Date"])
    s = df.set_index("Date")["Close_VIX"].astype(float).sort_index()
    return s.reindex(s.index.union(index)).ffill().reindex(index)


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().iloc[1:]
