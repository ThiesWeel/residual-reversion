"""Daily point-in-time universe from CRSP, including stocks that later delist.

A stock is eligible on day t if at the close of day t-1 it was a common stock in the top
`top` share of all common stocks by market cap, the rule of Cartea, Cucuringu and Jin (2023).
The decision uses only t-1, so t's return is earned after it is made. Returns stay in the
panel outside eligibility, because the rolling windows need a stock's earlier history. The
last row of a delisted stock holds its delisting return.
"""
from dataclasses import dataclass, fields

import duckdb
import numpy as np
import pandas as pd

from .config import CRSP_DB_PATH, OUT_DIR, PanelConfig
from .data import COMMON_STOCK, load_rf

# Fama-French 12 industries by SIC code (Siccodes12 from Ken French's data library); the last is "Other".
FF12 = {
    "NoDur": [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)],
    "Durbl": [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716), (3750, 3751),
              (3792, 3792), (3900, 3939), (3990, 3999)],
    "Manuf": [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629), (3700, 3709),
              (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799), (3830, 3839), (3860, 3899)],
    "Enrgy": [(1200, 1399), (2900, 2999)],
    "Chems": [(2800, 2829), (2840, 2899)],
    "BusEq": [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)],
    "Telcm": [(4800, 4899)],
    "Utils": [(4900, 4949)],
    "Shops": [(5000, 5999), (7200, 7299), (7600, 7699)],
    "Hlth": [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)],
    "Money": [(6000, 6999)],
}
FF12_NAMES = [*FF12, "Other"]


def ff12_from_sic(sic: np.ndarray) -> np.ndarray:
    """Industry number 0..11 for an array of SIC codes; anything unlisted is Other (11)."""
    out = np.full(sic.shape, 11, dtype=np.int8)
    for i, ranges in enumerate(FF12.values()):
        for lo, hi in ranges:
            out[(sic >= lo) & (sic <= hi)] = i
    return out


@dataclass
class Panel:
    ret: pd.DataFrame       # simple returns, dates x permno, NaN when not listed or without a return
    eligible: pd.DataFrame  # bool, decided from day t-1
    industry: np.ndarray    # FF12 number per date and permno, carried forward, int8
    rf: pd.Series
    market: pd.Series       # CRSP value-weighted total return
    cap: pd.DataFrame | None = None   # market cap at each day's close (float32), for cap weights; use it lagged


def build_panel(pc: PanelConfig = PanelConfig(), db_path=CRSP_DB_PATH) -> Panel:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        period = [pc.start, pc.end]
        top = con.execute(f"""
            with common as (
                select permno, dlycaldt, dlycap from dsf_v2
                where dlycaldt between ? and ? and {COMMON_STOCK} and dlycap > 0
            ), cut as (
                select dlycaldt, quantile_cont(dlycap, ?) as floor from common group by 1
            )
            select c.permno, c.dlycaldt from common c join cut using (dlycaldt) where c.dlycap >= cut.floor
        """, [*period, 1.0 - pc.top]).df()
        df = con.execute("""
            select permno, dlycaldt, dlyret, siccd, dlycap from dsf_v2
            where permno in (select unnest(?)) and dlycaldt between ? and ?
        """, [[int(p) for p in top["permno"].unique()], *period]).df()
        market = con.execute("""
            select dlycaldt, dlytotret from inddlyseriesdata where indno = 1000200 and dlycaldt between ? and ?
            order by 1
        """, period).df()
    finally:
        con.close()
    ret = df.pivot(index="dlycaldt", columns="permno", values="dlyret").astype(float)
    ret.index = pd.to_datetime(ret.index)
    ret.index.name, ret.columns.name = None, None
    market = pd.Series(market["dlytotret"].astype(float).values, pd.to_datetime(market["dlycaldt"]))
    market.index.name = None
    dates = market.index
    ret = ret.reindex(dates)
    sic = df.pivot(index="dlycaldt", columns="permno", values="siccd").astype(float)
    sic.index = pd.to_datetime(sic.index)
    # Codes are forward filled, and a stock's first known code also fills the days before it (bfill): a small
    # look-ahead on days with a return but no code yet. Only the FF12 industry residualizations and inputs built
    # from them use these codes; the PCA residuals (k = 18) behind the published results do not.
    sic = sic.reindex(dates)[ret.columns].ffill().bfill().fillna(0).values

    was_top = np.zeros(ret.shape, dtype=bool)
    was_top[dates.get_indexer(pd.to_datetime(top["dlycaldt"])), ret.columns.get_indexer(top["permno"])] = True
    eligible = pd.DataFrame(np.vstack([np.zeros((1, ret.shape[1]), dtype=bool), was_top[:-1]]), dates, ret.columns)
    cap = df.pivot(index="dlycaldt", columns="permno", values="dlycap").astype(np.float32)
    cap.index = pd.to_datetime(cap.index)
    cap.index.name, cap.columns.name = None, None
    cap = cap.reindex(dates)[ret.columns]
    return Panel(ret, eligible, ff12_from_sic(sic), load_rf(dates), market, cap)


def load_panel(pc: PanelConfig = PanelConfig(), cache: bool = True) -> Panel:
    path = OUT_DIR / f"panel_top{int(pc.top * 100)}_{pc.start[:4]}_{pc.end[:4]}.pkl"
    if cache and path.exists():
        try:
            panel = Panel(**pd.read_pickle(path))
            if panel.cap is not None:
                return panel
        except Exception:  # an older cache format: rebuild it
            pass
    panel = build_panel(pc)
    if cache:
        # plain fields, so the cache does not depend on the module path of Panel
        pd.to_pickle({f.name: getattr(panel, f.name) for f in fields(panel)}, path)
    return panel


def balanced_panel(ret: pd.DataFrame, rf: pd.Series, market: pd.Series) -> Panel:
    """Wrap a complete return panel so the same code runs on it: every stock is always eligible."""
    eligible = pd.DataFrame(True, ret.index, ret.columns)
    return Panel(ret, eligible, np.zeros(ret.shape, dtype=np.int8), rf, market)
