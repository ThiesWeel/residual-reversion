"""Loading CRSP from a tiny synthetic DuckDB file, and the industry mapping."""
import numpy as np

from residual_reversion.config import Config


def crsp_db(path):
    """Four stocks over three days. Only A and D qualify; D has a 2-for-1 split on day 2."""
    import duckdb
    days = ["2010-01-04", "2010-01-05", "2010-01-06"]
    common = ("NS", "EQTY", "COM", "Y", "CORP", "N", "RW", "A")
    etf = ("NS", "FUND", "ETF", "Y", "ACOR", "R", "RW", "A")
    rows = []
    def add(permno, day, ret, prc, cap, kind=common, opn=None, vol=100.0, factor=1.0):
        rows.append((permno, day, ret, prc, opn or prc, prc * 1.01, prc * 0.99, vol, factor, cap, *kind))
    for i, d in enumerate(days):
        add(1, d, 0.01 * (i + 1), 10.0 + i, 2e6)                      # A: qualifies
        add(2, d, 0.01, 10.0, 2e6, kind=etf)                          # ETF
        add(3, d, None if i == 1 else 0.01, 10.0, 2e6)                # a day without a return
        add(4, d, 0.0, [100.0, 50.0, 50.0][i], 3e6, opn=[100.0, 51.0, 50.0][i],
            vol=[10.0, 20.0, 20.0][i], factor=[2.0, 1.0, 1.0][i])     # D: qualifies, split on day 2
        add(5, d, 0.01, 10.0, 5e5)                                    # below the size floor
    con = duckdb.connect(str(path))
    con.execute("""create table dsf_v2 (permno INTEGER, dlycaldt DATE, dlyret DOUBLE, dlyprc DOUBLE, dlyopen DOUBLE,
        dlyhigh DOUBLE, dlylow DOUBLE, dlyvol DOUBLE, dlycumfacshr DOUBLE, dlycap DOUBLE, sharetype VARCHAR,
        securitytype VARCHAR, securitysubtype VARCHAR, usincflg VARCHAR, issuertype VARCHAR, primaryexch VARCHAR,
        conditionaltype VARCHAR, tradingstatusflg VARCHAR)""")
    con.executemany("insert into dsf_v2 values (" + ",".join("?" * 18) + ")", rows)
    con.close()


def test_load_prices_selects_universe_and_compounds_returns(tmp_path):
    from residual_reversion.data import load_prices, simple_returns
    crsp_db(tmp_path / "c.duckdb")
    cfg = Config(start="2010-01-04", end="2010-01-06")
    p = load_prices(cfg, tmp_path / "c.duckdb")
    assert list(p.columns) == [1, 4] and len(p) == 3
    assert np.allclose(simple_returns(p)[1].values, [0.02, 0.03])


def test_ff12_mapping():
    from residual_reversion.universe import FF12_NAMES, ff12_from_sic
    got = ff12_from_sic(np.array([6020, 4911, 7372, 1000, 2834]))
    assert [FF12_NAMES[i] for i in got] == ["Money", "Utils", "BusEq", "Other", "Hlth"]
