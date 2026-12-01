"""Download all CRSP daily stock data from WRDS into a DuckDB database. Run it yourself:

    py -3.11 -m venv .venv-wrds
    .venv-wrds\\Scripts\\python -m pip install wrds duckdb
    set WRDS_USERNAME=<your WRDS login>
    .venv-wrds\\Scripts\\python scripts\\wrds_download.py

Use this separate Python 3.11 environment: installing wrds on Python 3.14 would change the
pandas version the rest of the project runs on.

Add --test for a trial: the newest and oldest year of dsf_v2 and all the small tables, saved
to crsp_test.duckdb (replaced on each trial) so the real database is not touched.

Writes crsp.duckdb to the folder of RR_CRSP_DB if that is set, else to wrds_database/ next to
the repository: one DuckDB table per CRSP table, with all columns and CRSP's column names:
  dsf_v2               daily stock file: every security on every date CRSP has
  stocknames_v2        ticker, name, exchange and security type over time
  stksecurityinfohist  full security history, including industry codes
  stkissuerinfohist    full issuer history
  stkdelists           delisting events and reasons
  stkdistributions     dividends, splits and other distributions
  stkshares            shares outstanding over time
  inddlyseriesdata     daily market indexes: indno 1000200 CRSP value-weighted, 1000201 CRSP
                       equal-weighted, 1000502 S&P 500, 1000503 Nasdaq Composite
  indseriesinfohdr, indfamilyinfohdr   index descriptions
  dsp500list_v2        S&P 500 membership over time

Using dsf_v2 (checked against the legacy crsp.dsf, which stops at 2024-12-31):
* Nothing is filtered at download, so it also holds ADRs, ETFs, REITs and closed-end funds.
  Legacy shrcd in (10, 11) corresponds to sharetype = 'NS', securitytype = 'EQTY',
  securitysubtype = 'COM', usincflg = 'Y', issuertype in ('ACOR', 'CORP'). The legacy
  exchcd in (1, 2, 3) corresponds to primaryexch in ('N', 'A', 'Q').
* A delisting is an extra row after the last trade, with dlydelflg = 'Y' and the delisting
  return in dlyret. Use dlyret as it is: adding a delisting return on top counts it twice.
* Days without a trade can be rows too, with dlyprcflg = 'NT'.
* dlyprc is never negative. Check dlyprcflg: 'TR' is a trade, 'BA' a bid/ask average.

Safe to restart: each year of dsf_v2 is committed whole after its row count is compared with
WRDS, finished years are skipped, and the latest year is fetched again in case CRSP has added
dates. Years run newest first, so an interrupted download still holds the most recent data.
"""
import os
import sys
import time
from pathlib import Path

import duckdb

try:
    import wrds
except ImportError:
    sys.exit("Install the WRDS package first:  pip install wrds")

TEST = "--test" in sys.argv
DB_DIR = Path(os.environ["RR_CRSP_DB"]).parent if "RR_CRSP_DB" in os.environ else Path(__file__).resolve().parents[2] / "wrds_database"
DB_PATH = DB_DIR / ("crsp_test.duckdb" if TEST else "crsp.duckdb")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
SMALL_TABLES = ("stocknames_v2", "stksecurityinfohist", "stkissuerinfohist", "stkdelists", "stkdistributions",
                "stkshares", "inddlyseriesdata", "indseriesinfohdr", "indfamilyinfohdr", "dsp500list_v2")
WRDS_USERNAME = os.environ.get("WRDS_USERNAME")  # None: the wrds package asks, or uses ~/.pgpass

if TEST:
    DB_PATH.unlink(missing_ok=True)
db = wrds.Connection(wrds_username=WRDS_USERNAME)
con = duckdb.connect(str(DB_PATH))
con.execute("set memory_limit = '4GB'")
# Type each column from all its rows: a batch can start with many missing values.
con.execute("set pandas_analyze_sample = 100000000")


def table_schema(table):
    """Columns as in WRDS, so the types do not depend on which rows arrive first. Decimals become DOUBLE."""
    info = db.describe_table("crsp", table)
    kinds = ["DOUBLE" if str(k).startswith(("NUMERIC", "DOUBLE")) else str(k) for k in info["type"]]
    return ", ".join(f'"{name}" {kind}' for name, kind in zip(info["name"], kinds))


def save(table, df):
    con.register("batch", df)
    con.execute(f"insert into {table} by name select * from batch")
    con.unregister("batch")


# 0. how far the data goes
span = db.raw_sql("select min(dlycaldt) as first, max(dlycaldt) as last from crsp.dsf_v2",
                  date_cols=["first", "last"]).iloc[0]
print(f"crsp.dsf_v2 runs from {span['first'].date()} to {span['last'].date()}")
first_year, last_year = span["first"].year, span["last"].year

# 1. small tables: replaced whole on every run
for table in SMALL_TABLES:
    df = db.raw_sql(f"select * from crsp.{table}")
    con.execute("begin")
    con.execute(f"create or replace table {table} ({table_schema(table)})")
    save(table, df)
    con.execute("commit")
    print(f"{table}: {len(df):,} rows")
    del df

# 2. daily stock file, one year at a time, fetched per month to keep memory use low
con.execute(f"create table if not exists dsf_v2 ({table_schema('dsf_v2')})")
done = {r[0] for r in con.execute("select distinct year(dlycaldt) from dsf_v2").fetchall()}

for y in (last_year, first_year) if TEST else range(last_year, first_year - 1, -1):
    if y in done and y != last_year:
        print(f"{y}: already downloaded")
        continue
    started = time.time()
    rows = 0
    con.execute("begin")
    con.execute(f"delete from dsf_v2 where year(dlycaldt) = {y}")
    for m in range(1, 13):
        df = db.raw_sql(f"""
            select * from crsp.dsf_v2
            where dlycaldt >= '{y}-{m:02d}-01' and dlycaldt < '{y + m // 12}-{m % 12 + 1:02d}-01'
            order by dlycaldt, permno
        """)
        if not df.empty:
            save("dsf_v2", df)
            rows += len(df)
    expected = db.raw_sql(f"select count(*) as n from crsp.dsf_v2 "
                          f"where dlycaldt between '{y}-01-01' and '{y}-12-31'")["n"].iloc[0]
    if rows != expected:
        con.execute("rollback")
        sys.exit(f"{y}: received {rows:,} rows but WRDS holds {expected:,}. Nothing saved for this year; run again.")
    con.execute("commit")
    print(f"{y}: {rows:,} rows in {time.time() - started:.0f}s", flush=True)

con.close()
db.close()

# Count from a fresh connection: on DuckDB 2.0.0 the first count after a large commit on the
# same connection can wrongly return 0, although the rows are saved.
with duckdb.connect(str(DB_PATH), read_only=True) as check:
    total, securities = check.execute("select count(*), count(distinct permno) from dsf_v2").fetchone()
print(f"done: {DB_PATH} holds {total:,} daily rows for {securities:,} securities")
