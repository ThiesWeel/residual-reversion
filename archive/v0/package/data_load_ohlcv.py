"""v0: split-adjusted OHLCV loader, used only by the archived trade pipeline. Was in data.py."""
def load_ohlcv(permnos, index: pd.DatetimeIndex, db_path=CRSP_DB_PATH) -> dict:
    """Open, High, Low, Close, Volume per permno, aligned to `index`, adjusted for splits and dividends.

    Close is the total return index, and Open, High and Low are scaled by the same factor.
    Volume is in split-adjusted shares. Missing values stay missing: a filled open would
    show up as a false overnight gap.
    """
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute("""
            select permno, dlycaldt, dlyret, dlyprc, dlyopen, dlyhigh, dlylow, dlyvol * dlycumfacshr as volume
            from dsf_v2
            where permno in (select unnest(?)) and dlycaldt between ? and ?
        """, [[int(p) for p in permnos], index[0].date(), index[-1].date()]).df()
    finally:
        con.close()
    close = (1.0 + _pivot(df, "dlyret")).cumprod().reindex(index)
    scale = close / _pivot(df, "dlyprc").reindex(index)
    prices = {"Open": "dlyopen", "High": "dlyhigh", "Low": "dlylow"}
    out = {f: (_pivot(df, c).reindex(index) * scale).where(lambda d: d > 0) for f, c in prices.items()}
    return {**out, "Close": close, "Volume": _pivot(df, "volume").reindex(index)}


