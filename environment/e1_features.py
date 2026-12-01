"""E1: environment features from raw CRSP data (groups A and B of DEFINITION.md), cached per feature.

Writes outputs/crsp/environment/feat_<name>.npy (float32, dates x permno of the panel),
market.csv (group B, one row per date) and coverage.csv (share of eligible stock days with a value, by year).
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from residual_reversion.config import CRSP_DB_PATH, OUT_DIR
from residual_reversion.data import load_vix
import envlib

ENV = OUT_DIR / "environment"
ENV.mkdir(exist_ok=True)
FIELDS = {"dlyprc": "prc", "dlyvol": "vol", "dlyhigh": "high", "dlylow": "low", "dlybid": "bid",
          "dlyask": "ask", "dlyopen": "open", "shrout": "shrout"}
A = ["rv5", "rv21", "range5", "dvol5", "turn5", "spread5", "amihud21", "overnight21", "jump21", "corr21"]

p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
ret, elig, market = p["ret"], p["eligible"], p["market"]
del p
dates, cols = ret.index, ret.columns
T, N = ret.shape
started = time.time()

out = {name: np.lib.format.open_memmap(ENV / f"feat_{name}.npy", "w+", np.float32, (T, N)) for name in A}
con = duckdb.connect(str(CRSP_DB_PATH), read_only=True)
CH = 600
for c0 in range(0, N, CH):
    sub = cols[c0:c0 + CH]
    df = con.execute(f"""select permno, dlycaldt, {', '.join(FIELDS)} from dsf_v2
                         where permno in (select unnest(?)) and dlycaldt between ? and ?""",
                     [[int(x) for x in sub], str(dates[0].date()), str(dates[-1].date())]).df()
    df["dlycaldt"] = pd.to_datetime(df["dlycaldt"])
    raw = {}
    for f, name in FIELDS.items():
        w = df.pivot_table(index="dlycaldt", columns="permno", values=f, aggfunc="last")
        raw[name] = w.reindex(index=dates, columns=sub).astype(float)
    feats = envlib.stock_features(raw, ret[sub], market)
    for name in A:
        out[name][:, c0:c0 + CH] = feats[name].values.astype(np.float32)
    print(f"stocks {c0 + len(sub)}/{N}  {time.time() - started:.0f}s", flush=True)
con.close()
for m in out.values():
    m.flush()

# group B: market context
spec = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["spectrum"]
lam = spec[[c for c in spec.columns if c.startswith("lam")]]
xs = ret.where(elig).std(axis=1)
mkt = pd.DataFrame({
    "mkt_rv21": np.sqrt(envlib.rolling_mean((market ** 2).to_frame(), 21).iloc[:, 0]),
    "vix": load_vix(dates).where(lambda s: s.index <= pd.Timestamp("2025-10-09")),
    "disp21": envlib.rolling_mean(xs.to_frame(), 21).iloc[:, 0],
    "lam1": lam.iloc[:, 0] / lam.sum(axis=1).where(lam.notna().all(axis=1)),
}, index=dates)
mkt.to_csv(ENV / "market.csv")

# coverage
e = elig.values
year = dates.year.values
rows = []
for name in A:
    v = np.load(ENV / f"feat_{name}.npy", mmap_mode="r")
    fin = np.isfinite(v) & e
    rows.append({"feature": name, **{str(y): fin[year == y].sum() / max(e[year == y].sum(), 1)
                                      for y in range(1999, 2026)}})
for name in mkt.columns:
    rows.append({"feature": name, **{str(y): mkt[name][year == y].notna().mean() for y in range(1999, 2026)}})
cov = pd.DataFrame(rows).set_index("feature").round(3)
cov.to_csv(ENV / "coverage.csv")
print(cov.iloc[:, ::3].to_string())
print(f"done in {time.time() - started:.0f}s")
