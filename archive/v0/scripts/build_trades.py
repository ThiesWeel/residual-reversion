"""Build the A&L trade events and report base rates (no model). Writes outputs/trades_W{W}.parquet."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ou_judge.config import CFG, OUT_DIR
from ou_judge.dataset import build_residuals
from ou_judge.trades import assign_split, build_trades, month_block_bootstrap

pd.set_option("display.width", 220)
res = build_residuals(CFG)


def summary(d, v):
    r = d[f"ret_{v}"]
    lo, hi = month_block_bootstrap(d, lambda x: 1e4 * x[f"ret_{v}"].mean(), n_boot=500)
    wlo, whi = month_block_bootstrap(d, lambda x: (x[f"ret_{v}"] > 0).mean(), n_boot=500)
    return {"n": len(d), "hit rate": (r > 0).mean(), "hit CI": f"[{wlo:.3f}, {whi:.3f}]",
            "mean bp": 1e4 * r.mean(), "mean bp CI": f"[{lo:.1f}, {hi:.1f}]", "median bp": 1e4 * r.median(),
            "mean ret/vol": d[f"ret_vol_{v}"].mean(), "mean hold": d[f"hold_{v}"].mean(),
            "reached target": d[f"target_{v}"].mean()}


for W in (60, 126):
    tr = build_trades(res, W=W)
    tr["split"] = assign_split(tr, CFG.train_end, CFG.val_end)
    tr.to_parquet(OUT_DIR / f"trades_W{W}.parquet", index=False)
    print(f"\n===== W = {W}: {len(tr):,} trades, {tr['ticker'].nunique()} stocks, "
          f"{len(tr) / tr['ticker'].nunique() / 18:.1f} per stock-year =====")
    rows = []
    for v in ("frozen", "rolling"):
        for sp in ("train", "val", "test", "all"):
            d = tr if sp == "all" else tr[tr["split"] == sp]
            rows.append({"exit": v, "split": sp, **summary(d, v)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    side = tr.groupby("side").apply(lambda d: pd.Series({"n": len(d), "hit": (d.ret_frozen > 0).mean(),
                                                         "mean bp": 1e4 * d.ret_frozen.mean()}), include_groups=False)
    print("by side (frozen):"); print(side.round(3).to_string())
    yr = tr.groupby(tr["date"].dt.year).apply(lambda d: pd.Series({
        "n": len(d), "hit frozen": (d.ret_frozen > 0).mean(), "bp frozen": 1e4 * d.ret_frozen.mean(),
        "hit rolling": (d.ret_rolling > 0).mean(), "bp rolling": 1e4 * d.ret_rolling.mean()}), include_groups=False)
    print("by entry year:"); print(yr.round(2).to_string())
