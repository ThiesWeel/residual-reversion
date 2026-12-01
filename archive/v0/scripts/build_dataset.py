"""Build residuals and the (W, h) judgement tables into outputs/."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ou_judge.config import CFG
from ou_judge.dataset import build_all, build_residuals

t0 = time.time()
res = build_residuals(CFG)
print(f"residuals: {res.Y.shape}, {time.time() - t0:.0f}s")
print(res.market.describe().round(3).T)
tables = build_all(CFG)
for (W, h), df in tables.items():
    print(f"W={W} h={h}: rows={len(df):,} splits={df['split'].value_counts().to_dict()} "
          f"P(J>0)={df['y_bin'].mean():.3f} mean J/day={df['J_per_day'].mean():.4f} "
          f"invalid={df['J_invalid'].mean():.3f}")
print(f"done in {time.time() - t0:.0f}s")
