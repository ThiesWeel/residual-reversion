"""Phase 3 preparation: the residual panel for 1985 to 1998, data no model has seen (6 December 2026).

  python narrative/cnn_assess/early_data.py

The same pipeline as the 1999 to 2025 panel: the daily point in time universe (top 25% of common stocks by market cap
at the previous close, delisted stocks included; residual_reversion/universe.py) and the two stage rolling PCA with
k = 18 over 252 days (residual_reversion/factor_residuals.py). 1984 is rolling window history only, as 1999 is for
the main panel.

Writes, private (CRSP): outputs/crsp/panel_top25_1984_1998.pkl (the universe cache) and
outputs/crsp/residuals_early_k18.pkl ({"dY", "spectrum", "k"}). Prints only counts. No model is trained or scored
here: the one look at these years waits for a rule agreed with Thies (narrative/cnn_assess/SEARCH.md, Phase 3).
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from residual_reversion.config import OUT_DIR, PanelConfig  # noqa: E402
from residual_reversion.factor_residuals import two_stage_residuals  # noqa: E402
from residual_reversion.universe import load_panel  # noqa: E402

K = 18
PC = PanelConfig(start="1984-01-03", end="1998-12-31")
PATH = OUT_DIR / f"residuals_early_k{K}.pkl"


def main():
    t0 = time.time()
    panel = load_panel(PC)
    print(f"panel: {panel.ret.shape[0]} days, {panel.ret.shape[1]} stocks, "
          f"median {int(np.median(panel.eligible.values.sum(1)))} eligible a day ({time.time() - t0:.0f} s)", flush=True)
    dY, spectrum = two_stage_residuals(panel, K, PC.window, PC.min_obs)
    pd.to_pickle({"dY": dY, "spectrum": spectrum, "k": K}, PATH)
    n = np.isfinite(dY.values).sum(1)
    print(f"residuals: first day with residuals {dY.index[np.argmax(n > 0)].date()}, median {int(np.median(n[n > 0]))} "
          f"stocks a day; written {PATH.name} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
