"""The universe figure of the README, drawn from CRSP (needs the licensed database; run locally).

Public: the figure figures/universe.png and three totals in results/narrative/universe_summary.json
(the median number of stocks per day, the number of stocks that ever qualify, and how many of them leave the data
before the end). Private: the per day and per year counts (outputs/crsp/universe_counts_*.csv), which are CRSP time
series and stay out of the repo under the WRDS terms.

  python narrative/make_universe_figure.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import showcase as sc  # noqa: E402
from residual_reversion.config import OUT_DIR  # noqa: E402
from residual_reversion.universe import load_panel  # noqa: E402


def main():
    panel = load_panel()
    daily = panel.eligible.sum(axis=1).iloc[1:]
    ret, elig = panel.ret.values, panel.eligible.values
    last_day = np.array([np.flatnonzero(np.isfinite(ret[:, j]))[-1] for j in range(ret.shape[1])])
    member = elig.any(axis=0)
    left = (last_day < len(ret) - 1) & member
    yearly = pd.Series(panel.ret.index[last_day[left]].year).value_counts().sort_index()
    summary = {"median_daily": float(daily.median()), "members": int(member.sum()), "delisted": int(left.sum()),
               "first_day": str(daily.index[0].date()), "last_day": str(daily.index[-1].date())}

    out = Path(OUT_DIR)
    daily.rename("stocks").to_csv(out / "universe_counts_daily.csv")          # private
    yearly.rename("left_the_data").to_csv(out / "universe_counts_yearly.csv")  # private
    (sc.NAR / "universe_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    fig = sc.universe_figure(daily, yearly, summary)
    fig.savefig(sc.FIGURES / "universe.png", dpi=110, bbox_inches="tight")
    print(summary)


if __name__ == "__main__":
    main()
