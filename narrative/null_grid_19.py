"""The forecast skill grid of figure 2 with 19 sign flip draws instead of 2 (audit item C5; CRSP, aggregates only).

narrative/ou_null_diagnosis.py builds results/narrative/q6_null_grid.csv with 2 draws of each null, so its bars show
half the range of two draws, not a test. This script reruns the sign flip null only, with 19 draws, on the same
1,600-stock subsample, the same 24 cells (fit windows 30, 60, 126 and 252 days; horizons 1, 5 and 21 days; with and
without a local trend) and the same diagnostics. Draw i uses seed 1000 i + 17, as in ou_null_diagnosis.grid, so the
mean of draws 0 and 1 must reproduce the published sign_flip_pooled; the script checks this for every cell.

Per cell: real pooled skill, the null's mean and standard deviation over 19 draws, z = (real - mean) / sd, and the
Monte Carlo p-values p_above = (1 + #{null >= real}) / 20 and p_below = (1 + #{null <= real}) / 20.

Decision rule, fixed before the run: a cell shows real above the null if p_above <= 0.05 (real above all 19 draws)
and real below the null if p_below <= 0.05. The README's reading "OU is about as good on the null as on real data"
holds for a cell only if neither applies.

  python narrative/null_grid_19.py            (resumable: finished cells are kept)
Writes results/narrative/q6_null_grid_19.csv (aggregates only).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from power_check import diagnostics  # noqa: E402

OUT = ROOT / "results" / "narrative" / "q6_null_grid_19.csv"
OLD = ROOT / "results" / "narrative" / "q6_null_grid.csv"
DRAWS = 19
FIT = {"none": "no detrending", "local": "detrended (D1 c, D2 a)"}


def main():
    from residual_reversion.config import OUT_DIR
    p = pd.read_pickle(OUT_DIR / "panel_top25_1999_2025.pkl")
    cols = np.random.default_rng(1).choice(p["ret"].shape[1], 1600, replace=False)   # e8's subsample, as q6
    elig = p["eligible"].values[:, cols]
    del p
    dY = pd.read_pickle(OUT_DIR / "residuals_daily_k18.pkl")["dY"].values[:, cols].astype(np.float64)
    old = pd.read_csv(OLD).set_index(["W", "H", "fit"])
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["W", "H", "fit"])
    have = set(zip(done.W, done.H, done.fit))
    t0 = time.time()
    for W in (30, 60, 126, 252):
        L = 252 if W == 252 else 126
        for H in (1, 5, 21):
            for trend, fit in FIT.items():
                if (W, H, fit) in have:
                    continue
                kw = dict(w=W, h=H, L=L, trend=trend, carry=False, chunk=400)
                real = diagnostics(dY, elig, **kw)["pooled"]
                null = []
                for i in range(DRAWS):
                    s = np.where(np.random.default_rng(1000 * i + 17).random(dY.shape) < 0.5, -1.0, 1.0)
                    null.append(diagnostics(s * dY, elig, **kw)["pooled"])
                    del s
                null = np.array(null)
                ref = old.loc[(W, H, fit)]
                if not (np.isclose(real, ref.real_pooled, atol=1e-9) and np.isclose(null[:2].mean(), ref.sign_flip_pooled, atol=1e-9)):
                    print(f"REPRODUCTION FAILED at {W}/{H} {fit}: real {real} vs {ref.real_pooled}, "
                          f"first two draws {null[:2].mean()} vs {ref.sign_flip_pooled}")
                    sys.exit(1)
                row = {"W": W, "H": H, "fit": fit, "real_pooled": real, "null_mean": null.mean(),
                       "null_sd": null.std(ddof=1), "z": (real - null.mean()) / null.std(ddof=1),
                       "gap": real - null.mean(), "p_above": (1 + (null >= real).sum()) / (DRAWS + 1),
                       "p_below": (1 + (null <= real).sum()) / (DRAWS + 1), "null_min": null.min(),
                       "null_max": null.max(), "draws": DRAWS}
                done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                done.to_csv(OUT, index=False, float_format="%.6f")
                have.add((W, H, fit))
                print(f"{W}/{H} {fit}: gap {row['gap']:+.4f} z {row['z']:+.2f} p_above {row['p_above']:.2f} "
                      f"p_below {row['p_below']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    print("all done")


if __name__ == "__main__":
    main()
