"""figures/regime_history.png for the README, from the 01b path run (results/narrative/regime_history/paths_*.csv)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "narrative"))
import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

figstyle.style()
RES = ROOT / "results" / "narrative" / "regime_history"


def marks(ax):
    for d, lab in ((116, "fit days leave\nthe blocks"), (368, "PCA windows leave\nthe blocks")):
        ax.axvline(d, color=figstyle.TEXT2, lw=0.8, ls="--")
        ax.text(d + 4, 0.97, lab, transform=ax.get_xaxis_transform(), va="top", fontsize=7, color=figstyle.TEXT2)


S = pd.read_csv(RES / "paths_stocks_ou_0.csv")
s = S.stock.unique()[3]
g = S[S.stock == s]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
for _, gh in g.groupby("hist"):
    ax.plot(gh.day, gh.phi, color=figstyle.REAL, lw=0.7, alpha=0.35)
o = g.drop_duplicates("day")
ax.plot(o.day, o.phi_oracle, color=figstyle.TEXT, lw=1.6, label="oracle (OU on the true residual)")
ax.plot([], [], color=figstyle.REAL, lw=1, label="one line per history")
marks(ax)
ax.set_xlabel("last day of the OU fit, counted in identical days")
ax.set_ylabel(r"fitted $\phi$")
ax.set_title("One stock: the same days give a different fit", loc="left")
ax.legend(fontsize=8, loc="lower left")
ax = axes[1]
for p, lab, col in (("ou", "reversion planted", figstyle.REAL), ("rw", "no reversion", figstyle.NULL)):
    a = pd.read_csv(RES / f"paths_{p}_0.csv")
    ax.plot(a.day, a.phi_sd_median_stock, color=col, lw=1.3, label=lab)
marks(ax)
ax.set_xlabel("last day of the OU fit")
ax.set_ylabel(r"sd of a stock's $\hat\phi$ over histories")
ax.set_title("All stocks: it fades only with the PCA's memory", loc="left")
ax.legend(fontsize=8, loc="lower left")
plt.tight_layout()
fig.savefig(ROOT / "figures" / "regime_history.png", dpi=150, bbox_inches="tight")
print("figures/regime_history.png")
