"""Shared figure style for the narrative figures. Colors from the validated reference
palette of the chart guidelines: slot 1 blue for real data, slot 2 orange for the null, slot 3 aqua
for a third series; text in text inks, recessive grid, thin lines."""
import sys

import matplotlib

# Agg only for scripts; inside a notebook keep the inline backend so plt.show() displays.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

REAL, NULL, THIRD, FOURTH = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "lines.markersize": 6, "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11,
        "ytick.labelsize": 11, "legend.fontsize": 10, "legend.frameon": False,
    })
