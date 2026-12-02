"""Every number the README of 26 November 2026 (docs/README_v0.md) quotes from results/ must match its file.

Each check recomputes a value from results/*.csv, rounds it the way the README prints it, and
looks for that text in the README. A rerun that changes a result then fails here until the
README is updated.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
# the README of 26 November 2026 (the market level work), kept as docs/README_v0.md since the public README of
# 30 November; the public README's numbers are tested in tests/test_readme_public_numbers.py
README = (ROOT / "docs" / "README_v0.md").read_text(encoding="utf-8")


def csv(name):
    return pd.read_csv(RES / name)


def fmt(x, d):
    s = f"{x:.{d}f}"
    return s.replace("-", "$-") + "$" if s.startswith("-") else s


def vr_excess():
    from residual_reversion.report import vr_excess as f
    return f(csv("reversion_replication.csv"))


def ceiling(level, col):
    c = csv("ceiling.csv").query("label == 'reversal strength'").set_index("level")
    return c.loc[level, col]


def baseline(level, model, col="r2"):
    return csv("baselines.csv").query("split == 'test'").set_index(["level", "model"]).loc[(level, model), col]


def reversal(grouping, signal, period, col="sharpe"):
    s = csv("reversal_summary.csv")
    s = s[(s.grouping == grouping) & (s.signal == signal) & s.stop_win & (s.period == period) & (s.costs == "0 bp")]
    return s[col].iloc[0]


def breakeven(period):
    b = csv("breakeven.csv")
    b = b[(b.grouping == "one group") & (b.signal == "PCA residual k=18") & b.stop_win & (b.period == period)]
    return b.breakeven_bp.iloc[0]


CHECKS = [
    # (what, value, decimals, text template in which {} is the formatted value)
    ("VR excess daily q=5", lambda: vr_excess().loc[5, "daily"], 3, "| {} |"),
    ("VR excess daily q=20", lambda: vr_excess().loc[20, "daily"], 3, "| {} |"),
    ("VR excess daily q=60", lambda: vr_excess().loc[60, "daily"], 3, "| {} |"),
    ("VR excess balanced q=60", lambda: vr_excess().loc[60, "balanced"], 3, "| {} |"),
    ("market ceiling", lambda: ceiling("market", "R2_max"), 2, "| Market | {} |"),
    ("market ceiling low", lambda: ceiling("market", "R2_max_lo"), 2, "| {} to "),
    ("market ceiling high", lambda: ceiling("market", "R2_max_hi"), 2, " to {} |"),
    ("cluster ceiling", lambda: ceiling("cluster", "R2_max"), 2, "| Cluster | {} |"),
    ("stock ceiling", lambda: ceiling("stock", "R2_max"), 2, "| Stock | {} |"),
    ("stock ceiling low", lambda: ceiling("stock", "R2_max_lo"), 2, "{} to"),
    ("market shuffle ceiling", lambda: ceiling("market", "R2_max_shuffle"), 2, "({} at market level)"),
    ("market ridge", lambda: baseline("market", "ridge"), 3, "$R^2 = {}$"),
    ("market ridge low", lambda: baseline("market", "ridge", "r2_lo"), 3, "[{},"),
    ("market lgbm", lambda: baseline("market", "lgbm"), 3, "LightGBM {}"),
    ("cluster lgbm", lambda: baseline("cluster", "lgbm"), 3, "LightGBM reaches {}"),
    ("TCN gain over ridge, points", lambda: csv("tcn.csv").set_index("split").loc["test", "gain_over_ridge"] * 100, 1,
     "adds {} points"),
    ("signal share", lambda: csv("reliability_params.csv").set_index(csv("reliability_params.csv").columns[0])
     .loc["market", "signal_share"], 2, "signal share is {}"),
    ("phi", lambda: csv("reliability_params.csv").iloc[0]["phi"], 2, "$\\phi = {}$"),
    ("Sharpe FF12 raw", lambda: reversal("FF12", "raw", "2000-2022"), 2, "2022 is {}"),
    ("Sharpe residual", lambda: reversal("one group", "PCA residual k=18", "2000-2022"), 2, "it is {}"),
    ("Sharpe residual 2000-07", lambda: reversal("one group", "PCA residual k=18", "2000-2007"), 2, "from {} (2000 to 2007)"),
    ("Sharpe residual 2020-25", lambda: reversal("one group", "PCA residual k=18", "2020-2025"), 2, "to {} (2020 to 2025)"),
    ("break-even 2000-07", lambda: breakeven("2000-2007"), 1, "from {} bp (2000 to 2007)"),
    ("break-even 2013-19", lambda: breakeven("2013-2019"), 1, "{} bp (2013 to 2019)"),
    ("break-even 2020-25", lambda: breakeven("2020-2025"), 1, "{} bp (2020 to 2025)"),
    ("placebo ridge mean", lambda: csv("placebo.csv").set_index(["level", "model"]).loc[("market", "ridge"), "placebo_mean"],
     3, "{} (ridge)"),
    ("placebo lgbm mean", lambda: csv("placebo.csv").set_index(["level", "model"]).loc[("market", "lgbm"), "placebo_mean"],
     3, "{} (LightGBM)"),
]


@pytest.mark.parametrize("what,value,decimals,template", CHECKS, ids=[c[0] for c in CHECKS])
def test_readme_quotes_match_results(what, value, decimals, template):
    text = template.format(fmt(value(), decimals))
    assert text in README, f"{what}: expected '{text}' in README.md"


def test_placebo_share_quoted():
    p = csv("placebo.csv").set_index(["level", "model"])
    share = p.loc[("market", "ridge"), "share_at_or_above_real"] * 100
    assert f"{share:.1f}% of ridge runs" in README
    assert np.isclose(p.loc[("market", "ridge"), "r2_real"], baseline("market", "ridge"))
