"""Tests for narrative/power_pca.py (written by Claude)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import power_pca as pp


def test_episodes_have_the_planned_mean_length():
    m = pp.episodes_mask(20000, 20, 126, np.random.default_rng(0))
    runs = []
    for j in range(20):
        x = m[:, j].astype(int)
        changes = np.flatnonzero(np.diff(x)) + 1
        runs += list(np.diff(np.r_[0, changes, len(x)]))
    assert 90 < np.mean(runs) < 160 and 0.3 < m.mean() < 0.7


def test_one_small_simulation_runs_for_both_residuals(monkeypatch):
    monkeypatch.setattr(pp, "T", 700)
    monkeypatch.setattr(pp, "N", 120)
    monkeypatch.setattr(pp, "KW", dict(w=60, h=5, L=63, trend="local", carry=False, chunk=400, step=5))
    rows = pp.one_sim((0.6, "episodes", 1, 3))
    assert {r["residual"] for r in rows} == {"true", "pca"}
    s = pp.summarize(pd.DataFrame(rows))
    assert len(s) == 2 and set(s.columns) >= {"pooled_detect_rate", "persistence_z_mean"}
