"""Tests for narrative/power_check.py (written by Claude). Run: pytest narrative

Without planted skill the sign flip test detects at about its false positive rate; with strong
planted skill it detects almost always. Small markets and 9 flips (alpha = 0.1) keep it fast.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import power_check as pc

KW = dict(w=60, h=5, L=63, trend="local", carry=False, chunk=400, step=5)


def test_planted_market_only_changes_planted_stocks():
    a, planted = pc.planted_market(300, 20, 0.3, 0.9, 0.25, seed=3)
    b, _ = pc.planted_market(300, 20, 0.0, 0.9, 0.25, seed=3)
    assert planted.sum() == 5
    assert np.allclose(a[:, ~planted], b[:, ~planted]) and not np.allclose(a[:, planted], b[:, planted])


def test_zero_skill_detects_at_false_positive_rate():
    sims, summ = pc.run_synthetic([0.0], 0.9, 0.2, sims=40, T=500, N=30, flips=9, alpha=0.1, kw=KW)
    for s in pc.TESTED:
        assert summ[f"{s}_detect_rate"].iloc[0] <= 0.25           # expected 0.10
    assert abs(sims["pooled_z"].mean()) < 0.6


def test_strong_skill_is_detected():
    sims, summ = pc.run_synthetic([0.6], 0.8, 0.5, sims=10, T=500, N=30, flips=9, alpha=0.1, kw=KW)
    assert summ["pooled_detect_rate"].iloc[0] >= 0.9
    assert (sims["pooled_planted"] > sims["pooled_real"]).all()


def test_persistence_moves_with_strong_skill_on_a_larger_market():
    # persistence is the weaker statistic: on a small market it does not move at all, so this only
    # checks the direction on a larger one (the power at CRSP size is what the main run measures)
    kw = dict(KW, L=126, step=10)
    sims, _ = pc.run_synthetic([0.6], 0.8, 0.5, sims=4, T=2000, N=100, flips=9, alpha=0.1, kw=kw)
    assert sims["persistence_z"].mean() > 0.5
