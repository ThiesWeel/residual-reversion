"""Checks of the vectorized pieces against direct computation. Run: pytest environment/test_envlib.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import envlib
from residual_reversion.dependence import window_ou


def test_ou_errors_match_window_ou():
    rng = np.random.default_rng(0)
    T, n = 300, 7
    dY = rng.standard_normal((T, n)) * 0.01
    dY[50:55, 2] = np.nan
    e_ou, e_rw, b = envlib.ou_errors(dY)
    for d in (59, 120, 200, 294):
        win, ahead = dY[d - 59:d + 1], dY[d + 1:d + 6]
        ok = np.isfinite(win).all(0) & np.isfinite(ahead).all(0)
        ref = window_ou(win[:, ok], ahead[:, ok])
        assert np.allclose(e_ou[d, ok], ref["err_ou"]) and np.allclose(e_rw[d, ok], ref["err_rw"])
        assert np.allclose(b[d, ok], ref["b"])
        assert np.all(np.isnan(e_ou[d, ~ok]))


def test_skill_uses_only_resolved_forecasts():
    rng = np.random.default_rng(1)
    e_ou, e_rw = rng.random((200, 1)), rng.random((200, 1))
    s = envlib.skill(e_ou, e_rw, L=21)
    t = 150
    d = np.arange(t - 5 - 20, t - 5 + 1)
    assert np.isclose(s[t, 0], 1 - e_ou[d, 0].sum() / e_rw[d, 0].sum())


def test_episodes_and_rows():
    T = 400
    lvl = np.zeros(T); lvl[100:] = 1.0
    rec = np.ones(T); rec[180] = -1.0
    elig = np.ones(T, bool)
    eps = envlib.episodes(lvl, rec, elig, theta=0.5)
    assert eps[0] == (100, 180, True)
    rows = envlib.rows_for(eps[0])
    assert rows[0] == (126, 0) and rows[-1][1] == 1 and all(t < 180 for t, _ in rows)
    # a failure before the at risk period is ignored, censoring by leaving the universe
    rec2 = np.ones(T); rec2[110] = -1.0
    elig2 = elig.copy(); elig2[200:] = False
    assert envlib.episodes(lvl, rec2, elig2, 0.5)[0] == (100, 199, False)
