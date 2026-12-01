"""The regime power check's pieces (Claude, 30 Nov 2026)."""
import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import run_power_regime as rp  # noqa: E402
from residual_reversion.synthetic import simulate_market, simulate_market_regime  # noqa: E402


def test_regime_targets_and_common_draws():
    long = simulate_market_regime(T=200000, N=1, n_industries=1, n_style=0, pi_stress=0.0, seed=3).stress
    assert abs(long.mean() - 0.15) < 0.02                       # about 500 stress spells
    spells = [len(list(g)) for k, g in itertools.groupby(long) if k]
    assert 52 < np.mean(spells) < 68
    a = simulate_market_regime(T=20000, N=20, n_industries=1, n_style=0, pi_stress=0.0, planted_share=0.2, seed=3)
    s = a.stress
    u = a.market.idio.values
    assert 1.6 < (u[s] ** 2).mean() / (u[~s] ** 2).mean() < 2.5
    b = simulate_market_regime(T=20000, N=20, n_industries=1, n_style=0, pi_stress=0.6, planted_share=0.2, seed=3)
    assert np.array_equal(a.stress, b.stress) and np.array_equal(a.scale, b.scale)
    assert np.allclose(a.market.idio.values[:, 4:], b.market.idio.values[:, 4:])      # unplanted stocks unchanged
    assert not np.allclose(a.market.idio.values[:, :4], b.market.idio.values[:, :4])


def test_ou_share_in_stress():
    r = simulate_market_regime(T=40000, N=1, n_industries=1, n_style=0, pi_stress=0.8, b=0.9, seed=5)
    u, s = r.market.idio.values[:, 0] / r.scale[:, 0], r.stress
    # lag 1 autocorrelation of the scaled return inside stress: -pi (1 - b) / 2 = -0.04 for an OU share pi = 0.8
    both = s[1:] & s[:-1]
    assert -0.08 < np.corrcoef(u[1:][both], u[:-1][both])[0, 1] < -0.01


def test_existing_simulator_unchanged():
    m = simulate_market(T=50, N=5, seed=0)
    assert m.ou_share == 0.3 and m.b == 0.8 and m.idio.shape == (50, 5)


def test_diagnostics_match_power_check_and_mask_is_flip_invariant():
    from power_check import diagnostics as pc
    dY = simulate_market(T=600, N=30, n_industries=1, n_style=0, ou_share=0.3, b=0.9, seed=1).idio.values
    mask = rp.stress_mask(dY)
    mine = rp.diagnostics(dY, mask, **rp.KW)
    ref = pc(dY, None, **rp.KW)
    assert np.isclose(mine["pooled"], ref["pooled"]) and np.isclose(mine["persistence"], ref["persistence"])
    f = np.where(np.random.default_rng(0).random(dY.shape) < 0.5, -1.0, 1.0)
    assert np.array_equal(mask, rp.stress_mask(dY * f))
    assert abs(mask.mean() - 0.15) < 0.02
