"""Tests of the regime history runs (DESIGN.md): the histories, the residuals and the OU fit."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]
_spec = importlib.util.spec_from_file_location("regime_history_run", HERE / "run.py")
rh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rh)
import cnn2lib as c2  # noqa: E402
from residual_reversion.factor_residuals import two_stage_residuals  # noqa: E402


def test_calm_history_is_simulate_market():
    m = rh.market("ou", 0)
    x = rh.returns(m, "AAAAA")
    assert np.allclose(x, m.panel.ret.values - m.panel.rf.values[:, None])


def test_spells_change_only_their_days():
    m = rh.market("ou", 1)
    a, b, c = (rh.returns(m, h) for h in ("AAAAA", "AABAA", "AAACA"))
    d2 = slice(rh.WIN + 2 * rh.SPELL, rh.WIN + 3 * rh.SPELL)
    d3 = slice(rh.WIN + 3 * rh.SPELL, rh.WIN + 4 * rh.SPELL)
    for other, d in ((b, d2), (c, d3)):
        diff = np.abs(other - a).max(1)
        assert diff[d].min() > 0 and np.delete(diff, np.arange(rh.T)[d]).max() == 0
    f = m.factors.values
    assert np.allclose(b[d2] - a[d2], np.outer(f[d2, 0] * (rh.STRESS - 1), m.loadings[0][:, 0]))


def test_residuals_match_two_stage_residuals():
    m = rh.market("rw", 2)
    r = rh.one_history(m, "AAAAA")
    dY, _ = two_stage_residuals(m.panel, rh.K)
    phi = rh.ou_phi(dY.values[rh.T - rh.M:].astype(np.float64))
    assert np.allclose(r["phi"], phi, atol=1e-4)


def test_ou_phi_is_the_window_fit():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(400) * 0.01
    w = c2.window_block(x, np.array([260]), 10)
    assert np.isclose(rh.ou_phi(x[260:260 + 116, None])[0], w["phi"][0])


def test_other_k_gives_the_fit_only_and_matches_two_stage_residuals():
    m = rh.market("ou", 4)
    r = rh.one_history(m, "AAAAA", 6)
    assert set(r) == {"phi"}
    dY, _ = two_stage_residuals(m.panel, 6)
    assert np.allclose(r["phi"], rh.ou_phi(dY.values[rh.T - rh.M:].astype(np.float64)), atol=1e-4)
