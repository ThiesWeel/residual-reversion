"""Tests for narrative/poc_lib.py (written by Claude): its pieces reproduce your PoC code exactly.

Skipped when the PoC folder is not on this machine. Run: pytest narrative
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import poc_lib as pl

pytestmark = pytest.mark.skipif(not pl.POC.exists(), reason="PoC folder not on this machine")


@pytest.fixture(scope="module")
def one_portfolio():
    ticker, X = next(pl.ff_portfolio_series())
    return ticker, X


def test_vectorized_diagnostics_match_poc(one_portfolio):
    _, X = one_portfolio
    f = pl.ff_defs()
    starts, Wm = pl.windows_of(X.values, 126, 5)
    pick = np.random.default_rng(0).choice(len(starts), 200, replace=False)
    d = pl.diagnostics(Wm[pick])
    for i, w in enumerate(Wm[pick]):
        ref = f["compute_window_diagnostics"](w)
        assert np.isclose(d["phi_raw"][i], ref["phi_raw"]) and np.isclose(d["phi"][i], ref["phi_clipped"])
        assert np.isclose(d["label"][i], ref["rel_delta_mae"]) and np.isclose(d["trend_tstat"][i], ref["trend_tstat"])
        assert np.isclose(d["slope"][i], ref["trend_slope"]) and np.isclose(d["hit_rate"][i], ref["hit_rate"])


def test_rebuilt_windows_match_poc_file(one_portfolio):
    ticker, X = one_portfolio
    ref = pd.read_parquet(pl.WINDOWS / "ff_portfolio_windows.parquet", columns=["ticker", "window_start", "rel_delta_mae"],
                          filters=[("ticker", "==", ticker)])
    starts, Wm = pl.windows_of(X.values, 126, 5)
    d = pl.diagnostics(Wm)
    assert len(ref) == len(starts)
    assert (pd.to_datetime(ref.window_start).values == X.index[starts].values).all()
    assert np.allclose(ref.rel_delta_mae.values, d["label"])


def test_cnn_inputs_match_phase3dataset(one_portfolio):
    _, X = one_portfolio
    t = pl.train_defs()
    f = pl.ff_defs()
    _, Wm = pl.windows_of(X.values, 126, 5)
    Wm = Wm[:50]
    df = pd.DataFrame(np.stack([f["zscore_window"](w) for w in Wm]).astype(np.float32), columns=t["SERIES_COLS"])
    df["rel_delta_mae"] = 0.0
    ref = t["Phase3Dataset"](df).X.numpy()
    assert np.allclose(pl.cnn_inputs(Wm), ref, atol=1e-6)


def test_beyond_is_exact_on_a_noise_free_path():
    n, H, phi = 126, 21, 0.9
    k = np.arange(n + H) - (n - 1) / 2
    line = 0.3 + 0.002 * k
    x = 0.5 * phi ** np.maximum(np.arange(n + H) - (n - 1), 0)   # a deviation from the window end on
    w = line + x
    d = {"c": np.array([0.3]), "slope": np.array([0.002]), "zbar": np.array([0.0]), "phi": np.array([phi])}
    b = pl.beyond(w[None, n - 1:], d, n)
    assert b["label_rel_mae"][0] > 0.999 and b["d2b_skill"][0] > 0.999


def test_honest_label_uses_only_its_own_window():
    rng = np.random.default_rng(2)
    Wm = np.cumsum(rng.standard_normal((5, 126)), 1)
    a = pl.honest_label(Wm)
    Wm2 = np.hstack([Wm, rng.standard_normal((5, 30))])
    assert np.allclose(a, pl.honest_label(Wm2[:, :126]))
    assert np.isfinite(a).all()
