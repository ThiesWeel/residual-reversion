"""The reversal portfolio and the monthly reversal-strength labels."""
import numpy as np
import pandas as pd


def test_reversal_weights_costs_and_holding():
    from residual_reversion.reversal import backtest, group_deviation, target_weights
    D = group_deviation(np.array([3.0, 1.0, 5.0, 7.0]), np.array([0, 0, 1, 1]), np.ones(4, bool))
    assert np.allclose(D, [1, -1, -1, 1])
    w = target_weights(D, np.array([0, 0, 1, 1]), 0.0)
    assert np.allclose(w, [-0.5, 0.5, 0.5, -0.5])                     # 1 dollar long, 1 short in all
    T = 12
    R = np.zeros((T, 2))
    R[:5, 0] = 0.01                                                  # stock 0 is the 5-day winner
    R[5:, 0], R[5:, 1] = -0.02, 0.01
    bt = backtest(R, R, np.ones((T, 2), bool), np.zeros((T, 2), int), pd.bdate_range("2020-01-01", periods=T),
                  w=5, hold=3, cost_bp=10.0)
    assert np.isclose(bt.turnover.iloc[0], 2.0) and np.isclose(bt.gross.iloc[0], 0.03)
    assert np.isclose(bt.net.iloc[0], 0.03 - 2.0 * 10e-4)
    assert (bt.turnover.iloc[1:3] == 0).all()                        # held three days


def test_reversal_label_sign_and_nesting():
    from residual_reversion.labels import monthly_group_labels, monthly_stock_labels, stock_reversal_terms
    rng = np.random.default_rng(5)
    T, N = 120, 40
    dates = pd.bdate_range("2020-01-01", periods=T)
    e = rng.standard_normal((T, N))
    rev = e.copy()
    rev[1:] -= 0.5 * e[:-1]                       # yesterday's move partly undone: reversal
    E = np.ones((T, N), bool)
    one = np.zeros((T, N), int)
    for R, sign in ((rev, 1), (e, 0)):
        terms = stock_reversal_terms(R, E, one, h=1)
        mkt = monthly_group_labels(terms, one, dates)
        stk = monthly_stock_labels(terms, dates, range(N))
        if sign:
            assert (mkt.label > 0.2).all()
        else:
            assert abs(mkt.label.mean()) < 0.1
        avg = stk.groupby("month").label.mean().values
        assert np.allclose(avg, mkt.label.values, atol=0.02)   # market label = average stock label
