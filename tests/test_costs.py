# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""Unit tests for transaction-cost modelling and the no-trade band."""
import numpy as np
import pandas as pd

from src import backtest as bt
from src import costs as cst
from src import data as dta
from src import metrics as met
from src import optimizer as opt


def test_turnover_zero_for_identical_weights():
    w = pd.Series({"A": 0.6, "B": 0.4})
    assert cst.turnover(w, w) == 0.0


def test_turnover_full_rebalance():
    a = pd.Series({"A": 1.0, "B": 0.0})
    b = pd.Series({"A": 0.0, "B": 1.0})
    # selling 100% of A and buying 100% of B = one-way turnover of 1.0
    assert np.isclose(cst.turnover(a, b), 1.0)


def test_turnover_from_cash_is_full_weight():
    empty = pd.Series(dtype=float)
    w = pd.Series({"A": 0.5, "B": 0.5})
    assert np.isclose(cst.turnover(empty, w), 1.0)


def test_turnover_history_first_entry_is_inception():
    idx = pd.bdate_range("2020-01-01", periods=2)
    wh = pd.DataFrame({"A": [1.0, 0.5], "B": [0.0, 0.5]}, index=idx)
    tno = cst.turnover_history(wh)
    assert np.isclose(tno.iloc[0], 1.0)  # from all-cash
    assert np.isclose(tno.iloc[1], 0.5)  # 50% -> 50/50


def test_apply_transaction_costs_no_turnover_no_drag():
    idx = pd.bdate_range("2020-01-01", periods=5)
    returns = pd.Series(0.001, index=idx)
    weights_history = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=[idx[0]])
    net = cst.apply_transaction_costs(returns, weights_history, cost_bps=50,
                                      include_inception=False)
    # inception cost excluded and no further rebalances -> returns unchanged
    pd.testing.assert_series_equal(net, returns)


def test_apply_transaction_costs_reduces_return_on_rebalance():
    idx = pd.bdate_range("2020-01-01", periods=3)
    returns = pd.Series(0.01, index=idx)
    weights_history = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=[idx[0], idx[1]])
    net = cst.apply_transaction_costs(returns, weights_history, cost_bps=100,
                                      include_inception=False)
    # full rebalance (turnover=1) at idx[1] with 100bps cost -> 1% drag
    assert np.isclose(net.loc[idx[1]], 0.01 - 0.01)
    assert np.isclose(net.loc[idx[0]], 0.01)  # inception not charged
    assert np.isclose(net.loc[idx[2]], 0.01)  # untouched


def test_higher_cost_never_improves_net_sharpe():
    pdata = dta.load_prices(source="synthetic")
    strat = bt.max_sharpe_strategy(long_only=True)
    returns, weights = bt.run_backtest(pdata.prices, strat, lookback=252,
                                       rebalance=21)
    sens = cst.cost_sensitivity(returns, weights, [0, 25, 50, 100])
    assert (sens.diff().dropna() <= 1e-9).all()


def test_no_trade_band_reduces_turnover():
    pdata = dta.load_prices(source="synthetic")
    strat = bt.max_sharpe_shrinkage_strategy(0.5, 0.8, long_only=True)

    _, w_no_band = bt.run_backtest(pdata.prices, strat, lookback=252,
                                   rebalance=21, no_trade_band=None)
    _, w_band = bt.run_backtest(pdata.prices, strat, lookback=252,
                                rebalance=21, no_trade_band=0.05)

    to_no_band = cst.annualized_turnover(w_no_band)
    to_band = cst.annualized_turnover(w_band)
    assert to_band <= to_no_band + 1e-9


def test_no_trade_band_keeps_valid_weights():
    pdata = dta.load_prices(source="synthetic")
    strat = bt.max_sharpe_strategy(long_only=True)
    _, w = bt.run_backtest(pdata.prices, strat, lookback=252, rebalance=21,
                           no_trade_band=0.05)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6)
    assert (w.values >= -1e-8).all()
