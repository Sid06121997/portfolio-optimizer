# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""Unit tests for performance/risk metrics against analytic expectations."""
import numpy as np
import pandas as pd

from src import metrics as met


def _series(vals):
    idx = pd.bdate_range("2020-01-01", periods=len(vals))
    return pd.Series(vals, index=idx)


def test_zero_returns_are_flat():
    r = _series(np.zeros(252))
    assert met.cagr(r) == 0.0
    assert met.annualized_volatility(r) == 0.0
    assert met.max_drawdown(r) == 0.0


def test_constant_positive_return_cagr():
    daily = 0.0004
    r = _series(np.full(252, daily))
    # (1+daily)^252 - 1 over exactly one year
    expected = (1 + daily) ** 252 - 1
    assert np.isclose(met.cagr(r), expected, rtol=1e-6)


def test_drawdown_is_non_positive():
    rng = np.random.default_rng(0)
    r = _series(rng.normal(0.0003, 0.01, 500))
    dd = met.drawdown_series(r)
    assert (dd <= 1e-12).all()
    assert met.max_drawdown(r) <= 0.0


def test_var_is_positive_for_risky_series():
    rng = np.random.default_rng(1)
    r = _series(rng.normal(0.0, 0.02, 1000))
    var = met.historical_var(r, 0.95)
    cvar = met.conditional_var(r, 0.95)
    assert var > 0
    # expected shortfall is at least as large as VaR
    assert cvar >= var - 1e-9


def test_sharpe_sign_matches_mean():
    up = _series(np.full(252, 0.001))
    down = _series(np.full(252, -0.001))
    assert met.sharpe_ratio(up) > 0
    assert met.sharpe_ratio(down) < 0
