# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""
Walk-forward (out-of-sample) backtest engine.

The optimiser only ever sees a trailing estimation window; weights are then held
fixed over the next holding period before re-estimation. This avoids look-ahead
bias -- the single most common way portfolio backtests lie -- and is what makes
the reported Sharpe ratios credible rather than in-sample curve-fits.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import optimizer as opt

# A strategy maps (annualised mean, annualised cov) -> weight vector (pd.Series).
Strategy = Callable[[pd.Series, pd.DataFrame], pd.Series]


def max_sharpe_strategy(long_only: bool = True, rf: float = 0.0) -> Strategy:
    return lambda mean, cov: opt.max_sharpe_portfolio(
        mean, cov, long_only=long_only, rf=rf).weights


def min_variance_strategy(long_only: bool = True) -> Strategy:
    return lambda mean, cov: opt.min_variance_portfolio(
        mean, cov, long_only=long_only).weights


def equal_weight_strategy() -> Strategy:
    return lambda mean, cov: pd.Series(np.ones(len(mean)) / len(mean),
                                       index=mean.index)


def run_backtest(
    prices: pd.DataFrame,
    strategy: Strategy,
    lookback: int = 252,
    rebalance: int = 21,
    name: str = "strategy",
) -> tuple[pd.Series, pd.DataFrame]:
    """Run a walk-forward backtest.

    Parameters
    ----------
    prices : price panel (dates x assets)
    strategy : function producing weights from trailing moments
    lookback : trailing estimation window in trading days
    rebalance : holding period between re-estimations in trading days

    Returns
    -------
    (returns, weights_history)
        realised daily portfolio returns and the weight vector active at each
        rebalance date.
    """
    daily = prices.pct_change().dropna(how="all")
    dates = daily.index
    port_returns = pd.Series(index=dates, dtype=float)
    weight_log: dict[pd.Timestamp, pd.Series] = {}

    start = lookback
    t = start
    while t < len(dates):
        window = daily.iloc[t - lookback:t]
        mean = opt.annualized_mean(window)
        cov = opt.annualized_cov(window)
        weights = strategy(mean, cov)
        weight_log[dates[t]] = weights

        end = min(t + rebalance, len(dates))
        held = daily.iloc[t:end]
        # portfolio daily return = weighted sum of asset returns (buy & hold
        # within the period; weights reset at the next rebalance).
        port_returns.iloc[t:end] = held.values @ weights.reindex(daily.columns).values
        t = end

    port_returns = port_returns.dropna()
    port_returns.name = name
    weights_history = pd.DataFrame(weight_log).T
    return port_returns, weights_history


def benchmark_returns(prices: pd.DataFrame, ticker: str,
                      align_index: pd.Index | None = None,
                      name: str | None = None) -> pd.Series:
    """Daily returns for a single buy-and-hold benchmark asset."""
    r = prices[ticker].pct_change().dropna()
    if align_index is not None:
        r = r.reindex(align_index).dropna()
    r.name = name or f"{ticker} (buy & hold)"
    return r


def max_sharpe_shrinkage_strategy(delta_cov: float = 0.5, delta_mean: float = 0.8,
                                  long_only: bool = True, rf: float = 0.0) -> Strategy:
    """Max-Sharpe on shrunk moment estimates (controls estimation error)."""
    def strat(mean: pd.Series, cov: pd.DataFrame) -> pd.Series:
        m = opt.shrink_mean(mean, delta_mean)
        c = opt.shrink_covariance(cov, delta_cov)
        return opt.max_sharpe_portfolio(m, c, long_only=long_only, rf=rf).weights
    return strat
