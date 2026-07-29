# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""
Transaction-cost modelling for the walk-forward backtest.

A backtest that reports gross-of-cost Sharpe ratios overstates what a strategy
would actually earn: every rebalance means selling some assets and buying
others, and each trade pays the bid-ask spread plus any commission. Strategies
that re-optimise aggressively every period (like the naive max-Sharpe
tangency portfolio) tend to have high **turnover** -- they are far more exposed
to this drag than a low-turnover strategy like equal-weight, even if their
gross Sharpe ratios look similar.

This module adds:

* ``turnover`` -- the one-way fraction of portfolio value traded at a
  rebalance, i.e. half the L1 distance between consecutive weight vectors.
* ``turnover_history`` / ``annualized_turnover`` -- turnover across a full
  backtest's weight history.
* ``apply_transaction_costs`` -- converts gross returns into net-of-cost
  returns given a flat proportional cost (in basis points) per unit of
  turnover.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def turnover(w_old: pd.Series, w_new: pd.Series) -> float:
    """One-way turnover between two weight vectors.

    Defined as the total *bought* weight, ``sum(max(w_new - w_old, 0))``.
    Missing assets on either side are treated as a zero starting/ending
    weight. When both vectors sum to 1 (a rebalance between two fully-invested
    portfolios) buys equal sells and this is equivalent to the more familiar
    ``sum(|w_new - w_old|) / 2``. That equivalence breaks down for the very
    first "rebalance" from an all-cash starting position (``w_old`` sums to
    0): there buys are the whole portfolio and there is no sell side, so
    turnover there is correctly 1.0, not 0.5.
    """
    idx = w_old.index.union(w_new.index)
    a = w_old.reindex(idx).fillna(0.0)
    b = w_new.reindex(idx).fillna(0.0)
    return float((b - a).clip(lower=0.0).sum())


def turnover_history(weights_history: pd.DataFrame) -> pd.Series:
    """Per-rebalance turnover across a backtest's weight history.

    ``weights_history`` is indexed by rebalance date (rows) with asset
    weights as columns, as returned by ``backtest.run_backtest``. The first
    rebalance is measured against an all-cash starting position (turnover 1
    at inception, since the whole portfolio must be bought).
    """
    dates = weights_history.index
    tno = pd.Series(index=dates, dtype=float)
    prev = pd.Series(dtype=float)
    for d in dates:
        w = weights_history.loc[d]
        tno[d] = turnover(prev, w)
        prev = w
    return tno


def annualized_turnover(weights_history: pd.DataFrame,
                        rebalances_per_year: float = TRADING_DAYS / 21) -> float:
    """Average per-rebalance turnover, annualised by rebalance frequency."""
    tno = turnover_history(weights_history)
    if len(tno) <= 1:
        return float(tno.sum())
    # exclude the inception trade (turnover=1 by construction, not a recurring
    # rebalancing cost) when estimating the steady-state annual rate.
    steady_state = tno.iloc[1:]
    return float(steady_state.mean() * rebalances_per_year)


def apply_transaction_costs(returns: pd.Series, weights_history: pd.DataFrame,
                            cost_bps: float,
                            include_inception: bool = False) -> pd.Series:
    """Convert gross daily returns into net-of-cost daily returns.

    At each rebalance date, a one-time drag of ``turnover * cost_bps / 1e4``
    is subtracted from that day's return -- a simple but standard proportional
    transaction-cost model (covering bid-ask spread + commission as a single
    round-trip-equivalent rate per unit traded).

    ``include_inception`` controls whether the very first trade (going from
    all-cash to the initial portfolio) pays costs too; default ``False``
    treats fund inception as a one-off outside the recurring strategy cost.
    """
    tno = turnover_history(weights_history)
    if not include_inception and len(tno) > 0:
        tno = tno.copy()
        tno.iloc[0] = 0.0

    net = returns.copy()
    rate = cost_bps / 1e4
    for d, t in tno.items():
        if d in net.index and t > 0:
            net.loc[d] = net.loc[d] - t * rate
    return net


def cost_sensitivity(returns: pd.Series, weights_history: pd.DataFrame,
                     cost_levels_bps: list[float]) -> pd.Series:
    """Net-of-cost Sharpe ratio at each cost level in ``cost_levels_bps``."""
    from . import metrics as met  # local import to avoid a cycle at module load

    out = {}
    for bps in cost_levels_bps:
        net = apply_transaction_costs(returns, weights_history, bps)
        out[bps] = met.sharpe_ratio(net)
    return pd.Series(out, name="Sharpe")
