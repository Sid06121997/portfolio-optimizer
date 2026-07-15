# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""
Ex-post performance and risk metrics computed from a realised return series.

Everything takes a daily-return ``pd.Series`` and returns annualised, decision-
useful numbers: CAGR, volatility, Sharpe, Sortino, Calmar, max drawdown, and
historical Value-at-Risk / Conditional VaR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cumulative_return(returns: pd.Series) -> pd.Series:
    """Growth of $1 invested."""
    return (1 + returns).cumprod()


def cagr(returns: pd.Series) -> float:
    growth = (1 + returns).prod()
    years = len(returns) / TRADING_DAYS
    if years <= 0 or growth <= 0:
        return 0.0
    return growth ** (1 / years) - 1


def annualized_volatility(returns: pd.Series) -> float:
    return returns.std(ddof=1) * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    excess = returns - rf / TRADING_DAYS
    sd = excess.std(ddof=1)
    if sd == 0:
        return 0.0
    return excess.mean() / sd * np.sqrt(TRADING_DAYS)


def sortino_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    excess = returns - rf / TRADING_DAYS
    downside = excess[excess < 0]
    dd = downside.std(ddof=1)
    if dd == 0 or np.isnan(dd):
        return 0.0
    return excess.mean() / dd * np.sqrt(TRADING_DAYS)


def drawdown_series(returns: pd.Series) -> pd.Series:
    curve = cumulative_return(returns)
    peak = curve.cummax()
    return curve / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    return drawdown_series(returns).min()


def calmar_ratio(returns: pd.Series) -> float:
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return 0.0
    return cagr(returns) / mdd


def historical_var(returns: pd.Series, level: float = 0.95) -> float:
    """One-day historical Value-at-Risk (positive number = expected loss)."""
    return -np.percentile(returns, (1 - level) * 100)


def conditional_var(returns: pd.Series, level: float = 0.95) -> float:
    """Expected shortfall beyond the VaR threshold."""
    var = -historical_var(returns, level)
    tail = returns[returns <= var]
    if len(tail) == 0:
        return historical_var(returns, level)
    return -tail.mean()


def performance_summary(returns: pd.Series, rf: float = 0.0,
                        name: str = "portfolio") -> dict:
    """Full metric bundle for a return series."""
    return {
        "name": name,
        "CAGR": cagr(returns),
        "Volatility": annualized_volatility(returns),
        "Sharpe": sharpe_ratio(returns, rf),
        "Sortino": sortino_ratio(returns, rf),
        "Calmar": calmar_ratio(returns),
        "MaxDrawdown": max_drawdown(returns),
        "VaR95_1d": historical_var(returns, 0.95),
        "CVaR95_1d": conditional_var(returns, 0.95),
    }


def summary_table(returns_dict: dict[str, pd.Series], rf: float = 0.0) -> pd.DataFrame:
    """Combine several strategies' return series into one comparison table."""
    rows = [performance_summary(r, rf=rf, name=k) for k, r in returns_dict.items()]
    df = pd.DataFrame(rows).set_index("name")
    return df
