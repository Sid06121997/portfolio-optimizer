# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""
Data loading for the portfolio optimizer.

Two sources are supported:

1. ``synthetic`` (default) -- a reproducible, realistically-calibrated panel of
   daily prices for 10 asset-class ETF proxies. It is generated from a known
   mean/covariance structure so the whole project runs offline, in CI, and
   produces identical results on every machine.

2. ``yfinance`` -- live daily adjusted-close prices pulled from Yahoo! Finance.
   Requires the optional ``yfinance`` dependency and an internet connection.

The synthetic generator is deliberately transparent: the "true" annualised
return, volatility and correlation assumptions are documented below, which also
lets the test-suite check that the estimator recovers sensible numbers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Universe definition
# --------------------------------------------------------------------------- #
# Ten liquid ETFs spanning the major asset classes. The synthetic parameters
# below are hand-calibrated to be *plausible* long-run figures for each sleeve;
# they are assumptions, not forecasts.
UNIVERSE: dict[str, str] = {
    "SPY": "US large-cap equity",
    "QQQ": "US tech / growth equity",
    "IWM": "US small-cap equity",
    "EFA": "Developed intl equity",
    "EEM": "Emerging-market equity",
    "TLT": "Long US Treasuries",
    "LQD": "Investment-grade credit",
    "GLD": "Gold",
    "VNQ": "US REITs",
    "DBC": "Broad commodities",
}
TICKERS: list[str] = list(UNIVERSE.keys())

# Annualised expected return (mu) and volatility (sigma) assumptions.
_ANN_RETURN = np.array(
    [0.10, 0.14, 0.09, 0.07, 0.06, 0.03, 0.03, 0.05, 0.08, 0.04]
)
_ANN_VOL = np.array(
    [0.15, 0.20, 0.20, 0.16, 0.21, 0.13, 0.07, 0.15, 0.19, 0.17]
)

# Asset-class correlation matrix (symmetric). Equities co-move strongly,
# Treasuries are the classic diversifier (negative vs. equity), gold is
# near-uncorrelated, commodities sit in between.
_CORR = np.array(
    #    SPY   QQQ   IWM   EFA   EEM   TLT   LQD   GLD   VNQ   DBC
    [
        [1.00, 0.90, 0.82, 0.78, 0.70, -0.35, 0.10, 0.05, 0.70, 0.30],  # SPY
        [0.90, 1.00, 0.75, 0.72, 0.68, -0.32, 0.08, 0.05, 0.62, 0.25],  # QQQ
        [0.82, 0.75, 1.00, 0.70, 0.66, -0.30, 0.05, 0.02, 0.68, 0.32],  # IWM
        [0.78, 0.72, 0.70, 1.00, 0.75, -0.20, 0.12, 0.10, 0.60, 0.35],  # EFA
        [0.70, 0.68, 0.66, 0.75, 1.00, -0.15, 0.10, 0.18, 0.55, 0.40],  # EEM
        [-0.35, -0.32, -0.30, -0.20, -0.15, 1.00, 0.55, 0.25, -0.10, -0.10],  # TLT
        [0.10, 0.08, 0.05, 0.12, 0.10, 0.55, 1.00, 0.20, 0.25, 0.05],  # LQD
        [0.05, 0.05, 0.02, 0.10, 0.18, 0.25, 0.20, 1.00, 0.15, 0.35],  # GLD
        [0.70, 0.62, 0.68, 0.60, 0.55, -0.10, 0.25, 0.15, 1.00, 0.30],  # VNQ
        [0.30, 0.25, 0.32, 0.35, 0.40, -0.10, 0.05, 0.35, 0.30, 1.00],  # DBC
    ]
)

TRADING_DAYS = 252


@dataclass
class PriceData:
    """Container for a price panel and its metadata."""

    prices: pd.DataFrame           # index = dates, columns = tickers
    source: str
    universe: dict[str, str]

    @property
    def returns(self) -> pd.DataFrame:
        """Simple daily returns."""
        return self.prices.pct_change().dropna(how="all")

    @property
    def log_returns(self) -> pd.DataFrame:
        return np.log(self.prices / self.prices.shift(1)).dropna(how="all")


# --------------------------------------------------------------------------- #
# Synthetic generator
# --------------------------------------------------------------------------- #
def _nearest_psd(corr: np.ndarray) -> np.ndarray:
    """Clip negative eigenvalues so the correlation matrix is valid (PSD)."""
    vals, vecs = np.linalg.eigh(corr)
    vals = np.clip(vals, 1e-8, None)
    psd = vecs @ np.diag(vals) @ vecs.T
    # rescale back to unit diagonal
    d = np.sqrt(np.diag(psd))
    return psd / np.outer(d, d)


def generate_synthetic_prices(
    start: str = "2019-01-01",
    end: str = "2024-12-31",
    seed: int = 42,
    start_price: float = 100.0,
) -> pd.DataFrame:
    """Generate a reproducible daily price panel from the documented assumptions.

    Returns a DataFrame of prices indexed by business day.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n_days = len(dates)

    corr = _nearest_psd(_CORR)
    cov_annual = np.outer(_ANN_VOL, _ANN_VOL) * corr
    mu_daily = _ANN_RETURN / TRADING_DAYS
    cov_daily = cov_annual / TRADING_DAYS

    # Draw correlated daily returns from a multivariate normal.
    chol = np.linalg.cholesky(cov_daily)
    shocks = rng.standard_normal((n_days, len(TICKERS)))
    daily_returns = mu_daily + shocks @ chol.T

    prices = start_price * np.cumprod(1.0 + daily_returns, axis=0)
    return pd.DataFrame(prices, index=dates, columns=TICKERS)


# --------------------------------------------------------------------------- #
# Live loader (optional)
# --------------------------------------------------------------------------- #
def download_yfinance_prices(
    tickers: list[str],
    start: str = "2019-01-01",
    end: str = "2024-12-31",
) -> pd.DataFrame:
    """Download adjusted-close prices via yfinance (optional dependency)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "yfinance is required for live data. Install with "
            "`pip install yfinance`, or use --source synthetic."
        ) from exc

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    # yfinance returns a column MultiIndex; grab the Close (already adjusted).
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    prices = prices[tickers] if set(tickers).issubset(prices.columns) else prices
    return prices.dropna(how="all")


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def load_prices(
    source: str = "synthetic",
    tickers: list[str] | None = None,
    start: str = "2019-01-01",
    end: str = "2024-12-31",
    cache_dir: str | None = None,
) -> PriceData:
    """Load a price panel from ``synthetic`` or ``yfinance``.

    A CSV cache is written to ``cache_dir`` (if given) so repeated runs are fast
    and fully offline after the first live download.
    """
    tickers = tickers or TICKERS
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"prices_{source}.csv")
        if os.path.exists(cache_path):
            prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return PriceData(prices, source, UNIVERSE)

    if source == "synthetic":
        prices = generate_synthetic_prices(start=start, end=end)
    elif source == "yfinance":
        prices = download_yfinance_prices(tickers, start=start, end=end)
    else:
        raise ValueError(f"Unknown source: {source!r}. Use 'synthetic' or 'yfinance'.")

    if cache_path:
        prices.to_csv(cache_path)
    return PriceData(prices, source, {t: UNIVERSE.get(t, t) for t in prices.columns})


if __name__ == "__main__":
    pd_ = load_prices()
    print(f"Loaded {pd_.prices.shape[0]} days x {pd_.prices.shape[1]} assets "
          f"({pd_.source})")
    print(pd_.prices.tail())
