# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""
Mean-variance (Markowitz) portfolio optimization, implemented from first
principles in NumPy -- no black-box QP solver.

Two constraint regimes are supported:

* **Long/short** (weights sum to 1, shorting allowed). The min-variance,
  tangency (max-Sharpe) portfolios and the whole efficient frontier have
  closed-form solutions via the inverse covariance matrix.

* **Long-only** (weights sum to 1, no shorting). We solve the constrained
  problem with projected gradient methods onto the probability simplex.

All public functions are label-aware: pass a ``pd.Series`` of expected returns
and a ``pd.DataFrame`` covariance, get ``pd.Series`` weights back.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# Moment estimation
# --------------------------------------------------------------------------- #
def annualized_mean(daily_returns: pd.DataFrame) -> pd.Series:
    """Annualised expected return per asset."""
    return daily_returns.mean() * TRADING_DAYS


def annualized_cov(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised sample covariance matrix."""
    return daily_returns.cov() * TRADING_DAYS


# --------------------------------------------------------------------------- #
# Portfolio statistics
# --------------------------------------------------------------------------- #
def portfolio_return(weights: np.ndarray, mean: np.ndarray) -> float:
    return float(weights @ mean)


def portfolio_vol(weights: np.ndarray, cov: np.ndarray) -> float:
    return float(np.sqrt(weights @ cov @ weights))


def sharpe_ratio(weights: np.ndarray, mean: np.ndarray, cov: np.ndarray,
                 rf: float = 0.0) -> float:
    vol = portfolio_vol(weights, cov)
    if vol == 0:
        return 0.0
    return (portfolio_return(weights, mean) - rf) / vol


@dataclass
class Portfolio:
    """A named portfolio with its ex-ante statistics."""

    name: str
    weights: pd.Series
    exp_return: float
    exp_vol: float
    sharpe: float

    def summary(self) -> dict:
        return {
            "name": self.name,
            "exp_return": self.exp_return,
            "exp_vol": self.exp_vol,
            "sharpe": self.sharpe,
        }


# --------------------------------------------------------------------------- #
# Simplex projection (for long-only optimisation)
# --------------------------------------------------------------------------- #
def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of ``v`` onto {w : w >= 0, sum(w) = 1}.

    Reference: Wang & Carreira-Perpinan (2013), a standard O(n log n) algorithm.
    """
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    return np.maximum(v - theta, 0.0)


# --------------------------------------------------------------------------- #
# Long/short closed-form solutions
# --------------------------------------------------------------------------- #
def _inv(cov: np.ndarray) -> np.ndarray:
    # Ridge-regularise slightly for numerical stability on near-singular cov.
    return np.linalg.inv(cov + np.eye(len(cov)) * 1e-10)


def _min_variance_ls(cov: np.ndarray) -> np.ndarray:
    inv = _inv(cov)
    ones = np.ones(len(cov))
    w = inv @ ones
    return w / (ones @ w)


def _tangency_ls(mean: np.ndarray, cov: np.ndarray, rf: float) -> np.ndarray:
    inv = _inv(cov)
    excess = mean - rf
    w = inv @ excess
    return w / np.sum(w)


# --------------------------------------------------------------------------- #
# Long-only projected-gradient solvers
# --------------------------------------------------------------------------- #
def _pgd(grad_fn, n: int, iters: int, lr: float, scale: float,
         tol: float = 1e-9) -> np.ndarray:
    """Projected gradient descent onto the simplex with early stopping."""
    w = np.ones(n) / n
    step = lr / scale
    for _ in range(iters):
        w_new = project_to_simplex(w - step * grad_fn(w))
        if np.abs(w_new - w).sum() < tol:
            w = w_new
            break
        w = w_new
    return w


def _min_variance_long_only(cov: np.ndarray, iters: int = 3000,
                            lr: float = 0.02) -> np.ndarray:
    n = len(cov)
    scale = np.trace(cov) / n + 1e-12
    return _pgd(lambda w: 2 * cov @ w, n, iters, lr, scale)


def _mean_variance_long_only(mean: np.ndarray, cov: np.ndarray, gamma: float,
                             iters: int = 1500, lr: float = 0.05) -> np.ndarray:
    """Minimise  w'Sigma w - gamma * mu'w  over the simplex."""
    n = len(cov)
    scale = np.trace(cov) / n + 1e-12
    return _pgd(lambda w: 2 * cov @ w - gamma * mean, n, iters, lr, scale,
                tol=1e-8)


def _max_sharpe_long_only(mean: np.ndarray, cov: np.ndarray, rf: float,
                          iters: int = 1500, lr: float = 0.05,
                          restarts: int = 4, seed: int = 0) -> np.ndarray:
    """Maximise the Sharpe ratio over the simplex via projected gradient ascent."""
    n = len(cov)
    excess = mean - rf
    scale = np.trace(cov) / n + 1e-12
    step = lr / scale
    rng = np.random.default_rng(seed)

    def ascent_dir(w):
        cw = cov @ w
        vol = np.sqrt(w @ cw) + 1e-12
        num = excess @ w
        return excess / vol - num * cw / vol ** 3

    best_w, best_s = None, -np.inf
    starts = [np.ones(n) / n] + [rng.dirichlet(np.ones(n)) for _ in range(restarts)]
    for w0 in starts:
        w = w0.copy()
        for _ in range(iters):
            w_new = project_to_simplex(w + step * ascent_dir(w))
            if np.abs(w_new - w).sum() < 1e-8:
                w = w_new
                break
            w = w_new
        s = sharpe_ratio(w, mean, cov, rf)
        if s > best_s:
            best_s, best_w = s, w
    return best_w


def _max_sharpe_long_only_turnover_penalized(
    mean: np.ndarray, cov: np.ndarray, rf: float, w_prev: np.ndarray,
    lam: float, iters: int = 1500, lr: float = 0.05,
) -> np.ndarray:
    """Maximise ``Sharpe(w) - lam * ||w - w_prev||_1`` over the simplex.

    Same projected-gradient-ascent machinery as ``_max_sharpe_long_only``, with
    an added L1 penalty on the change in weights relative to the currently
    held portfolio ``w_prev``. The penalty makes the optimiser trade off
    in-sample Sharpe against turnover directly, rather than chasing every
    period's noisy re-estimate to a brand-new corner of the simplex -- the
    root cause of the aggressive turnover of the un-penalised strategy (see
    ``costs.py``). ``lam=0`` recovers the un-penalised optimum exactly.

    Candidate starting points are deliberately **deterministic** (``w_prev``,
    the un-penalised optimum, and equal-weight) rather than random restarts.
    An early version used several random-Dirichlet restarts, like the plain
    max-Sharpe solver does; near the L1 kink the penalised objective has
    multiple comparably-good local optima (roughly: "stay put" vs. "trade to
    the new target"), and which restart happened to win the tie-break was
    sensitive to floating-point noise at the 1e-14 level -- amplified over a
    multi-period backtest into Sharpe-ratio swings of >50%. Deterministic
    starts fix the ambiguous tie-break to "whichever of these two sensible
    candidates is actually better," which is reproducible.
    """
    n = len(cov)
    excess = mean - rf
    scale = np.trace(cov) / n + 1e-12
    step = lr / scale

    def objective(w):
        return sharpe_ratio(w, mean, cov, rf) - lam * np.abs(w - w_prev).sum()

    def ascent_dir(w):
        cw = cov @ w
        vol = np.sqrt(w @ cw) + 1e-12
        num = excess @ w
        sharpe_grad = excess / vol - num * cw / vol ** 3
        # subgradient of -lam*||w - w_prev||_1 w.r.t. w
        turnover_grad = -lam * np.sign(w - w_prev)
        return sharpe_grad + turnover_grad

    unpenalized_target = _max_sharpe_long_only(mean, cov, rf)
    starts = [w_prev.copy(), unpenalized_target.copy(), np.ones(n) / n]

    best_w, best_obj = w_prev.copy(), objective(w_prev)
    for w0 in starts:
        w = w0.copy()
        for _ in range(iters):
            w_new = project_to_simplex(w + step * ascent_dir(w))
            if np.abs(w_new - w).sum() < 1e-8:
                w = w_new
                break
            w = w_new
        obj = objective(w)
        if obj > best_obj:
            best_obj, best_w = obj, w
    return best_w


def max_sharpe_turnover_aware_portfolio(
    mean: pd.Series, cov: pd.DataFrame, w_prev: pd.Series, lam: float,
    rf: float = 0.0,
) -> Portfolio:
    """Long-only max-Sharpe portfolio, penalised for trading away from
    ``w_prev``. See ``_max_sharpe_long_only_turnover_penalized``."""
    m, c = mean.values, cov.values
    wp = w_prev.reindex(mean.index).fillna(0.0).values
    w = _max_sharpe_long_only_turnover_penalized(m, c, rf, wp, lam)
    return _wrap("Max-Sharpe (turnover-aware)", w, mean, cov, rf)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def min_variance_portfolio(mean: pd.Series, cov: pd.DataFrame,
                           long_only: bool = True, rf: float = 0.0) -> Portfolio:
    c = cov.values
    w = _min_variance_long_only(c) if long_only else _min_variance_ls(c)
    return _wrap("Min-Variance", w, mean, cov, rf)


def max_sharpe_portfolio(mean: pd.Series, cov: pd.DataFrame,
                         long_only: bool = True, rf: float = 0.0) -> Portfolio:
    m, c = mean.values, cov.values
    if not long_only:
        w = _tangency_ls(m, c, rf)
    else:
        w = _max_sharpe_long_only(m, c, rf)
    return _wrap("Max-Sharpe (tangency)", w, mean, cov, rf)


def equal_weight_portfolio(mean: pd.Series, cov: pd.DataFrame,
                           rf: float = 0.0) -> Portfolio:
    n = len(mean)
    w = np.ones(n) / n
    return _wrap("Equal-Weight (1/N)", w, mean, cov, rf)


def efficient_frontier(mean: pd.Series, cov: pd.DataFrame, n_points: int = 40,
                       long_only: bool = True, rf: float = 0.0):
    """Return arrays (vols, rets, weights) tracing the efficient frontier."""
    m, c = mean.values, cov.values
    vols, rets, weights = [], [], []

    if long_only:
        for gamma in np.linspace(0, 12, n_points):
            w = _mean_variance_long_only(m, c, gamma)
            vols.append(portfolio_vol(w, c))
            rets.append(portfolio_return(w, m))
            weights.append(w)
    else:
        inv = _inv(c)
        ones = np.ones(len(c))
        A = ones @ inv @ ones
        B = ones @ inv @ m
        C = m @ inv @ m
        for mu_t in np.linspace(m.min(), m.max(), n_points):
            lam = (C - B * mu_t) / (A * C - B ** 2)
            gam = (A * mu_t - B) / (A * C - B ** 2)
            w = inv @ (lam * ones + gam * m)
            vols.append(portfolio_vol(w, c))
            rets.append(mu_t)
            weights.append(w)

    return np.array(vols), np.array(rets), np.array(weights)


def random_portfolios(mean: pd.Series, cov: pd.DataFrame, n: int = 5000,
                      rf: float = 0.0, seed: int = 7):
    """Monte-Carlo cloud of long-only random portfolios for visualisation."""
    rng = np.random.default_rng(seed)
    m, c = mean.values, cov.values
    k = len(m)
    W = rng.dirichlet(np.ones(k), size=n)
    rets = W @ m
    vols = np.sqrt(np.einsum("ij,jk,ik->i", W, c, W))
    sharpes = np.divide(rets - rf, vols, out=np.zeros_like(rets), where=vols > 0)
    return vols, rets, sharpes


def _wrap(name: str, w: np.ndarray, mean: pd.Series, cov: pd.DataFrame,
          rf: float) -> Portfolio:
    m, c = mean.values, cov.values
    weights = pd.Series(w, index=mean.index, name=name)
    return Portfolio(
        name=name,
        weights=weights,
        exp_return=portfolio_return(w, m),
        exp_vol=portfolio_vol(w, c),
        sharpe=sharpe_ratio(w, m, c, rf),
    )


# --------------------------------------------------------------------------- #
# Estimation-error control: shrinkage estimators
# --------------------------------------------------------------------------- #
def shrink_covariance(cov: pd.DataFrame, delta: float = 0.5) -> pd.DataFrame:
    """Ledoit-Wolf-style covariance shrinkage toward a diagonal target.

    ``delta`` in [0, 1] blends the noisy sample covariance with its diagonal
    (variances only). Shrinkage pulls the tiny, over-fit eigenvalues that wreck
    mean-variance optimisation back toward something stable.
    """
    c = cov.values
    target = np.diag(np.diag(c))
    shrunk = (1 - delta) * c + delta * target
    return pd.DataFrame(shrunk, index=cov.index, columns=cov.columns)


def shrink_mean(mean: pd.Series, delta: float = 0.5) -> pd.Series:
    """Shrink expected returns toward the cross-sectional grand mean.

    Sample means are the least reliable moment in finance; James-Stein-style
    shrinkage toward the average return sharply reduces out-of-sample error.
    """
    grand = mean.mean()
    return (1 - delta) * mean + delta * grand
