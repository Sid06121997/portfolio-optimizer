# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""Unit tests for the optimizer: constraints, ordering, and known-case sanity."""
import numpy as np
import pandas as pd
import pytest

from src import data as dta
from src import optimizer as opt


@pytest.fixture(scope="module")
def moments():
    pdata = dta.load_prices(source="synthetic")
    r = pdata.returns
    return opt.annualized_mean(r), opt.annualized_cov(r)


def test_simplex_projection_sums_to_one():
    v = np.array([0.4, -1.0, 2.5, 0.1, -0.3])
    w = opt.project_to_simplex(v)
    assert np.isclose(w.sum(), 1.0)
    assert (w >= -1e-12).all()


def test_weights_sum_to_one(moments):
    mean, cov = moments
    for pf in (
        opt.max_sharpe_portfolio(mean, cov, long_only=True),
        opt.min_variance_portfolio(mean, cov, long_only=True),
        opt.equal_weight_portfolio(mean, cov),
    ):
        assert np.isclose(pf.weights.sum(), 1.0, atol=1e-6)


def test_long_only_has_no_shorts(moments):
    mean, cov = moments
    pf = opt.max_sharpe_portfolio(mean, cov, long_only=True)
    assert (pf.weights >= -1e-8).all()


def test_min_variance_is_lowest_variance(moments):
    mean, cov = moments
    mv = opt.min_variance_portfolio(mean, cov, long_only=True)
    ew = opt.equal_weight_portfolio(mean, cov)
    ms = opt.max_sharpe_portfolio(mean, cov, long_only=True)
    # the min-variance portfolio should not have higher vol than the others
    assert mv.exp_vol <= ew.exp_vol + 1e-9
    assert mv.exp_vol <= ms.exp_vol + 1e-9


def test_max_sharpe_beats_equal_weight_in_sample(moments):
    mean, cov = moments
    ms = opt.max_sharpe_portfolio(mean, cov, long_only=True)
    ew = opt.equal_weight_portfolio(mean, cov)
    # in-sample (ex-ante) the tangency portfolio maximises Sharpe by construction
    assert ms.sharpe >= ew.sharpe - 1e-9


def test_closed_form_min_variance_matches_pgd(moments):
    _, cov = moments
    ls = opt._min_variance_ls(cov.values)          # closed form (allows shorts)
    lo = opt._min_variance_long_only(cov.values)   # projected gradient
    var_ls = ls @ cov.values @ ls
    var_lo = lo @ cov.values @ lo
    # long-only variance must be >= unconstrained variance (smaller feasible set)
    assert var_lo >= var_ls - 1e-8


def test_shrinkage_reduces_off_diagonal(moments):
    _, cov = moments
    shrunk = opt.shrink_covariance(cov, delta=0.5)
    off_orig = np.abs(cov.values - np.diag(np.diag(cov.values))).sum()
    off_shrunk = np.abs(shrunk.values - np.diag(np.diag(shrunk.values))).sum()
    assert off_shrunk < off_orig
    # diagonal (variances) preserved
    assert np.allclose(np.diag(cov.values), np.diag(shrunk.values))


def test_efficient_frontier_is_monotone(moments):
    mean, cov = moments
    vols, rets, _ = opt.efficient_frontier(mean, cov, n_points=25, long_only=True)
    # as we accept more risk along the frontier, return should not fall
    assert rets[-1] >= rets[0] - 1e-9
    assert vols[-1] >= vols[0] - 1e-9
