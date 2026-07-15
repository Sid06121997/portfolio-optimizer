# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""
End-to-end pipeline: load data -> optimise -> backtest -> report.

Usage
-----
    python run.py                       # synthetic data (default, offline)
    python run.py --source yfinance     # live market data (needs internet)
    python run.py --long-short          # allow shorting
    python run.py --rf 0.02             # 2% annual risk-free rate

Outputs: figures in reports/figures/, metric tables in reports/, and a console
summary.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from src import backtest as bt
from src import data as dta
from src import metrics as met
from src import optimizer as opt
from src import plots

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "reports", "figures")
REPORT_DIR = os.path.join(HERE, "reports")
DATA_DIR = os.path.join(HERE, "data")


def main() -> None:
    ap = argparse.ArgumentParser(description="Markowitz portfolio optimizer")
    ap.add_argument("--source", choices=["synthetic", "yfinance"],
                    default="synthetic")
    ap.add_argument("--long-short", action="store_true",
                    help="allow short positions (default: long-only)")
    ap.add_argument("--rf", type=float, default=0.0,
                    help="annual risk-free rate, e.g. 0.02")
    ap.add_argument("--lookback", type=int, default=252)
    ap.add_argument("--rebalance", type=int, default=21)
    ap.add_argument("--benchmark", default="SPY")
    args = ap.parse_args()

    long_only = not args.long_short
    os.makedirs(FIG_DIR, exist_ok=True)

    # ------------------------------------------------------------------ load
    print(f"Loading data (source={args.source}) ...")
    pdata = dta.load_prices(source=args.source, cache_dir=DATA_DIR)
    returns = pdata.returns
    print(f"  {returns.shape[0]} daily observations x {returns.shape[1]} assets, "
          f"{returns.index.min().date()} -> {returns.index.max().date()}")

    mean = opt.annualized_mean(returns)
    cov = opt.annualized_cov(returns)
    mean_s = opt.shrink_mean(mean, 0.8)
    cov_s = opt.shrink_covariance(cov, 0.5)

    # --------------------------------------------------------------- optimise
    print("Optimising portfolios (full-sample, ex-ante) ...")
    portfolios = {
        "Max-Sharpe (tangency)": opt.max_sharpe_portfolio(mean, cov, long_only, args.rf),
        "Max-Sharpe (shrinkage)": opt.max_sharpe_portfolio(mean_s, cov_s, long_only, args.rf),
        "Min-Variance": opt.min_variance_portfolio(mean, cov, long_only, args.rf),
        "Equal-Weight (1/N)": opt.equal_weight_portfolio(mean, cov, args.rf),
    }
    # rename shrinkage portfolio label for downstream tables/plots
    portfolios["Max-Sharpe (shrinkage)"].name = "Max-Sharpe (shrinkage)"
    portfolios["Max-Sharpe (shrinkage)"].weights.name = "Max-Sharpe (shrinkage)"

    ex_ante = pd.DataFrame({n: p.summary() for n, p in portfolios.items()}).T
    ex_ante = ex_ante.drop(columns=["name"])
    print("\nEx-ante (in-sample) portfolio statistics:")
    print(ex_ante.to_string(float_format=lambda x: f"{x:0.4f}"))

    # --------------------------------------------------------------- backtest
    print("\nRunning walk-forward backtest (out-of-sample) ...")
    strategies = {
        "Max-Sharpe (naive)": bt.max_sharpe_strategy(long_only, args.rf),
        "Max-Sharpe (shrinkage)": bt.max_sharpe_shrinkage_strategy(
            0.5, 0.8, long_only, args.rf),
        "Min-Variance": bt.min_variance_strategy(long_only),
        "Equal-Weight": bt.equal_weight_strategy(),
    }
    strat_returns = {}
    for name, strat in strategies.items():
        r, _ = bt.run_backtest(pdata.prices, strat, args.lookback,
                               args.rebalance, name=name)
        strat_returns[name] = r

    bench_idx = next(iter(strat_returns.values())).index
    strat_returns[f"{args.benchmark} (buy & hold)"] = bt.benchmark_returns(
        pdata.prices, args.benchmark, align_index=bench_idx)

    perf = met.summary_table(strat_returns, rf=args.rf)
    print("\nOut-of-sample backtest performance:")
    print(perf.to_string(float_format=lambda x: f"{x:0.4f}"))
    perf.to_csv(os.path.join(REPORT_DIR, "backtest_metrics.csv"))
    ex_ante.to_csv(os.path.join(REPORT_DIR, "ex_ante_portfolios.csv"))

    # ----------------------------------------------------------------- plots
    print("\nRendering figures ...")
    frontier_pf = {k: portfolios[k] for k in
                   ["Max-Sharpe (tangency)", "Min-Variance", "Equal-Weight (1/N)"]}
    plots.plot_efficient_frontier(mean, cov, frontier_pf, args.rf, long_only,
                                  os.path.join(FIG_DIR, "efficient_frontier.png"))
    plots.plot_weights(portfolios, os.path.join(FIG_DIR, "weights.png"))
    plots.plot_equity_curves(strat_returns,
                             os.path.join(FIG_DIR, "equity_curves.png"))
    plots.plot_drawdowns(strat_returns, os.path.join(FIG_DIR, "drawdowns.png"))
    plots.plot_correlation(returns, os.path.join(FIG_DIR, "correlation.png"))
    print(f"Done. Figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
