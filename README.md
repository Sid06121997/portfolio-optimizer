# 📈 Portfolio Optimizer — Markowitz Mean-Variance & the Estimation-Error Problem

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![NumPy](https://img.shields.io/badge/Built%20with-NumPy%20%7C%20pandas%20%7C%20matplotlib-orange)
![Tests](https://img.shields.io/badge/tests-22%20passing-brightgreen)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)

A from-scratch implementation of **modern portfolio theory** — efficient frontier,
minimum-variance and maximum-Sharpe (tangency) portfolios — plus an honest,
**walk-forward out-of-sample backtest** that reproduces one of the most important
results in quantitative finance: *naive mean-variance optimization overfits, and
disciplined estimation (shrinkage) is what actually makes it work.*

A second finding sits on top of that one: **a backtest that ignores trading costs
overstates every optimizer's edge, and it overstates the aggressive ones the
most.** The naive and shrinkage max-Sharpe strategies re-optimize into very
different portfolios every month; that turnover is expensive. This project
measures it, prices it, and tries (with mixed, honestly-reported success) to
control it with a turnover-penalized optimizer built from scratch.

The Markowitz optimizer is written **from first principles in NumPy** (closed-form
solutions for the long/short case, projected-gradient descent on the probability
simplex for the long-only case) — no black-box QP solver — to demonstrate the
underlying math rather than hide it behind a library call.

<p align="center">
  <img src="reports/figures/efficient_frontier.png" width="70%">
</p>

---

## 🎯 What this project demonstrates

| Skill | Where |
|---|---|
| Financial modeling & risk theory | Efficient frontier, tangency portfolio, capital market line |
| Optimization from scratch | Closed-form MVO + projected-gradient descent onto the simplex |
| Statistical rigor / avoiding overfitting | Walk-forward backtest, covariance & mean **shrinkage** |
| Realistic execution modeling | Turnover accounting, transaction-cost drag, a turnover-penalized optimizer |
| Clean, tested, reproducible code | Modular `src/`, 22 unit tests, deterministic synthetic data |
| Data visualization | Efficient frontier, equity curves, drawdowns, correlation heatmap |
| Communication | This README + a narrative Jupyter notebook |

---

## 🔑 Headline result (out-of-sample walk-forward backtest)

Estimate weights on a trailing 12-month window, hold for one month, rebalance,
repeat — with **no look-ahead bias**.

| Strategy | CAGR | Volatility | **Sharpe** | Max Drawdown |
|---|---:|---:|---:|---:|
| Max-Sharpe — *naive* | 2.2% | 15.2% | **0.22** | −31.1% |
| Max-Sharpe — *with shrinkage* | 5.9% | 16.5% | **0.43** | −27.5% |
| Minimum-Variance | 0.0% | 6.2% | 0.04 | −18.3% |
| Equal-Weight (1/N) | 5.6% | 10.3% | 0.58 | −22.5% |
| SPY (buy & hold) | 9.8% | 14.7% | 0.71 | −22.8% |

**The story:** the *naive* max-Sharpe portfolio chases noise in the estimated
expected returns and is beaten out-of-sample by a trivial 1/N portfolio — the
classic finding of DeMiguel, Garlappi & Uppal (2009). Adding **covariance
shrinkage** (toward a diagonal target) and **mean shrinkage** (toward the
cross-sectional average) roughly **doubles** the naive optimizer's Sharpe
(0.22 → 0.43) and cuts its drawdown — but even the shrinkage version doesn't
beat 1/N out-of-sample. In portfolio optimization, *how you estimate the inputs
matters more than how you solve the optimization.*

<p align="center">
  <img src="reports/figures/equity_curves.png" width="80%">
</p>

> ⚠️ **On the data:** the default run uses a **reproducible synthetic** price panel
> for 10 asset-class ETF proxies, calibrated to realistic long-run returns,
> volatilities and correlations. This keeps the repo fully offline, deterministic,
> and CI-friendly, so every chart above regenerates identically on any machine.
> Run with `--source yfinance` to pull **live market data** instead — the code path
> is identical. The numbers above are therefore an illustration of the *method*,
> not a live track record.

---

## 💸 Second act: transaction costs turn a bad idea worse

Every table above is **gross of trading costs** — which flatters exactly the
strategies that trade the most. The walk-forward backtest re-optimizes monthly,
and the max-Sharpe strategies jump between very different corner portfolios
each time, while equal-weight, by construction, never trades at all.

| Strategy | Annual turnover | Gross Sharpe | Net Sharpe (10bps) | Lost to friction |
|---|---:|---:|---:|---:|
| Max-Sharpe — *naive* | **532%/yr** | 0.22 | 0.19 | 0.035 |
| Max-Sharpe — *shrinkage* | 459%/yr | 0.43 | 0.40 | 0.028 |
| Max-Sharpe — *shrinkage, turnover-aware* | 181%/yr | 0.17 | 0.16 | 0.012 |
| Minimum-Variance | 41%/yr | 0.04 | 0.03 | 0.007 |
| Equal-Weight (1/N) | 0%/yr | 0.58 | 0.58 | 0.000 |

<p align="center">
  <img src="reports/figures/turnover.png" width="70%">
</p>

At a realistic **10bps** round-trip cost per unit traded, none of this changes
the ranking — the gaps are already too wide. But the *sensitivity* to cost
assumptions is exactly proportional to turnover: push costs to a stressed
50-75bps (illiquid sleeves, wide spreads, a bad execution day) and the naive
strategy's Sharpe goes **negative** long before shrinkage's does.

<p align="center">
  <img src="reports/figures/cost_sensitivity.png" width="80%">
</p>

**The turnover-aware optimizer — an honest, mixed result.** `src/optimizer.py`
implements a max-Sharpe solver with an **L1 penalty on trading away from the
currently held weights**, solved by the same from-scratch projected-gradient
method as the rest of the project (`max_sharpe_turnover_aware_portfolio`). At
the default penalty it cuts annual turnover by **61%** (459% → 181%) — but it
also gives up more gross Sharpe than the turnover it saves is worth at normal
cost levels (0.43 → 0.17). It only earns its keep at stress-level costs: in
this backtest the crossover — where its lower turnover finally wins out
net-of-cost — falls somewhere in the **150-200bps** range (see
`reports/cost_sensitivity.csv` for the full sweep; treat the exact crossover
as approximate, for the path-dependency reason below, not a precise number).
Two things are worth being explicit about, because they're more interesting
than a clean win:

1. **A naive no-trade band (skip a rebalance if the target is close to the
   current weights) does almost nothing here** — see `no_trade_band` in
   `src/backtest.py`. It's a standard technique, but this strategy's monthly
   re-optimizations are large corner-to-corner jumps, not small drifts, so a
   band wide enough to matter would also block genuinely good trades.
2. **The turnover penalty creates path dependency.** Whether a given month
   trades depends on a threshold comparison against that month's noisy
   Sharpe estimate; an early no-trade decision can lock the portfolio into a
   stale allocation for months, and the mapping from the penalty strength to
   backtest performance is consequently *not smooth* — neighboring penalty
   values can produce noticeably different outcomes. This is measured and
   tested (`tests/test_costs.py`), not swept under the rug.

The honest takeaway: **turnover control is a hedge against a cost regime you
don't expect, not a free lunch under the costs you'd normally pay** — and a
per-period penalty is a blunter tool for managing that than it first appears.

---

## 🧮 Methodology

**Optimization (`src/optimizer.py`)**
- **Long/short** portfolios: closed-form solutions via the inverse covariance
  matrix — minimum-variance `w ∝ Σ⁻¹1`, tangency `w ∝ Σ⁻¹(μ − r_f)`, and the full
  frontier from the two-fund `A, B, C` constants.
- **Long-only** portfolios (no shorting): projected gradient descent with an
  `O(n log n)` Euclidean projection onto the probability simplex; the frontier is
  traced by sweeping a risk-aversion parameter, and max-Sharpe by gradient ascent
  on the Sharpe ratio directly.
- **Shrinkage estimators**: Ledoit-Wolf-style covariance shrinkage and
  James-Stein-style mean shrinkage to control estimation error.
- **Turnover-aware max-Sharpe**: the same projected-gradient ascent with an
  added L1 penalty on trading away from the currently held portfolio, so the
  optimizer trades estimated Sharpe against turnover directly rather than
  gating trades after the fact.

**Backtest (`src/backtest.py`)** — walk-forward, out-of-sample, with configurable
lookback and rebalancing frequency; optional no-trade band.

**Transaction costs (`src/costs.py`)** — turnover accounting (with a correct
treatment of the all-cash inception trade), a proportional cost-per-turnover
model, and a cost-sensitivity sweep.

**Risk metrics (`src/metrics.py`)** — CAGR, annualized vol, Sharpe, Sortino,
Calmar, max drawdown, and historical VaR / CVaR.

---

## 🚀 Quickstart

```bash
git clone https://github.com/<your-username>/portfolio-optimizer.git
cd portfolio-optimizer
pip install -r requirements.txt

# Run the full pipeline on the reproducible synthetic dataset (offline):
python run.py

# ...or on live market data:
python run.py --source yfinance

# Allow short positions, set a 2% risk-free rate:
python run.py --long-short --rf 0.02

# Change the headline transaction-cost assumption or the turnover penalty:
python run.py --cost-bps 25 --turnover-lambda 0.1
```

This prints the ex-ante and out-of-sample tables, writes metric CSVs to
`reports/` (including `transaction_costs.csv` and `cost_sensitivity.csv`), and
regenerates every figure in `reports/figures/`.

Run the tests:

```bash
pytest -q
```

Or explore the narrative notebook: [`notebooks/portfolio_analysis.ipynb`](notebooks/portfolio_analysis.ipynb).

---

## 📊 More visuals

| Optimal allocations | Drawdowns | Correlation |
|---|---|---|
| ![weights](reports/figures/weights.png) | ![drawdowns](reports/figures/drawdowns.png) | ![corr](reports/figures/correlation.png) |

---

## 🗂 Project structure

```
portfolio-optimizer/
├── run.py                     # end-to-end CLI: load → optimise → backtest → report
├── src/
│   ├── data.py                # synthetic generator + optional yfinance loader
│   ├── optimizer.py           # Markowitz MVO from scratch + shrinkage + turnover-aware solver
│   ├── metrics.py             # Sharpe, Sortino, drawdown, VaR/CVaR, ...
│   ├── backtest.py            # walk-forward out-of-sample engine + no-trade band
│   ├── costs.py                # turnover accounting + transaction-cost model
│   └── plots.py                # matplotlib figures
├── tests/                     # 22 unit tests (pytest)
├── notebooks/
│   └── portfolio_analysis.ipynb
├── reports/                   # generated metrics + figures
├── requirements.txt
└── README.md
```

---

## 🔭 Possible extensions
- Black-Litterman views, risk-parity and hierarchical-risk-parity allocations
- A hard turnover *constraint* per rebalance (not just a penalty) — likely more
  robust than the L1 penalty's path-dependent, threshold-driven behavior
- Factor-model covariance estimation; rolling regime detection
- A small Streamlit dashboard over the same `src/` API

---

## 📄 License & provenance
Licensed under **Apache-2.0** — see [LICENSE](LICENSE). You're welcome to
learn from and build on this, but the license requires keeping the copyright
notice and stating your changes. Every source file carries a unique origin
fingerprint (`PFOPT-SID-00B3A52CD9B34AD1`) so copies are detectable — see
[WATERMARK.md](WATERMARK.md).

*Built as a portfolio project to demonstrate quantitative finance + data-science
engineering: the math, the honest evaluation, and clean reproducible code.*

---

## 🤖 Self-updating (GitHub Actions)

This repo refreshes itself **every weekday** via a scheduled GitHub Actions
workflow (`.github/workflows/daily-report.yml`): it pulls the latest market
data, recomputes the optimal portfolio, and commits an updated
[`reports/daily/latest.md`](reports/daily/latest.md) plus a growing
[`history.csv`](reports/daily/history.csv) track record — no manual pushing, and
it runs even when my laptop is off. See [`AUTOMATION.md`](AUTOMATION.md) for the
2-minute setup.
