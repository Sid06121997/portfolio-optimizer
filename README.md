# 📈 Portfolio Optimizer — Markowitz Mean-Variance & the Estimation-Error Problem

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![NumPy](https://img.shields.io/badge/Built%20with-NumPy%20%7C%20pandas%20%7C%20matplotlib-orange)
![Tests](https://img.shields.io/badge/tests-13%20passing-brightgreen)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)

A from-scratch implementation of **modern portfolio theory** — efficient frontier,
minimum-variance and maximum-Sharpe (tangency) portfolios — plus an honest,
**walk-forward out-of-sample backtest** that reproduces one of the most important
results in quantitative finance: *naive mean-variance optimization overfits, and
disciplined estimation (shrinkage) is what actually makes it work.*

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
| Clean, tested, reproducible code | Modular `src/`, 13 unit tests, deterministic synthetic data |
| Data visualization | Efficient frontier, equity curves, drawdowns, correlation heatmap |
| Communication | This README + a narrative Jupyter notebook |

---

## 🔑 Headline result (out-of-sample walk-forward backtest)

Estimate weights on a trailing 12-month window, hold for one month, rebalance,
repeat — with **no look-ahead bias**.

| Strategy | CAGR | Volatility | **Sharpe** | Max Drawdown |
|---|---:|---:|---:|---:|
| Max-Sharpe — *naive* | 2.2% | 15.2% | **0.22** | −31.1% |
| Max-Sharpe — *with shrinkage* | 6.4% | 16.5% | **0.46** | −27.5% |
| Minimum-Variance | 0.0% | 6.2% | 0.04 | −18.3% |
| Equal-Weight (1/N) | 5.6% | 10.3% | 0.58 | −22.5% |
| SPY (buy & hold) | 9.8% | 14.7% | 0.71 | −22.8% |

**The story:** the *naive* max-Sharpe portfolio chases noise in the estimated
expected returns and is beaten out-of-sample by a trivial 1/N portfolio — the
classic finding of DeMiguel, Garlappi & Uppal (2009). Adding **covariance
shrinkage** (toward a diagonal target) and **mean shrinkage** (toward the
cross-sectional average) more than **doubles** the naive optimizer's Sharpe
(0.22 → 0.46) and cuts its drawdown. In portfolio optimization, *how you estimate
the inputs matters more than how you solve the optimization.*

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

**Backtest (`src/backtest.py`)** — walk-forward, out-of-sample, with configurable
lookback and rebalancing frequency.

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
```

This prints the ex-ante and out-of-sample tables, writes metric CSVs to
`reports/`, and regenerates every figure in `reports/figures/`.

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
│   ├── optimizer.py           # Markowitz MVO from scratch + shrinkage estimators
│   ├── metrics.py             # Sharpe, Sortino, drawdown, VaR/CVaR, ...
│   ├── backtest.py            # walk-forward out-of-sample engine
│   └── plots.py               # matplotlib figures
├── tests/                     # 13 unit tests (pytest)
├── notebooks/
│   └── portfolio_analysis.ipynb
├── reports/                   # generated metrics + figures
├── requirements.txt
└── README.md
```

---

## 🔭 Possible extensions
- Black-Litterman views, risk-parity and hierarchical-risk-parity allocations
- Transaction costs and turnover constraints in the backtest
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
