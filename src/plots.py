# Portfolio Optimizer  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): PFOPT-SID-00B3A52CD9B34AD1

"""Plotting helpers. All figures use the non-interactive Agg backend so the
project renders identically in scripts, notebooks, and CI."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import metrics as met  # noqa: E402
from . import optimizer as opt  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

BLUE, ORANGE, GREEN, RED, GREY = "#2563eb", "#f59e0b", "#16a34a", "#dc2626", "#6b7280"


def plot_efficient_frontier(mean, cov, portfolios: dict, rf: float,
                            long_only: bool, path: str) -> None:
    vols, rets, sharpes = opt.random_portfolios(mean, cov, n=6000, rf=rf)
    fvol, fret, _ = opt.efficient_frontier(mean, cov, n_points=60,
                                           long_only=long_only, rf=rf)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(vols, rets, c=sharpes, cmap="viridis", s=6, alpha=0.5)
    cbar = fig.colorbar(sc)
    cbar.set_label("Sharpe ratio")
    ax.plot(fvol, fret, color="black", lw=2, label="Efficient frontier")

    # Individual assets
    asset_vol = np.sqrt(np.diag(cov.values))
    ax.scatter(asset_vol, mean.values, marker="o", s=35, color=GREY,
               edgecolor="white", zorder=4)
    for i, t in enumerate(mean.index):
        ax.annotate(t, (asset_vol[i], mean.values[i]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points", color=GREY)

    markers = {"Max-Sharpe (tangency)": ("*", ORANGE, 320),
               "Min-Variance": ("D", GREEN, 90),
               "Equal-Weight (1/N)": ("s", RED, 80)}
    for name, p in portfolios.items():
        m, c, s = markers.get(name, ("P", BLUE, 90))
        ax.scatter(p.exp_vol, p.exp_return, marker=m, color=c, s=s,
                   edgecolor="black", zorder=5, label=name)

    # Capital market line through the tangency portfolio
    if "Max-Sharpe (tangency)" in portfolios:
        tp = portfolios["Max-Sharpe (tangency)"]
        x = np.linspace(0, max(vols.max(), tp.exp_vol) * 1.05, 50)
        ax.plot(x, rf + tp.sharpe * x, "--", color=ORANGE, lw=1.2, alpha=0.8,
                label="Capital market line")

    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised expected return")
    ax.set_title("Efficient frontier & optimal portfolios"
                 f"  ({'long-only' if long_only else 'long/short'})")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_weights(portfolios: dict, path: str) -> None:
    names = list(portfolios.keys())
    weights = pd.DataFrame({n: portfolios[n].weights for n in names})
    weights = weights.loc[weights.abs().max(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(8, 5))
    weights.T.plot(kind="bar", stacked=True, ax=ax, colormap="tab20",
                   width=0.7, edgecolor="white", linewidth=0.4)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Portfolio weight")
    ax.set_title("Optimal allocation by strategy")
    ax.legend(title="Asset", bbox_to_anchor=(1.01, 1), loc="upper left",
              fontsize=7, ncol=1)
    ax.set_xticklabels([n.replace(" (", "\n(") for n in weights.columns],
                       rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_equity_curves(returns_dict: dict, path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [ORANGE, GREEN, RED, BLUE, GREY, "#9333ea"]
    for (name, r), c in zip(returns_dict.items(), colors):
        curve = met.cumulative_return(r)
        ax.plot(curve.index, curve.values, label=name, lw=1.6, color=c)
    ax.set_ylabel("Growth of $1 (out-of-sample)")
    ax.set_title("Walk-forward backtest: cumulative performance")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_drawdowns(returns_dict: dict, path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = [ORANGE, GREEN, RED, BLUE, GREY, "#9333ea"]
    for (name, r), c in zip(returns_dict.items(), colors):
        dd = met.drawdown_series(r)
        ax.plot(dd.index, dd.values * 100, label=name, lw=1.3, color=c)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Underwater plot (peak-to-trough drawdowns)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_cost_sensitivity(sensitivity: pd.DataFrame, path: str) -> None:
    """Net-of-cost Sharpe ratio vs. assumed transaction cost, per strategy."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [ORANGE, GREEN, "#9333ea", RED, BLUE, GREY]
    for (name, s), c in zip(sensitivity.items(), colors):
        ax.plot(sensitivity.index, s.values, marker="o", ms=4, lw=1.6,
               label=name, color=c)
    ax.set_xlabel("Assumed transaction cost (bps per unit turnover)")
    ax.set_ylabel("Net-of-cost Sharpe ratio")
    ax.set_title("Cost sensitivity: high-turnover strategies erode fastest")
    ax.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_turnover(annual_turnover: pd.Series, path: str) -> None:
    """Bar chart of annualised turnover by strategy."""
    s = annual_turnover.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(s.index, s.values * 100, color=BLUE, edgecolor="white")
    ax.set_xlabel("Annualised turnover (%)")
    ax.set_title("How much of the portfolio gets traded each year")
    for i, v in enumerate(s.values):
        ax.text(v * 100, i, f"  {v * 100:.0f}%", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_correlation(returns: pd.DataFrame, path: str) -> None:
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.index, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=6, color="black")
    fig.colorbar(im, label="Correlation")
    ax.set_title("Asset return correlation matrix")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
