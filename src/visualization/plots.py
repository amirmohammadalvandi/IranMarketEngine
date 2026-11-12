from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


_COLORS = {"Bearish": "#c0392b", "Neutral": "#7f8c8d", "Bullish": "#228b22"}


def save_market_plots(daily: pd.DataFrame, output_dir: Path, symbol: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = daily.loc[daily["inference_phase"].notna()].reset_index(drop=True)
    x = np.arange(len(valid))

    figure, axis = plt.subplots(figsize=(13, 6))
    axis.plot(x, valid["close"], color="#263238", linewidth=1.2, alpha=0.75)
    for regime, color in _COLORS.items():
        selected = valid["regime"] == regime
        axis.scatter(
            x[selected],
            valid.loc[selected, "close"],
            s=13,
            color=color,
            label=regime,
            alpha=0.85,
        )
    axis.set_title(f"{symbol} closing price and inferred market regimes")
    axis.set_ylabel("Closing price")
    axis.set_xlabel("Trading date (Jalali)")
    _set_date_ticks(axis, x, valid["date"])
    axis.legend(loc="best")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "price_regimes.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(13, 5))
    for column, regime in (
        ("prob_bearish", "Bearish"),
        ("prob_neutral", "Neutral"),
        ("prob_bullish", "Bullish"),
    ):
        axis.plot(
            x,
            valid[column],
            color=_COLORS[regime],
            linewidth=1.0,
            label=regime,
        )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Posterior probability")
    axis.set_xlabel("Trading date (Jalali)")
    axis.set_title(f"{symbol} regime probabilities (reconstruction / forward filter)")
    _set_date_ticks(axis, x, valid["date"])
    axis.legend(loc="best")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "regime_probabilities.png", dpi=160)
    plt.close(figure)


def save_trace_plot(traces: pd.DataFrame, path: Path) -> None:
    parameters = [
        column for column in traces.columns if column not in {"chain", "iteration"}
    ]
    figure, axes = plt.subplots(
        len(parameters), 1, figsize=(12, max(3, 2.2 * len(parameters))), sharex=True
    )
    if len(parameters) == 1:
        axes = [axes]
    for axis, parameter in zip(axes, parameters):
        for chain, values in traces.groupby("chain"):
            axis.plot(values["iteration"], values[parameter], linewidth=0.7, label=f"chain {chain + 1}")
        axis.set_ylabel(parameter.replace("_", " "))
        axis.grid(alpha=0.2)
    axes[-1].set_xlabel("MCMC iteration")
    axes[0].legend(ncol=min(len(traces["chain"].unique()), 4), fontsize="small")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _set_date_ticks(axis: plt.Axes, x: np.ndarray, dates: pd.Series) -> None:
    if len(x) == 0:
        return
    count = min(8, len(x))
    positions = np.unique(np.linspace(0, len(x) - 1, count, dtype=int))
    axis.set_xticks(positions)
    axis.set_xticklabels(dates.iloc[positions], rotation=30, ha="right")
