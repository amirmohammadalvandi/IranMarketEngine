from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from src.data.neon_postgres import NeonConfig, load_symbol_history
from src.evaluation.diagnostics import convergence_diagnostics
from src.inference.ma_hmm import BayesianMAHMM
from src.preprocessing.returns import prepare_returns
from src.visualization.plots import save_market_plots, save_trace_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a Bayesian MA-HMM to daily closing prices."
    )
    parser.add_argument("--symbol", default="اهرم")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--burn-in", type=int, default=200)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--thin", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    if args.window < 1:
        raise ValueError("--window must be at least 1")
    if not 0.5 <= args.train_fraction < 1:
        raise ValueError("--train-fraction must be in [0.5, 1)")

    config = NeonConfig.from_environment()
    history, source = load_symbol_history(config, args.symbol)
    logging.info(
        "Loaded %d rows for %s from %s.%s.%s using %s",
        len(history),
        args.symbol,
        source.database,
        source.schema,
        source.table,
        source.driver,
    )

    prepared = prepare_returns(history, args.window)
    valid = prepared.loc[prepared["ma_log_return"].notna()].reset_index(drop=True)
    train_size = int(len(valid) * args.train_fraction)
    if train_size < max(30, args.window * 3) or len(valid) - train_size < 1:
        raise ValueError("Not enough valid observations for the requested train split.")

    model = BayesianMAHMM(
        n_states=3,
        iterations=args.iterations,
        burn_in=args.burn_in,
        chains=args.chains,
        thin=args.thin,
        seed=args.seed,
    )
    model.fit(valid.loc[: train_size - 1, "ma_log_return"].to_numpy(dtype=float))
    result = model.predict(
        train_observations=valid.loc[: train_size - 1, "ma_log_return"].to_numpy(
            dtype=float
        ),
        future_observations=valid.loc[train_size:, "ma_log_return"].to_numpy(
            dtype=float
        ),
    )
    probabilities = np.vstack(
        (result.train_probabilities, result.future_probabilities)
    )
    valid["inference_phase"] = np.where(
        np.arange(len(valid)) < train_size,
        "historical_reconstruction",
        "forward_filter",
    )
    valid["regime"] = np.asarray(("Bearish", "Neutral", "Bullish"))[
        probabilities.argmax(axis=1)
    ]
    valid["prob_bearish"] = probabilities[:, 0]
    valid["prob_neutral"] = probabilities[:, 1]
    valid["prob_bullish"] = probabilities[:, 2]

    raw_returns = valid["log_return"].to_numpy(dtype=float)
    statistics = result.regime_statistics.copy()
    for state, regime in enumerate(("Bearish", "Neutral", "Bullish")):
        weights = probabilities[:, state]
        valid_returns = np.isfinite(raw_returns)
        regime_weights = weights[valid_returns]
        regime_returns = raw_returns[valid_returns]
        weight_sum = max(float(regime_weights.sum()), np.finfo(float).tiny)
        weighted_mean = float(np.dot(regime_weights, regime_returns) / weight_sum)
        statistics.loc[statistics["regime"] == regime, "weighted_mean_log_return"] = (
            weighted_mean
        )
        statistics.loc[
            statistics["regime"] == regime, "weighted_variance_log_return"
        ] = float(
            np.dot(regime_weights, (regime_returns - weighted_mean) ** 2) / weight_sum
        )

    daily = prepared.merge(
        valid[
            [
                "date",
                "inference_phase",
                "regime",
                "prob_bearish",
                "prob_neutral",
                "prob_bullish",
            ]
        ],
        on="date",
        how="left",
        validate="one_to_one",
    )
    output_dir = args.output_dir
    result_dir = output_dir / "results"
    diagnostics_dir = output_dir / "diagnostics"
    figures_dir = output_dir / "figures"
    for directory in (result_dir, diagnostics_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    daily.to_csv(result_dir / "daily_regimes.csv", index=False, encoding="utf-8-sig")
    result.transition_matrix.to_csv(
        result_dir / "transition_matrix.csv", encoding="utf-8-sig"
    )
    statistics.to_csv(
        result_dir / "regime_statistics.csv", index=False, encoding="utf-8-sig"
    )

    diagnostics = convergence_diagnostics(model.traces)
    diagnostics.to_csv(diagnostics_dir / "mcmc_diagnostics.csv", index=False)
    model.traces.to_csv(diagnostics_dir / "mcmc_traces.csv", index=False)
    save_market_plots(daily, figures_dir, args.symbol)
    save_trace_plot(model.traces, figures_dir / "mcmc_traces.png")

    diagnostic_records = diagnostics.to_dict(orient="records")
    for record in diagnostic_records:
        for key, value in record.items():
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                record[key] = None

    report = {
        "symbol": args.symbol,
        "source": {
            "server": source.host,
            "database": source.database,
            "schema": source.schema,
            "table": source.table,
            "driver": source.driver,
            "rows": len(history),
            "first_jalali_date": str(history["date"].iloc[0]),
            "last_jalali_date": str(history["date"].iloc[-1]),
        },
        "model": {
            "name": "Bayesian trailing-MA Gaussian HMM",
            "states": ["Bearish", "Neutral", "Bullish"],
            "window": args.window,
            "train_fraction": args.train_fraction,
            "train_observations": train_size,
            "filtered_out_of_sample_observations": len(valid) - train_size,
            "iterations": args.iterations,
            "burn_in": args.burn_in,
            "chains": args.chains,
            "thin": args.thin,
            "seed": args.seed,
            "look_ahead_policy": (
                "Training rows are retrospective posterior reconstructions. "
                "Rows after the chronological split use forward-only filtering."
            ),
        },
        "separation_sds": result.separation_sds,
        "converged": bool(
            diagnostics["r_hat"].le(1.1).all()
            and diagnostics["effective_sample_size"].ge(100).all()
        ),
        "diagnostics": diagnostic_records,
    }
    (diagnostics_dir / "model_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    logging.info("Outputs written under %s", output_dir.resolve())
    logging.info("MCMC diagnostics:\n%s", diagnostics.to_string(index=False))


if __name__ == "__main__":
    main()
