from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_arch

from src.data.neon_postgres import NeonConfig, load_symbol_history
from src.evaluation.diagnostics import convergence_diagnostics
from src.inference.garch_hmm import GARCHGaussianHMM
from src.preprocessing.returns import prepare_returns
from src.visualization.plots import save_market_plots, save_trace_plot


_REGIMES = ("Bearish", "Neutral", "Bullish")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a GARCH(1,1)-t and three-state Gaussian HMM to daily returns."
    )
    parser.add_argument("--symbol", default="اهرم")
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

    prepared = prepare_returns(history)
    valid = prepared.iloc[1:].reset_index(drop=True)
    train_size = int(len(valid) * args.train_fraction)
    if train_size < 30 or len(valid) - train_size < 1:
        raise ValueError("Not enough dates for the requested chronological split.")

    training_returns = valid.loc[: train_size - 1, "log_return"].to_numpy(dtype=float)
    future_returns = valid.loc[train_size:, "log_return"].to_numpy(dtype=float)
    model = GARCHGaussianHMM(
        iterations=args.iterations,
        burn_in=args.burn_in,
        chains=args.chains,
        thin=args.thin,
        seed=args.seed,
    )
    fitted = model.fit_predict(training_returns, future_returns)
    result = fitted.hmm_result
    probabilities = np.vstack(
        (result.train_probabilities, result.future_probabilities)
    )
    filtered_probabilities = np.vstack(
        (
            result.train_filtered_probabilities,
            result.future_filtered_probabilities,
        )
    )
    next_day_probabilities = np.vstack(
        (
            result.train_next_day_probabilities,
            result.future_next_day_probabilities,
        )
    )
    persistence_probability = np.concatenate(
        (
            result.train_regime_persistence_probability,
            result.future_regime_persistence_probability,
        )
    )
    valid["inference_phase"] = np.where(
        np.arange(len(valid)) < train_size,
        "historical_reconstruction",
        "forward_filter",
    )
    valid["regime"] = np.asarray(_REGIMES)[probabilities.argmax(axis=1)]
    for state, regime in enumerate(_REGIMES):
        valid[f"prob_{regime.lower()}"] = probabilities[:, state]
        valid[f"filtered_prob_{regime.lower()}"] = filtered_probabilities[:, state]
        valid[f"next_day_prob_{regime.lower()}"] = next_day_probabilities[:, state]
    valid["next_day_predicted_regime"] = np.asarray(_REGIMES)[
        next_day_probabilities.argmax(axis=1)
    ]
    valid["regime_persistence_probability"] = persistence_probability
    valid["garch_standardized_return"] = np.concatenate(
        (
            fitted.training_standardized_returns,
            fitted.future_standardized_returns,
        )
    )
    valid["garch_conditional_volatility"] = np.concatenate(
        (
            fitted.training_conditional_volatility,
            fitted.future_conditional_volatility,
        )
    )
    valid["one_step_predictive_mean"] = np.nan
    valid["one_step_predictive_variance"] = np.nan
    valid["one_step_log_predictive_density"] = np.nan
    valid.loc[train_size:, "one_step_predictive_mean"] = (
        fitted.future_predictive_mean
    )
    valid.loc[train_size:, "one_step_predictive_variance"] = (
        fitted.future_predictive_variance
    )
    valid.loc[train_size:, "one_step_log_predictive_density"] = (
        fitted.future_log_predictive_density
    )

    statistics = result.regime_statistics.copy()
    raw_returns = valid["log_return"].to_numpy(dtype=float)
    for state, regime in enumerate(_REGIMES):
        weights = probabilities[:, state]
        observed = np.isfinite(raw_returns)
        regime_weights = weights[observed]
        regime_returns = raw_returns[observed]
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
                "filtered_prob_bearish",
                "filtered_prob_neutral",
                "filtered_prob_bullish",
                "next_day_prob_bearish",
                "next_day_prob_neutral",
                "next_day_prob_bullish",
                "next_day_predicted_regime",
                "regime_persistence_probability",
                "garch_standardized_return",
                "garch_conditional_volatility",
                "one_step_predictive_mean",
                "one_step_predictive_variance",
                "one_step_log_predictive_density",
            ]
        ],
        on="date",
        how="left",
        validate="one_to_one",
    )

    diagnostics = convergence_diagnostics(model.hmm.traces)
    out_of_sample = future_returns
    scored = np.isfinite(out_of_sample) & np.isfinite(
        fitted.future_log_predictive_density
    )
    if not scored.any():
        raise ValueError("The out-of-sample period has no scoreable returns.")
    forecast_errors = out_of_sample[scored] - fitted.future_predictive_mean[scored]
    forecast_variances = np.maximum(
        fitted.future_predictive_variance[scored], np.finfo(float).tiny
    )
    standardized_innovations = forecast_errors / np.sqrt(forecast_variances)
    if len(standardized_innovations) >= 30:
        arch_lm, arch_pvalue, _, _ = het_arch(
            standardized_innovations,
            nlags=min(5, max(1, (len(standardized_innovations) - 1) // 2)),
            result_object=False,
        )
        out_of_sample_arch: dict[str, float | int] = {
            "n": int(len(standardized_innovations)),
            "arch_lm_lags_5": float(arch_lm),
            "arch_lm_pvalue": float(arch_pvalue),
        }
    else:
        out_of_sample_arch = {
            "n": int(len(standardized_innovations)),
            "arch_lm_lags_5": None,
            "arch_lm_pvalue": None,
        }

    result_dir = args.output_dir / "results"
    diagnostics_dir = args.output_dir / "diagnostics"
    figures_dir = args.output_dir / "figures"
    for directory in (result_dir, diagnostics_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    daily.to_csv(result_dir / "daily_regimes.csv", index=False, encoding="utf-8-sig")
    result.transition_matrix.to_csv(
        result_dir / "transition_matrix.csv", encoding="utf-8-sig"
    )
    statistics.to_csv(
        result_dir / "regime_statistics.csv", index=False, encoding="utf-8-sig"
    )
    diagnostics.to_csv(diagnostics_dir / "mcmc_diagnostics.csv", index=False)
    model.hmm.traces.to_csv(diagnostics_dir / "mcmc_traces.csv", index=False)
    save_market_plots(daily, figures_dir, args.symbol)
    save_trace_plot(model.hmm.traces, figures_dir / "mcmc_traces.png")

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
            "name": "GARCH(1,1)-t + Bayesian three-state Gaussian HMM",
            "hmm_observations": "GARCH-standardized daily log returns",
            "states": list(_REGIMES),
            "train_fraction": args.train_fraction,
            "train_observations": train_size,
            "filtered_out_of_sample_observations": len(valid) - train_size,
            "iterations": args.iterations,
            "burn_in": args.burn_in,
            "chains": args.chains,
            "thin": args.thin,
            "seed": args.seed,
            "garch_fit_sample": "training returns only",
            "look_ahead_policy": (
                "GARCH parameters and HMM posterior are fit only on the training "
                "period. Each future return is scored before it updates the "
                "sequential GARCH volatility recursion and HMM state filter. "
                "Training state probabilities are retrospective."
            ),
        },
        "garch_diagnostics": fitted.garch_diagnostics,
        "hmm_separation_sds": result.separation_sds,
        "hmm_convergence": {
            "criteria": {
                "rank_rhat_max": 1.01,
                "bulk_ess_min": 100,
                "tail_ess_min": 100,
            },
            "converged": bool(diagnostics["converged"].all()),
            "parameters": _json_safe(diagnostics.to_dict(orient="records")),
        },
        "out_of_sample_metrics": {
            "n_observed": int(scored.sum()),
            "mean_log_predictive_density": float(
                np.mean(fitted.future_log_predictive_density[scored])
            ),
            "sum_log_predictive_density": float(
                np.sum(fitted.future_log_predictive_density[scored])
            ),
            "rmse": float(np.sqrt(np.mean(forecast_errors**2))),
            "mae": float(np.mean(np.abs(forecast_errors))),
            "standardized_innovation_arch_test": out_of_sample_arch,
        },
        "transition_matrix": result.transition_matrix.to_dict(orient="index"),
    }
    (diagnostics_dir / "model_report.json").write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    logging.info("Outputs written under %s", args.output_dir.resolve())
    logging.info("HMM MCMC diagnostics:\n%s", diagnostics.to_string(index=False))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


if __name__ == "__main__":
    main()
