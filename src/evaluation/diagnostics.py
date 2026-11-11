from __future__ import annotations

import numpy as np
import pandas as pd


def convergence_diagnostics(traces: pd.DataFrame) -> pd.DataFrame:
    if traces.empty or "chain" not in traces:
        raise ValueError("MCMC traces are empty or do not contain chain identifiers.")
    parameter_columns = [
        column for column in traces.columns if column not in {"chain", "iteration"}
    ]
    chain_ids = sorted(traces["chain"].unique())
    arrays = []
    for chain_id in chain_ids:
        chain = traces.loc[traces["chain"] == chain_id].sort_values("iteration")
        arrays.append(chain[parameter_columns].to_numpy(dtype=float))
    draws = min(array.shape[0] for array in arrays)
    if len(arrays) < 2 or draws < 2:
        raise ValueError("At least two chains with two retained draws are required.")
    half_draws = draws // 2
    if half_draws < 2:
        raise ValueError("At least four retained draws per chain are required.")
    split_samples = np.stack(
        [
            half
            for array in arrays
            for half in (array[:half_draws], array[-half_draws:])
        ],
        axis=0,
    )
    m, n, parameters = split_samples.shape
    rows = []
    for parameter_index, name in enumerate(parameter_columns):
        values = split_samples[:, :, parameter_index]
        chain_means = values.mean(axis=1)
        within = float(values.var(axis=1, ddof=1).mean())
        between = float(n * chain_means.var(ddof=1))
        variance_hat = ((n - 1) / n) * within + between / n
        r_hat = float(np.sqrt(variance_hat / within)) if within > 0 else float("inf")
        ess = _effective_sample_size(values, within, variance_hat)
        rows.append(
            {
                "parameter": name,
                "r_hat": r_hat,
                "effective_sample_size": ess,
                "chains": m,
                "draws_per_chain": n,
                "converged": bool(r_hat <= 1.1 and ess >= 100),
            }
        )
    return pd.DataFrame(rows)


def _effective_sample_size(
    samples: np.ndarray, within: float, variance_hat: float
) -> float:
    chains, draws = samples.shape
    if within <= 0 or variance_hat <= 0:
        return float(chains * draws)
    centered = samples - samples.mean(axis=1, keepdims=True)
    paired_autocorrelation_sum = 0.0
    for lag in range(1, draws):
        autocovariance = np.mean(
            np.sum(centered[:, : draws - lag] * centered[:, lag:], axis=1)
            / (draws - lag)
        )
        rho = 1.0 - (within - autocovariance) / variance_hat
        if lag % 2 == 0:
            previous_lag_rho = previous_rho
            pair_sum = previous_lag_rho + rho
            if pair_sum <= 0:
                break
            paired_autocorrelation_sum += pair_sum
        else:
            previous_rho = rho
    return float(min(chains * draws, chains * draws / (1.0 + 2.0 * paired_autocorrelation_sum)))
