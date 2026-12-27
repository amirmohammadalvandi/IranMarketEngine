from __future__ import annotations

import inspect

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path


_RHAT_THRESHOLD = 1.01
_ESS_THRESHOLD = 100


def convergence_diagnostics(traces: pd.DataFrame) -> pd.DataFrame:
    if traces.empty or "chain" not in traces or "iteration" not in traces:
        raise ValueError("MCMC traces must contain chain and iteration columns.")
    parameter_columns = [
        column for column in traces.columns if column not in {"chain", "iteration"}
    ]
    if not parameter_columns:
        raise ValueError("MCMC traces do not contain sampled parameters.")

    chain_groups = [
        group.sort_values("iteration")
        for _, group in traces.groupby("chain", sort=True)
    ]
    draws = min(len(group) for group in chain_groups)
    if len(chain_groups) < 2 or draws < 4:
        raise ValueError("At least two chains with four retained draws are required.")
    if any(group[parameter_columns].isna().any().any() for group in chain_groups):
        raise ValueError("MCMC parameter traces must not contain missing values.")
    samples = {
        parameter: np.stack(
            [group[parameter].to_numpy(dtype=float)[:draws] for group in chain_groups]
        )
        for parameter in parameter_columns
    }

    if "posterior" in inspect.signature(az.from_dict).parameters:
        diagnostic_input = az.from_dict(posterior=samples)
    else:
        diagnostic_input = samples
    r_hat = az.rhat(diagnostic_input, method="rank")
    bulk_ess = az.ess(diagnostic_input, method="bulk")
    tail_ess = az.ess(diagnostic_input, method="tail")

    rows = []
    for parameter in parameter_columns:
        parameter_rhat = float(r_hat[parameter].item())
        parameter_bulk_ess = float(bulk_ess[parameter].item())
        parameter_tail_ess = float(tail_ess[parameter].item())
        rows.append(
            {
                "parameter": parameter,
                "r_hat_rank": parameter_rhat,
                "ess_bulk": parameter_bulk_ess,
                "ess_tail": parameter_tail_ess,
                "chains": len(chain_groups),
                "draws_per_chain": draws,
                "converged": bool(
                    parameter_rhat <= _RHAT_THRESHOLD
                    and parameter_bulk_ess >= _ESS_THRESHOLD
                    and parameter_tail_ess >= _ESS_THRESHOLD
                ),
            }
        )
    return pd.DataFrame(rows)


def save_posterior_diagnostics(
    traces: pd.DataFrame,
    output_dir: Path,
    parameter_limit: int = 36,
) -> None:
    """Save trace, density, autocorrelation, and between-chain plots."""
    if traces.empty:
        raise ValueError("MCMC traces are required.")
    output_dir.mkdir(parents=True, exist_ok=True)
    parameter_columns = [
        column
        for column in traces.columns
        if column not in {"chain", "iteration"}
    ][:parameter_limit]
    if not parameter_columns:
        raise ValueError("MCMC traces do not contain sampled parameters.")

    for parameter in parameter_columns:
        figure, axes = plt.subplots(2, 2, figsize=(12, 8))
        for chain, group in traces.groupby("chain", sort=True):
            values = group.sort_values("iteration")[parameter].to_numpy(dtype=float)
            axes[0, 0].plot(values, linewidth=0.7, alpha=0.8, label=f"chain {chain}")
            axes[0, 1].hist(values, bins=min(40, max(10, len(values) // 5)), density=True, alpha=0.25)

            center = values - values.mean()
            denominator = float(center @ center)
            if denominator > 0:
                acf = np.correlate(center, center, mode="full")[len(center) - 1:]
                acf = acf / acf[0]
                lag_count = min(100, len(acf))
                axes[1, 0].plot(np.arange(lag_count), acf[:lag_count], linewidth=0.7, alpha=0.8)
            axes[1, 1].plot(
                np.arange(len(values)),
                np.sort(values),
                linewidth=0.7,
                alpha=0.8,
            )
        axes[0, 0].set_title(f"{parameter}: trace")
        axes[0, 1].set_title(f"{parameter}: posterior density")
        axes[1, 0].set_title(f"{parameter}: autocorrelation")
        axes[1, 1].set_title(f"{parameter}: between-chain quantiles")
        axes[0, 0].legend(fontsize="x-small")
        for axis in axes.flat:
            axis.grid(alpha=0.2)
        figure.tight_layout()
        safe_name = "".join(
            character if character.isalnum() or character in "_-" else "_"
            for character in parameter
        )
        figure.savefig(output_dir / f"{safe_name}.png", dpi=120)
        plt.close(figure)
