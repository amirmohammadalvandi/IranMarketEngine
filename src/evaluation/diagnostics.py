from __future__ import annotations

import inspect

import arviz as az
import numpy as np
import pandas as pd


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
