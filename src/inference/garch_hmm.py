from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera

from src.inference.gaussian_hmm import BayesianGaussianHMM, GaussianHMMResult


@dataclass
class GARCHGaussianHMMResult:
    hmm_result: GaussianHMMResult
    training_standardized_returns: np.ndarray
    future_standardized_returns: np.ndarray
    training_conditional_volatility: np.ndarray
    future_conditional_volatility: np.ndarray
    future_predictive_mean: np.ndarray
    future_predictive_variance: np.ndarray
    future_log_predictive_density: np.ndarray
    garch_diagnostics: dict[str, Any]


class GARCHGaussianHMM:
    def __init__(
        self,
        iterations: int = 500,
        burn_in: int = 200,
        chains: int = 4,
        thin: int = 1,
        seed: int = 2026,
    ) -> None:
        self.hmm = BayesianGaussianHMM(
            n_states=3,
            iterations=iterations,
            burn_in=burn_in,
            chains=chains,
            thin=thin,
            seed=seed,
        )

    def fit_predict(
        self, training_returns: np.ndarray, future_returns: np.ndarray
    ) -> GARCHGaussianHMMResult:
        training = np.asarray(training_returns, dtype=float)
        future = np.asarray(future_returns, dtype=float)
        if training.ndim != 1 or future.ndim != 1:
            raise ValueError("Training and future returns must be one-dimensional.")
        if np.isinf(training).any() or np.isinf(future).any():
            raise ValueError("Returns may be finite or NaN, but not infinite.")

        observed_mask = np.isfinite(training)
        observed_training = training[observed_mask]
        if len(observed_training) < 30:
            raise ValueError("GARCH training data must contain at least 30 returns.")

        training_percent = observed_training * 100.0
        fitted = arch_model(
            training_percent,
            mean="Constant",
            vol="GARCH",
            p=1,
            q=1,
            dist="t",
            rescale=False,
        ).fit(disp="off", show_warning=False)
        convergence_flag = int(fitted.convergence_flag)
        optimization = fitted.optimization_result
        if convergence_flag != 0 or not bool(optimization.success):
            raise RuntimeError(
                "Training-only GARCH(1,1)-t optimization did not converge "
                f"(flag {convergence_flag}): {optimization.message}"
            )

        parameters = fitted.params
        mean_percent = float(parameters["mu"])
        omega = float(parameters["omega"])
        alpha = float(parameters["alpha[1]"])
        beta = float(parameters["beta[1]"])
        degrees_of_freedom = float(parameters["nu"])
        conditional_volatility_percent = np.asarray(
            fitted.conditional_volatility, dtype=float
        )
        if (
            not np.isfinite(conditional_volatility_percent).all()
            or (conditional_volatility_percent <= 0).any()
            or omega <= 0
            or alpha < 0
            or beta < 0
            or degrees_of_freedom <= 2
        ):
            raise RuntimeError("Training-only GARCH fit returned invalid parameters.")

        training_standardized = np.full(training.shape, np.nan, dtype=float)
        training_volatility = np.full(training.shape, np.nan, dtype=float)
        variance = float(conditional_volatility_percent[0] ** 2)
        last_residual_squared = variance
        first_observed_position = int(np.flatnonzero(observed_mask)[0])
        for index, observation in enumerate(training):
            if index < first_observed_position:
                continue
            if not np.isfinite(variance) or variance <= 0:
                raise RuntimeError(
                    f"GARCH recursion produced invalid training variance at index {index}."
                )
            scale_percent = float(np.sqrt(variance))
            training_volatility[index] = scale_percent / 100.0
            if np.isfinite(observation):
                residual = observation * 100.0 - mean_percent
                training_standardized[index] = residual / scale_percent
                last_residual_squared = residual**2
            else:
                last_residual_squared = variance
            variance = omega + alpha * last_residual_squared + beta * variance
        next_variance = variance
        last_variance = next_variance

        future_standardized = np.full(future.shape, np.nan, dtype=float)
        future_volatility = np.empty(future.shape, dtype=float)
        future_scale_percent = np.empty(future.shape, dtype=float)
        for index, observation in enumerate(future):
            if index == 0:
                variance = next_variance
            else:
                variance = (
                    omega + alpha * last_residual_squared + beta * last_variance
                )
            if not np.isfinite(variance) or variance <= 0:
                raise RuntimeError(
                    f"GARCH recursion produced invalid variance at future index {index}."
                )
            scale_percent = float(np.sqrt(variance))
            future_scale_percent[index] = scale_percent
            future_volatility[index] = scale_percent / 100.0
            if np.isfinite(observation):
                residual = observation * 100.0 - mean_percent
                future_standardized[index] = residual / scale_percent
                last_residual_squared = residual**2
            else:
                last_residual_squared = variance
            last_variance = variance

        self.hmm.fit(training_standardized)
        hmm_result = self.hmm.predict(training_standardized, future_standardized)
        predictive_mean = (
            mean_percent
            + hmm_result.future_predictive_mean * future_scale_percent
        ) / 100.0
        predictive_variance = (
            hmm_result.future_predictive_variance
            * (future_scale_percent / 100.0) ** 2
        )
        log_predictive_density = (
            hmm_result.future_log_predictive_density
            + np.log(100.0 / future_scale_percent)
        )

        residual_diagnostics = _standardized_residual_diagnostics(
            training_standardized[np.isfinite(training_standardized)]
        )
        diagnostics: dict[str, Any] = {
            "model": "GARCH(1,1)-t",
            "fit_sample": "finite training returns only",
            "training_observation_count": int(len(observed_training)),
            "training_missing_return_count": int((~observed_mask).sum()),
            "convergence_flag": convergence_flag,
            "optimizer_success": bool(optimization.success),
            "converged": convergence_flag == 0 and bool(optimization.success),
            "optimizer_message": str(optimization.message),
            "mean_percent": mean_percent,
            "omega": omega,
            "alpha_1": alpha,
            "beta_1": beta,
            "alpha_plus_beta": alpha + beta,
            "covariance_stationarity_condition": bool(alpha + beta < 1.0),
            "student_t_degrees_of_freedom": degrees_of_freedom,
            "training_standardized_residual_diagnostics": residual_diagnostics,
        }
        return GARCHGaussianHMMResult(
            hmm_result=hmm_result,
            training_standardized_returns=training_standardized,
            future_standardized_returns=future_standardized,
            training_conditional_volatility=training_volatility,
            future_conditional_volatility=future_volatility,
            future_predictive_mean=predictive_mean,
            future_predictive_variance=predictive_variance,
            future_log_predictive_density=log_predictive_density,
            garch_diagnostics=diagnostics,
        )


def _standardized_residual_diagnostics(values: np.ndarray) -> dict[str, float | int]:
    residuals = np.asarray(values, dtype=float)
    if len(residuals) < 30 or not np.isfinite(residuals).all():
        raise ValueError("At least 30 finite standardized residuals are required.")
    arch_lm, arch_pvalue, _, _ = het_arch(
        residuals, nlags=min(5, max(1, (len(residuals) - 1) // 2)), result_object=False
    )
    ljung_box = acorr_ljungbox(
        residuals, lags=[min(10, max(1, len(residuals) // 5))], return_df=True
    )
    jb_statistic, jb_pvalue, _, _ = jarque_bera(residuals)
    return {
        "n": int(len(residuals)),
        "mean": float(np.mean(residuals)),
        "standard_deviation": float(np.std(residuals, ddof=1)),
        "skewness": float(stats.skew(residuals, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(residuals, fisher=True, bias=False)),
        "jarque_bera": float(jb_statistic),
        "jarque_bera_pvalue": float(jb_pvalue),
        "ljung_box_lag": int(ljung_box.index[-1]),
        "ljung_box_statistic": float(ljung_box["lb_stat"].iloc[-1]),
        "ljung_box_pvalue": float(ljung_box["lb_pvalue"].iloc[-1]),
        "arch_lm_lags_5": float(arch_lm),
        "arch_lm_pvalue": float(arch_pvalue),
    }
