from __future__ import annotations

from dataclasses import dataclass
import logging

import numpy as np
import pandas as pd


REGIME_NAMES = (
    "Low-Volatility-Bullish",
    "High-Volatility-Bullish",
    "Low-Volatility-Neutral",
    "High-Volatility-Neutral",
    "Low-Volatility-Bearish",
    "High-Volatility-Bearish",
)
LOGGER = logging.getLogger(__name__)


def logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    finite = np.isfinite(maximum)
    shifted = np.where(finite, values - maximum, -np.inf)
    result = maximum + np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    result = np.where(finite, result, -np.inf)
    if axis is None:
        return np.asarray(result.squeeze())
    return np.squeeze(result, axis=axis)


@dataclass
class SixStatePosteriorDraw:
    means: np.ndarray
    covariances: np.ndarray
    transition: np.ndarray
    initial: np.ndarray
    states: np.ndarray


@dataclass
class SixStateHMMResult:
    transition_matrix: pd.DataFrame
    regime_statistics: pd.DataFrame
    train_probabilities: np.ndarray
    future_probabilities: np.ndarray
    train_filtered_probabilities: np.ndarray
    future_filtered_probabilities: np.ndarray
    train_next_day_probabilities: np.ndarray
    future_next_day_probabilities: np.ndarray
    train_persistence: np.ndarray
    future_persistence: np.ndarray
    draws: list[SixStatePosteriorDraw]


class BayesianSixStateGaussianHMM:
    """Bayesian six-state multivariate Gaussian HMM.

    The posterior is sampled with Gibbs steps for Dirichlet transition and
    initial parameters, an NIW prior for state means/covariances, and FFBS
    for latent paths.  It does not impose the economic labels as emission
    constraints; the labels are applied only after posterior relabeling.
    """

    def __init__(
        self,
        iterations: int = 2000,
        warmup: int = 1000,
        chains: int = 4,
        thin: int = 1,
        seed: int = 2026,
    ) -> None:
        if chains < 2:
            raise ValueError("At least two independent MCMC chains are required.")
        if iterations <= warmup or warmup < 0 or thin < 1:
            raise ValueError("Require iterations > warmup >= 0 and thin >= 1.")
        self.n_states = 6
        self.iterations = iterations
        self.warmup = warmup
        self.chains = chains
        self.thin = thin
        self.seed = seed
        self.traces = pd.DataFrame()
        self._posterior_draws: list[SixStatePosteriorDraw] = []
        self._state_means = np.empty((6, 2))
        self._state_covariances = np.empty((6, 2, 2))
        self._transition = np.empty((6, 6))

    def fit(self, observations: np.ndarray) -> "BayesianSixStateGaussianHMM":
        x = np.asarray(observations, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("Observations must have shape (n_time, 2).")
        finite = np.all(np.isfinite(x), axis=1)
        if finite.sum() < 60:
            raise ValueError("At least 60 complete training observations are required.")
        if np.ptp(x[finite], axis=0).min() <= np.finfo(float).eps:
            raise ValueError("Both observation dimensions must vary.")

        # Retain completed chains directly instead of keeping a second
        # nested list of chain outputs alive until all chains finish.
        self._posterior_draws = []
        trace_rows: list[dict[str, float | int]] = []
        for chain_index in range(self.chains):
            LOGGER.info(
                "Starting six-state MCMC chain %d/%d (%d iterations)",
                chain_index + 1,
                self.chains,
                self.iterations,
            )
            draws, rows = self._run_chain(x, chain_index)
            self._posterior_draws.extend(draws)
            trace_rows.extend(rows)
            del draws, rows

        self.traces = pd.DataFrame(trace_rows)
        self._state_means = np.mean(
            [draw.means for draw in self._posterior_draws], axis=0
        )
        self._state_covariances = np.mean(
            [draw.covariances for draw in self._posterior_draws], axis=0
        )
        self._transition = np.mean(
            [draw.transition for draw in self._posterior_draws], axis=0
        )
        return self

    def predict(
        self,
        train_observations: np.ndarray,
        future_observations: np.ndarray,
    ) -> SixStateHMMResult:
        if not self._posterior_draws:
            raise RuntimeError("Call fit before predict.")
        train = np.asarray(train_observations, dtype=float)
        future = np.asarray(future_observations, dtype=float)
        if len(train) != len(self._posterior_draws[0].states):
            raise ValueError("Training observations differ from fitted training series.")

        train_filtered = np.zeros((len(train), 6), dtype=float)
        future_filtered = np.zeros((len(future), 6), dtype=float)
        train_next = np.zeros_like(train_filtered)
        future_next = np.zeros_like(future_filtered)
        train_persistence = np.zeros(len(train), dtype=float)
        future_persistence = np.zeros(len(future), dtype=float)
        train_state_samples = np.zeros((len(train), 6), dtype=float)

        for draw in self._posterior_draws:
            train_state_samples[np.arange(len(train)), draw.states] += 1.0
            filtered, next_day, persistence = self._filter_sequence(
                train, draw, draw.initial
            )
            train_filtered += filtered
            train_next += next_day
            train_persistence += persistence
            if len(future):
                filtered_future, next_future, persistence_future = self._filter_sequence(
                    future, draw, next_day[-1]
                )
                future_filtered += filtered_future
                future_next += next_future
                future_persistence += persistence_future

        count = len(self._posterior_draws)
        train_state_samples /= count
        train_filtered /= count
        future_filtered /= count
        train_next /= count
        future_next /= count
        train_persistence /= count
        future_persistence /= count

        transition = pd.DataFrame(
            self._transition, index=REGIME_NAMES, columns=REGIME_NAMES
        )
        statistics = self._regime_statistics(
            np.vstack((train, future)),
            np.vstack((train_filtered, future_filtered)),
        )
        return SixStateHMMResult(
            transition_matrix=transition,
            regime_statistics=statistics,
            train_probabilities=train_state_samples,
            future_probabilities=future_filtered,
            train_filtered_probabilities=train_filtered,
            future_filtered_probabilities=future_filtered,
            train_next_day_probabilities=train_next,
            future_next_day_probabilities=future_next,
            train_persistence=train_persistence,
            future_persistence=future_persistence,
            draws=self._posterior_draws,
        )

    def _run_chain(
        self, x: np.ndarray, chain_index: int
    ) -> tuple[list[SixStatePosteriorDraw], list[dict[str, float | int]]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, chain_index]))
        finite = np.all(np.isfinite(x), axis=1)
        complete = x[finite]
        k = 6
        d = 2

        states = self._initial_state_assignment(x, rng)
        means = np.vstack(
            [
                complete.mean(axis=0)
                if np.sum(states == state) == 0
                else complete[states[finite] == state].mean(axis=0)
                for state in range(k)
            ]
        )
        covariances = np.repeat(
            np.cov(complete, rowvar=False, ddof=1)[None, :, :] * 0.5, k, axis=0
        )
        covariances = np.array(
            [
                self._regularize(covariances[state])
                for state in range(k)
            ]
        )

        transition_prior = np.ones((k, k))
        np.fill_diagonal(transition_prior, 10.0)
        transition = np.vstack(
            [
                rng.dirichlet(
                    transition_prior[state]
                    + self._transition_counts(states, k)[state]
                )
                for state in range(k)
            ]
        )
        initial = rng.dirichlet(
            np.bincount([states[np.flatnonzero(finite)[0]]], minlength=k) + 1.0
        )

        global_mean = complete.mean(axis=0)
        global_cov = self._regularize(np.cov(complete, rowvar=False, ddof=1))
        prior_kappa = 0.01
        prior_nu = d + 2.0
        prior_scale = global_cov * (prior_nu - d - 1.0) / prior_nu
        prior_scale = self._regularize(prior_scale)

        draws: list[SixStatePosteriorDraw] = []
        trace_rows: list[dict[str, float | int]] = []
        for iteration in range(self.iterations):
            states = self._sample_state_path(x, initial, transition, means, covariances, rng)
            initial = rng.dirichlet(
                np.bincount([states[0]], minlength=k) + 1.0
            )
            transition_counts = self._transition_counts(states, k)
            transition = np.vstack(
                [
                    rng.dirichlet(transition_prior[state] + transition_counts[state])
                    for state in range(k)
                ]
            )

            for state in range(k):
                assigned = x[
                    np.all(np.isfinite(x), axis=1) & (states == state)
                ]
                count = len(assigned)
                if count == 0:
                    covariance = self._regularize(
                            np.linalg.inv(
                                self._sample_wishart(prior_nu, prior_scale, rng)
                            )
                    )
                    means[state] = rng.multivariate_normal(
                        global_mean, covariance / prior_kappa
                    )
                    covariances[state] = covariance
                    continue

                sample_mean = assigned.mean(axis=0)
                centered = assigned - sample_mean
                scatter = centered.T @ centered
                kappa_n = prior_kappa + count
                nu_n = prior_nu + count
                mean_n = (
                    prior_kappa * global_mean + count * sample_mean
                ) / kappa_n
                scale_n = (
                    prior_scale
                    + scatter
                    + (prior_kappa * count / kappa_n)
                    * np.outer(sample_mean - global_mean, sample_mean - global_mean)
                )
                scale_n = self._regularize(scale_n)
                covariance = self._regularize(
                    np.linalg.inv(
                        self._sample_wishart(nu_n, scale_n, rng)
                    )
                )
                means[state] = rng.multivariate_normal(
                    mean_n, covariance / kappa_n
                )
                covariances[state] = covariance

            permutation = self._canonical_permutation(means)
            means = means[permutation]
            covariances = covariances[permutation]
            initial = initial[permutation]
            transition = transition[permutation][:, permutation]
            inverse = np.empty(k, dtype=int)
            inverse[permutation] = np.arange(k)
            states = inverse[states]

            if iteration >= self.warmup and (iteration - self.warmup) % self.thin == 0:
                draw = SixStatePosteriorDraw(
                    means=means.copy(),
                    covariances=covariances.copy(),
                    transition=transition.copy(),
                    initial=initial.copy(),
                    # Six labels fit in uint8; storing every sampled
                    # path this way substantially reduces posterior memory.
                    states=states.astype(np.uint8, copy=True),
                )
                draws.append(draw)
                trace: dict[str, float | int] = {
                    "chain": chain_index,
                    "iteration": iteration,
                }
                for state, name in enumerate(REGIME_NAMES):
                    trace[f"mean_{state}_return"] = float(means[state, 0])
                    trace[f"mean_{state}_volatility"] = float(means[state, 1])
                    trace[f"volatility_std_{state}"] = float(
                        np.sqrt(max(covariances[state, 1, 1], 1e-12))
                    )
                    trace[f"p_{state}_same"] = float(transition[state, state])
                    trace[f"initial_{state}"] = float(initial[state])
                    for target in range(k):
                        trace[f"p_{state}_to_{target}"] = float(
                            transition[state, target]
                        )
                trace_rows.append(trace)

        if len(draws) < 2:
            raise ValueError("Sampler retained fewer than two posterior draws per chain.")
        return draws, trace_rows

    def _initial_state_assignment(
        self, x: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        finite = np.all(np.isfinite(x), axis=1)
        complete = x[finite]
        centers = complete[
            rng.choice(len(complete), size=6, replace=False)
        ].copy()
        assignments = np.zeros(len(complete), dtype=int)
        for _ in range(100):
            distances = np.sum(
                (complete[:, None, :] - centers[None, :, :]) ** 2,
                axis=2,
            )
            new_assignments = np.argmin(distances, axis=1)
            if np.array_equal(new_assignments, assignments):
                break
            assignments = new_assignments
            for state in range(6):
                members = complete[assignments == state]
                if len(members):
                    centers[state] = members.mean(axis=0)
                else:
                    centers[state] = complete[
                        rng.integers(len(complete))
                    ]
        states = np.zeros(len(x), dtype=int)
        states[finite] = assignments
        states[~finite] = rng.integers(6, size=int((~finite).sum()))
        return states

    @staticmethod
    def _transition_counts(states: np.ndarray, k: int) -> np.ndarray:
        counts = np.zeros((k, k), dtype=float)
        np.add.at(counts, (states[:-1], states[1:]), 1.0)
        return counts

    def _canonical_permutation(self, means: np.ndarray) -> np.ndarray:
        # Split the empirical volatility levels, then produce the economic
        # ordering: bullish, neutral, bearish; low volatility before high.
        order_vol = np.argsort(means[:, 1], kind="stable")
        low = order_vol[:3]
        high = order_vol[3:]
        low = low[np.argsort(means[low, 0], kind="stable")]
        high = high[np.argsort(means[high, 0], kind="stable")]
        permutation = np.array(
            [low[2], high[2], low[1], high[1], low[0], high[0]],
            dtype=int,
        )
        return permutation

    def _sample_state_path(
        self,
        x: np.ndarray,
        initial: np.ndarray,
        transition: np.ndarray,
        means: np.ndarray,
        covariances: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        emissions = self._emission_log_density(x, means, covariances)
        emissions[~np.all(np.isfinite(x), axis=1)] = 0.0
        log_transition = np.log(np.maximum(transition, np.finfo(float).tiny))
        log_initial = np.log(np.maximum(initial, np.finfo(float).tiny))

        alpha = np.empty((len(x), 6), dtype=float)
        alpha[0] = log_initial + emissions[0]
        alpha[0] -= logsumexp(alpha[0])
        for time in range(1, len(x)):
            alpha[time] = emissions[time] + logsumexp(
                alpha[time - 1][:, None] + log_transition, axis=0
            )
            alpha[time] -= logsumexp(alpha[time])

        states = np.empty(len(x), dtype=int)
        states[-1] = rng.choice(6, p=np.exp(alpha[-1]))
        for time in range(len(x) - 2, -1, -1):
            conditional = alpha[time] + log_transition[:, states[time + 1]]
            conditional -= logsumexp(conditional)
            states[time] = rng.choice(6, p=np.exp(conditional))
        return states

    def _filter_sequence(
        self,
        x: np.ndarray,
        draw: SixStatePosteriorDraw,
        initial_probability: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probabilities = np.empty((len(x), 6), dtype=float)
        next_day = np.empty_like(probabilities)
        persistence = np.empty(len(x), dtype=float)
        state_probability = np.asarray(initial_probability, dtype=float).copy()
        for index, observation in enumerate(x):
            prior = state_probability
            if np.all(np.isfinite(observation)):
                log_likelihood = self._emission_log_density(
                    observation[None, :],
                    draw.means,
                    draw.covariances,
                )[0]
                posterior = np.log(np.maximum(prior, np.finfo(float).tiny))
                posterior += log_likelihood
                posterior -= logsumexp(posterior)
                state_probability = np.exp(posterior)
            else:
                state_probability = prior
            probabilities[index] = state_probability
            next_day[index] = state_probability @ draw.transition
            persistence[index] = float(
                np.dot(state_probability, np.diag(draw.transition))
            )
            state_probability = next_day[index]
        return probabilities, next_day, persistence

    def _emission_log_density(
        self,
        x: np.ndarray,
        means: np.ndarray,
        covariances: np.ndarray,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        result = np.empty((len(x), 6), dtype=float)
        for state in range(6):
            residual = x - means[state]
            covariance = covariances[state]
            sign, log_determinant = np.linalg.slogdet(covariance)
            if sign <= 0:
                raise RuntimeError("Emission covariance is not positive definite.")
            inverse = np.linalg.inv(covariance)
            squared = np.einsum("ij,jk,ik->i", residual, inverse, residual)
            finite_rows = np.all(np.isfinite(residual), axis=1)
            row = -0.5 * (
                2.0 * np.log(2.0 * np.pi) + log_determinant + squared
            )
            row[~finite_rows] = 0.0
            result[:, state] = row
        return result

    @staticmethod
    def _regularize(covariance: np.ndarray) -> np.ndarray:
        covariance = np.asarray(covariance, dtype=float)
        covariance = (covariance + covariance.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 1e-8)
        return (eigenvectors * eigenvalues) @ eigenvectors.T

    @staticmethod
    def _sample_wishart(
        degrees_of_freedom: float,
        scale: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample Wishart(df, scale) using the Bartlett decomposition."""
        dimension = scale.shape[0]
        if degrees_of_freedom <= dimension - 1:
            raise ValueError("Wishart degrees of freedom must exceed dimension - 1.")
        factor = np.linalg.cholesky(scale)
        barlett = np.zeros((dimension, dimension), dtype=float)
        for row in range(dimension):
            barlett[row, row] = np.sqrt(
                rng.chisquare(degrees_of_freedom - row)
            )
            if row > 0:
                barlett[row, :row] = rng.normal(size=row)
        standard = barlett @ barlett.T
        return factor @ standard @ factor.T

    def _regime_statistics(
        self,
        observations: np.ndarray,
        probabilities: np.ndarray,
    ) -> pd.DataFrame:
        rows: list[dict[str, float | str]] = []
        finite = np.all(np.isfinite(observations), axis=1)
        complete = observations[finite]
        weights = probabilities[finite]
        for state, name in enumerate(REGIME_NAMES):
            state_weights = weights[:, state]
            weight_sum = max(float(state_weights.sum()), np.finfo(float).tiny)
            weighted_mean = state_weights @ complete / weight_sum
            residual = complete - weighted_mean
            weighted_covariance = (
                residual.T @ (residual * state_weights[:, None])
            ) / weight_sum
            rows.append(
                {
                    "regime": name,
                    "posterior_mean_return": float(self._state_means[state, 0]),
                    "posterior_mean_realized_volatility": float(
                        self._state_means[state, 1]
                    ),
                    "weighted_mean_return": float(weighted_mean[0]),
                    "weighted_mean_realized_volatility": float(weighted_mean[1]),
                    "posterior_return_variance": float(
                        self._state_covariances[state, 0, 0]
                    ),
                    "posterior_volatility_variance": float(
                        self._state_covariances[state, 1, 1]
                    ),
                    "weighted_observation_variance": float(
                        weighted_covariance[0, 0] + weighted_covariance[1, 1]
                    ),
                    "posterior_occupancy": float(state_weights.mean()),
                    "expected_duration_observations": float(
                        1.0 / max(1.0 - self._transition[state, state], 1e-12)
                    ),
                }
            )
        return pd.DataFrame(rows)
