from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd


REGIME_NAMES = ("Bearish", "Neutral", "Bullish")
LOGGER = logging.getLogger(__name__)


def _logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    result = maximum + np.log(np.exp(values - maximum).sum(axis=axis, keepdims=True))
    if axis is None:
        return np.asarray(result.squeeze())
    return np.squeeze(result, axis=axis)


def _logmeanexp(values: np.ndarray, axis: int) -> np.ndarray:
    return _logsumexp(values, axis=axis) - np.log(values.shape[axis])


@dataclass
class PosteriorDraw:
    means: np.ndarray
    variances: np.ndarray
    transition: np.ndarray
    initial: np.ndarray
    states: np.ndarray


@dataclass
class GaussianHMMResult:
    transition_matrix: pd.DataFrame
    regime_statistics: pd.DataFrame
    separation_sds: float
    train_probabilities: np.ndarray
    future_probabilities: np.ndarray
    train_filtered_probabilities: np.ndarray
    future_filtered_probabilities: np.ndarray
    train_next_day_probabilities: np.ndarray
    future_next_day_probabilities: np.ndarray
    train_regime_persistence_probability: np.ndarray
    future_regime_persistence_probability: np.ndarray
    future_log_predictive_density: np.ndarray
    future_predictive_mean: np.ndarray
    future_predictive_variance: np.ndarray
    draws: list[PosteriorDraw]


class BayesianGaussianHMM:
    def __init__(
        self,
        n_states: int = 3,
        iterations: int = 500,
        burn_in: int = 200,
        chains: int = 4,
        thin: int = 1,
        seed: int = 2026,
    ) -> None:
        if n_states != 3:
            raise ValueError("This application uses exactly three market regimes.")
        if chains < 2:
            raise ValueError("At least two independent MCMC chains are required.")
        if iterations <= burn_in or burn_in < 0 or thin < 1:
            raise ValueError("Require iterations > burn_in >= 0 and thin >= 1.")
        self.n_states = n_states
        self.iterations = iterations
        self.burn_in = burn_in
        self.chains = chains
        self.thin = thin
        self.seed = seed
        self._posterior_draws: list[list[PosteriorDraw]] = []
        self.traces = pd.DataFrame()
        self._pooled_draws: list[PosteriorDraw] = []
        self._state_means = np.empty(n_states)
        self._state_variances = np.empty(n_states)
        self._transition = np.empty((n_states, n_states))

    def fit(self, observations: np.ndarray) -> "BayesianGaussianHMM":
        y = np.asarray(observations, dtype=float)
        if y.ndim != 1 or np.isinf(y).any():
            raise ValueError("Training observations must be 1-D and contain no infinities.")
        observed = y[np.isfinite(y)]
        if len(observed) < 30:
            raise ValueError(
                "Training observations must contain at least 30 finite values."
            )
        if np.ptp(observed) <= np.finfo(float).eps:
            raise ValueError("Training observations have no variation.")

        self._posterior_draws = []
        trace_rows: list[dict[str, float | int]] = []
        for chain_index in range(self.chains):
            LOGGER.info(
                "Starting MCMC chain %d/%d (%d iterations)",
                chain_index + 1,
                self.chains,
                self.iterations,
            )
            draws, chain_traces = self._run_chain(y, chain_index)
            self._posterior_draws.append(draws)
            trace_rows.extend(chain_traces)
            LOGGER.info(
                "Completed MCMC chain %d/%d (%d retained draws)",
                chain_index + 1,
                self.chains,
                len(draws),
            )
        self.traces = pd.DataFrame(trace_rows)
        self._pooled_draws = [
            draw for chain_draws in self._posterior_draws for draw in chain_draws
        ]
        self._state_means = np.mean(
            [draw.means for draw in self._pooled_draws], axis=0
        )
        self._state_variances = np.mean(
            [draw.variances for draw in self._pooled_draws], axis=0
        )
        self._transition = np.mean(
            [draw.transition for draw in self._pooled_draws], axis=0
        )
        return self

    def predict(
        self, train_observations: np.ndarray, future_observations: np.ndarray
    ) -> GaussianHMMResult:
        if not self._pooled_draws:
            raise RuntimeError("Call fit before predict.")
        train = np.asarray(train_observations, dtype=float)
        future = np.asarray(future_observations, dtype=float)
        if len(train) != len(self._pooled_draws[0].states):
            raise ValueError("Training observations differ from the fitted training series.")
        if np.isinf(train).any() or np.isinf(future).any():
            raise ValueError("Observations may be finite or NaN, but not infinite.")

        train_probabilities = np.zeros((len(train), self.n_states), dtype=float)
        future_probabilities = np.zeros((len(future), self.n_states), dtype=float)
        train_filtered_probabilities = np.zeros_like(train_probabilities)
        future_filtered_probabilities = np.zeros_like(future_probabilities)
        train_next_day_probabilities = np.zeros_like(train_probabilities)
        future_next_day_probabilities = np.zeros_like(future_probabilities)
        train_persistence = np.zeros(len(train), dtype=float)
        future_persistence = np.zeros(len(future), dtype=float)
        future_scores = np.full((len(self._pooled_draws), len(future)), np.nan)
        future_means = np.zeros_like(future_scores)
        future_variances = np.zeros_like(future_scores)
        for draw_index, draw in enumerate(self._pooled_draws):
            train_probabilities[np.arange(len(train)), draw.states] += 1.0
            (
                draw_train_filtered,
                draw_train_next_day,
                draw_train_persistence,
                _,
                _,
                _,
            ) = self._filter_sequence(train, draw, draw.initial)
            train_filtered_probabilities += draw_train_filtered
            train_next_day_probabilities += draw_train_next_day
            train_persistence += draw_train_persistence
            if len(future):
                (
                    draw_probabilities,
                    draw_next_day_probabilities,
                    draw_persistence,
                    future_scores[draw_index],
                    future_means[draw_index],
                    future_variances[draw_index],
                ) = self._filter_future(
                    future, draw, draw_train_next_day[-1]
                )
                future_probabilities += draw_probabilities
                future_filtered_probabilities += draw_probabilities
                future_next_day_probabilities += draw_next_day_probabilities
                future_persistence += draw_persistence
        train_probabilities /= len(self._pooled_draws)
        train_filtered_probabilities /= len(self._pooled_draws)
        train_next_day_probabilities /= len(self._pooled_draws)
        train_persistence /= len(self._pooled_draws)
        if len(future):
            future_probabilities /= len(self._pooled_draws)
            future_filtered_probabilities /= len(self._pooled_draws)
            future_next_day_probabilities /= len(self._pooled_draws)
            future_persistence /= len(self._pooled_draws)

        transition = pd.DataFrame(
            self._transition, index=REGIME_NAMES, columns=REGIME_NAMES
        )
        statistics = self._regime_statistics(
            train, future, train_probabilities, future_probabilities
        )
        return GaussianHMMResult(
            transition_matrix=transition,
            regime_statistics=statistics,
            separation_sds=self._separation_sds(),
            train_probabilities=train_probabilities,
            future_probabilities=future_probabilities,
            train_filtered_probabilities=train_filtered_probabilities,
            future_filtered_probabilities=future_filtered_probabilities,
            train_next_day_probabilities=train_next_day_probabilities,
            future_next_day_probabilities=future_next_day_probabilities,
            train_regime_persistence_probability=train_persistence,
            future_regime_persistence_probability=future_persistence,
            future_log_predictive_density=_logmeanexp(future_scores, axis=0),
            future_predictive_mean=future_means.mean(axis=0),
            future_predictive_variance=(
                future_variances + future_means**2
            ).mean(axis=0)
            - future_means.mean(axis=0) ** 2,
            draws=self._pooled_draws,
        )

    def _run_chain(
        self, y: np.ndarray, chain_index: int
    ) -> tuple[list[PosteriorDraw], list[dict[str, float | int]]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, chain_index]))
        k = self.n_states
        observed_mask = np.isfinite(y)
        observed = y[observed_mask]
        scale = max(float(np.std(observed)), 1e-8)
        sorted_indices = np.argsort(observed, kind="stable")
        observed_states = np.empty(len(observed), dtype=int)
        observed_states[sorted_indices] = np.minimum(
            np.arange(len(observed)) * k // len(observed), k - 1
        )
        states = np.zeros(len(y), dtype=int)
        states[observed_mask] = observed_states
        means = np.array(
            [np.mean(observed[observed_states == state]) for state in range(k)]
        )
        variances = np.array(
            [
                max(
                    float(np.var(observed[observed_states == state])),
                    scale**2 * 0.05,
                    1e-12,
                )
                for state in range(k)
            ]
        )
        means += rng.normal(0.0, 0.1 * scale, size=k)
        states[~observed_mask] = rng.integers(k, size=int((~observed_mask).sum()))
        transition_prior = np.ones((k, k))
        np.fill_diagonal(transition_prior, 10.0)
        transition_counts = np.zeros((k, k), dtype=float)
        np.add.at(transition_counts, (states[:-1], states[1:]), 1.0)
        transition = np.vstack(
            [
                rng.dirichlet(transition_prior[state] + transition_counts[state])
                for state in range(k)
            ]
        )
        initial = rng.dirichlet(np.bincount([states[0]], minlength=k) + 1.0)
        prior_mean = float(np.median(observed))
        prior_strength = 0.1
        prior_shape = 2.5
        prior_scale = max(float(np.var(observed)) * (prior_shape - 1.0), 1e-12)
        draws: list[PosteriorDraw] = []
        traces: list[dict[str, float | int]] = []

        for iteration in range(self.iterations):
            states = self._sample_state_path(y, initial, transition, means, variances, rng)
            initial_counts = np.bincount([states[0]], minlength=k)
            initial = rng.dirichlet(initial_counts + 1.0)
            transition_counts = np.zeros((k, k), dtype=float)
            np.add.at(transition_counts, (states[:-1], states[1:]), 1.0)
            transition = np.vstack(
                [
                    rng.dirichlet(transition_prior[index] + transition_counts[index])
                    for index in range(k)
                ]
            )

            for state in range(k):
                assigned_mask = observed_mask & (states == state)
                assigned = y[assigned_mask]
                count = len(assigned)
                if count == 0:
                    variance = 1.0 / rng.gamma(prior_shape, 1.0 / prior_scale)
                    means[state] = rng.normal(prior_mean, np.sqrt(variance / prior_strength))
                    variances[state] = variance
                    continue
                sample_mean = float(np.mean(assigned))
                centered_sum = float(
                    np.sum((assigned - sample_mean) ** 2)
                )
                posterior_strength = prior_strength + count
                posterior_mean = (
                    prior_strength * prior_mean + count * sample_mean
                ) / posterior_strength
                posterior_shape = prior_shape + count / 2.0
                posterior_scale = (
                    prior_scale
                    + 0.5 * centered_sum
                    + prior_strength
                    * count
                    * (sample_mean - prior_mean) ** 2
                    / (2.0 * posterior_strength)
                )
                variance = 1.0 / rng.gamma(posterior_shape, 1.0 / posterior_scale)
                means[state] = rng.normal(
                    posterior_mean, np.sqrt(variance / posterior_strength)
                )
                variances[state] = variance

            order = np.argsort(means)
            inverse_order = np.empty(k, dtype=int)
            inverse_order[order] = np.arange(k)
            means = means[order]
            variances = variances[order]
            initial = initial[order]
            transition = transition[order][:, order]
            states = inverse_order[states]

            if iteration >= self.burn_in and (iteration - self.burn_in) % self.thin == 0:
                draw = PosteriorDraw(
                    means=means.copy(),
                    variances=variances.copy(),
                    transition=transition.copy(),
                    initial=initial.copy(),
                    states=states.copy(),
                )
                draws.append(draw)
                trace: dict[str, float | int] = {"chain": chain_index, "iteration": iteration}
                for state, regime in enumerate(REGIME_NAMES):
                    trace[f"mean_{regime.lower()}"] = float(means[state])
                    trace[f"variance_{regime.lower()}"] = float(variances[state])
                    trace[f"p_{regime.lower()}_to_same"] = float(transition[state, state])
                    trace[f"initial_{regime.lower()}"] = float(initial[state])
                    for target, target_regime in enumerate(REGIME_NAMES):
                        trace[
                            f"p_{regime.lower()}_to_{target_regime.lower()}"
                        ] = float(transition[state, target])
                traces.append(trace)

        if len(draws) < 2:
            raise ValueError("Sampler retained fewer than two posterior draws per chain.")
        return draws, traces

    def _sample_state_path(
        self,
        y: np.ndarray,
        initial: np.ndarray,
        transition: np.ndarray,
        means: np.ndarray,
        variances: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        log_emissions = self._emission_log_density(y, means, variances)
        log_emissions[~np.isfinite(y)] = 0.0
        log_transition = np.log(np.maximum(transition, np.finfo(float).tiny))
        log_alpha = np.empty_like(log_emissions)
        log_alpha[0] = np.log(np.maximum(initial, np.finfo(float).tiny)) + log_emissions[0]
        log_alpha[0] -= _logsumexp(log_alpha[0])
        for time in range(1, len(y)):
            log_alpha[time] = log_emissions[time] + _logsumexp(
                log_alpha[time - 1][:, None] + log_transition, axis=0
            )
            log_alpha[time] -= _logsumexp(log_alpha[time])

        states = np.empty(len(y), dtype=int)
        states[-1] = rng.choice(self.n_states, p=np.exp(log_alpha[-1]))
        for time in range(len(y) - 2, -1, -1):
            conditional = log_alpha[time] + log_transition[:, states[time + 1]]
            conditional -= _logsumexp(conditional)
            states[time] = rng.choice(self.n_states, p=np.exp(conditional))
        return states

    def _filter_future(
        self,
        observations: np.ndarray,
        draw: PosteriorDraw,
        initial_probability: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._filter_sequence(observations, draw, initial_probability)

    def _filter_sequence(
        self,
        observations: np.ndarray,
        draw: PosteriorDraw,
        initial_probability: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        probabilities = np.empty((len(observations), self.n_states), dtype=float)
        next_day_probabilities = np.empty_like(probabilities)
        persistence = np.empty(len(observations), dtype=float)
        log_scores = np.full(len(observations), np.nan)
        predictive_means = np.empty(len(observations), dtype=float)
        predictive_variances = np.empty(len(observations), dtype=float)
        state_probability = np.asarray(initial_probability, dtype=float).copy()
        emission_variances = draw.variances
        for index, observation in enumerate(observations):
            prior = state_probability
            predictive_means[index] = float(np.dot(prior, draw.means))
            predictive_variances[index] = float(
                np.dot(
                    prior,
                    emission_variances + (draw.means - predictive_means[index]) ** 2,
                )
            )
            if not np.isfinite(observation):
                state_probability = prior
            else:
                log_likelihood = self._emission_log_density(
                    np.asarray([observation]), draw.means, draw.variances
                )[0]
                log_posterior = (
                    np.log(np.maximum(prior, np.finfo(float).tiny))
                    + log_likelihood
                )
                log_scores[index] = float(_logsumexp(log_posterior))
                log_posterior -= _logsumexp(log_posterior)
                state_probability = np.exp(log_posterior)
            probabilities[index] = state_probability
            next_day_probabilities[index] = state_probability @ draw.transition
            persistence[index] = float(
                np.dot(state_probability, np.diag(draw.transition))
            )
            state_probability = next_day_probabilities[index]
        return (
            probabilities,
            next_day_probabilities,
            persistence,
            log_scores,
            predictive_means,
            predictive_variances,
        )

    def _emission_log_density(
        self, observations: np.ndarray, means: np.ndarray, variances: np.ndarray
    ) -> np.ndarray:
        residual = observations[:, None] - means[None, :]
        return -0.5 * (
            np.log(2.0 * np.pi * variances)[None, :]
            + residual**2 / variances[None, :]
        )

    def _regime_statistics(
        self,
        train: np.ndarray,
        future: np.ndarray,
        train_probabilities: np.ndarray,
        future_probabilities: np.ndarray,
    ) -> pd.DataFrame:
        observations = np.concatenate((train, future))
        probabilities = np.vstack((train_probabilities, future_probabilities))
        rows: list[dict[str, float | str]] = []
        for state, regime in enumerate(REGIME_NAMES):
            observed = np.isfinite(observations)
            weights = probabilities[observed, state]
            state_observations = observations[observed]
            weight_sum = max(float(weights.sum()), np.finfo(float).tiny)
            mean = float(np.dot(weights, state_observations) / weight_sum)
            variance = float(
                np.dot(weights, (state_observations - mean) ** 2) / weight_sum
            )
            rows.append(
                {
                    "regime": regime,
                    "posterior_mean_standardized_return": float(self._state_means[state]),
                    "posterior_variance_standardized_return": float(
                        self._state_variances[state]
                    ),
                    "weighted_mean_standardized_return": mean,
                    "weighted_variance_standardized_return": variance,
                    "posterior_occupancy": float(weights.mean()),
                    "expected_duration_observations": float(
                        1.0 / max(1.0 - self._transition[state, state], 1e-12)
                    ),
                }
            )
        return pd.DataFrame(rows)

    def _separation_sds(self) -> float:
        distances = []
        for left in range(self.n_states):
            for right in range(left + 1, self.n_states):
                pooled_sd = np.sqrt(
                    (
                        self._state_variances[left]
                        + self._state_variances[right]
                    )
                    / 2.0
                )
                distances.append(
                    abs(self._state_means[left] - self._state_means[right])
                    / max(float(pooled_sd), np.finfo(float).tiny)
                )
        return float(np.mean(distances))
