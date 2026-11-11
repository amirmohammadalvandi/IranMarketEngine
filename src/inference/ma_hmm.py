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


@dataclass
class PosteriorDraw:
    means: np.ndarray
    variances: np.ndarray
    transition: np.ndarray
    initial: np.ndarray
    states: np.ndarray


@dataclass
class MAHMMResult:
    transition_matrix: pd.DataFrame
    regime_statistics: pd.DataFrame
    separation_sds: float
    train_probabilities: np.ndarray
    future_probabilities: np.ndarray
    draws: list[PosteriorDraw]


class BayesianMAHMM:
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

    def fit(self, observations: np.ndarray) -> "BayesianMAHMM":
        y = np.asarray(observations, dtype=float)
        if y.ndim != 1 or len(y) < 30 or not np.isfinite(y).all():
            raise ValueError("Training observations must be a finite 1-D series of length >= 30.")
        if np.ptp(y) <= np.finfo(float).eps:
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
    ) -> MAHMMResult:
        if not self._pooled_draws:
            raise RuntimeError("Call fit before predict.")
        train = np.asarray(train_observations, dtype=float)
        future = np.asarray(future_observations, dtype=float)
        if len(train) != len(self._pooled_draws[0].states):
            raise ValueError("Training observations differ from the fitted training series.")
        if not np.isfinite(future).all():
            raise ValueError("Future observations must be finite.")

        train_probabilities = np.zeros((len(train), self.n_states), dtype=float)
        future_probabilities = np.zeros((len(future), self.n_states), dtype=float)
        for draw in self._pooled_draws:
            train_probabilities[np.arange(len(train)), draw.states] += 1.0
            if len(future):
                future_probabilities += self._filter_future(future, draw)
        train_probabilities /= len(self._pooled_draws)
        if len(future):
            future_probabilities /= len(self._pooled_draws)

        transition = pd.DataFrame(
            self._transition, index=REGIME_NAMES, columns=REGIME_NAMES
        )
        statistics = self._regime_statistics(
            train, future, train_probabilities, future_probabilities
        )
        return MAHMMResult(
            transition_matrix=transition,
            regime_statistics=statistics,
            separation_sds=self._separation_sds(),
            train_probabilities=train_probabilities,
            future_probabilities=future_probabilities,
            draws=self._pooled_draws,
        )

    def _run_chain(
        self, y: np.ndarray, chain_index: int
    ) -> tuple[list[PosteriorDraw], list[dict[str, float | int]]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, chain_index]))
        k = self.n_states
        scale = max(float(np.std(y)), 1e-8)
        quantile_cuts = np.quantile(y, [1.0 / 3.0, 2.0 / 3.0])
        states = np.digitize(y, quantile_cuts).astype(int)
        means = np.array([np.mean(y[states == state]) for state in range(k)])
        variances = np.array(
            [
                max(float(np.var(y[states == state])), scale**2 * 0.05, 1e-12)
                for state in range(k)
            ]
        )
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
        prior_mean = float(np.median(y))
        prior_strength = 0.1
        prior_shape = 2.5
        prior_scale = max(float(np.var(y)) * (prior_shape - 1.0), 1e-12)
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
                assigned = y[states == state]
                count = len(assigned)
                if count == 0:
                    variance = 1.0 / rng.gamma(prior_shape, 1.0 / prior_scale)
                    means[state] = rng.normal(prior_mean, np.sqrt(variance / prior_strength))
                    variances[state] = variance
                    continue
                sample_mean = float(np.mean(assigned))
                centered_sum = float(np.sum((assigned - sample_mean) ** 2))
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
        log_emissions = -0.5 * (
            np.log(2.0 * np.pi * variances)[None, :]
            + (y[:, None] - means[None, :]) ** 2 / variances[None, :]
        )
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

    def _filter_future(self, observations: np.ndarray, draw: PosteriorDraw) -> np.ndarray:
        probabilities = np.empty((len(observations), self.n_states), dtype=float)
        state_probability = np.zeros(self.n_states, dtype=float)
        state_probability[draw.states[-1]] = 1.0
        for index, observation in enumerate(observations):
            prior = state_probability @ draw.transition
            log_likelihood = -0.5 * (
                np.log(2.0 * np.pi * draw.variances)
                + (observation - draw.means) ** 2 / draw.variances
            )
            log_posterior = np.log(np.maximum(prior, np.finfo(float).tiny)) + log_likelihood
            log_posterior -= _logsumexp(log_posterior)
            state_probability = np.exp(log_posterior)
            probabilities[index] = state_probability
        return probabilities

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
            weights = probabilities[:, state]
            weight_sum = max(float(weights.sum()), np.finfo(float).tiny)
            mean = float(np.dot(weights, observations) / weight_sum)
            variance = float(np.dot(weights, (observations - mean) ** 2) / weight_sum)
            rows.append(
                {
                    "regime": regime,
                    "posterior_mean_ma_log_return": float(self._state_means[state]),
                    "posterior_variance_ma_log_return": float(self._state_variances[state]),
                    "weighted_mean_ma_log_return": mean,
                    "weighted_variance_ma_log_return": variance,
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
                    (self._state_variances[left] + self._state_variances[right]) / 2.0
                )
                distances.append(
                    abs(self._state_means[left] - self._state_means[right])
                    / max(float(pooled_sd), np.finfo(float).tiny)
                )
        return float(np.mean(distances))
