from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.diagnostics import convergence_diagnostics
from src.inference.six_state_hmm import BayesianSixStateGaussianHMM
from src.preprocessing.realized_volatility import (
    ObservationScaler,
    build_observations,
    realized_volatility,
)


def test_realized_volatility_is_backward_looking_and_missing_safe():
    returns = np.array([0.01, -0.02, 0.03, np.nan, 0.04, -0.01])
    rv = realized_volatility(returns, window=3)

    assert np.isnan(rv[:3]).all()
    assert rv[3] == pytest.approx(np.std([0.01, -0.02, 0.03], ddof=0))
    assert np.isnan(rv[4])
    assert np.isnan(rv[5])


def test_observation_scaler_fits_training_only():
    train = np.array([[0.01, 0.1], [0.02, 0.2], [-0.01, 0.15]])
    train = np.vstack([train + np.array([i * 0.001, i * 0.01]) for i in range(15)])
    scaler = ObservationScaler().fit(train)
    test = np.array([[100.0, 100.0]])
    transformed_test = scaler.transform(test)

    assert scaler.mean_.shape == (2,)
    assert scaler.scale_.shape == (2,)
    assert transformed_test.shape == (1, 2)
    assert np.isfinite(transformed_test).all()


def test_six_state_probabilities_transitions_and_covariances_normalized():
    rng = np.random.default_rng(2026)
    observations = np.vstack(
        [
            rng.multivariate_normal(
                mean=[mean_return, mean_vol],
                cov=[[0.02**2, 0.0], [0.0, 0.03**2]],
                size=50,
            )
            for mean_return, mean_vol in [
                (0.02, 0.4), (0.02, 1.2), (0.0, 0.4),
                (0.0, 1.2), (-0.02, 0.4), (-0.02, 1.2),
            ]
        ]
    )
    model = BayesianSixStateGaussianHMM(
        iterations=30, warmup=12, chains=2, seed=2026
    ).fit(observations)
    result = model.predict(observations, observations[:10])

    assert result.transition_matrix.shape == (6, 6)
    assert np.allclose(result.transition_matrix.sum(axis=1), 1.0)
    assert np.allclose(result.train_filtered_probabilities.sum(axis=1), 1.0)
    assert np.allclose(result.future_filtered_probabilities.sum(axis=1), 1.0)
    assert np.allclose(result.train_next_day_probabilities.sum(axis=1), 1.0)
    assert np.allclose(result.future_next_day_probabilities.sum(axis=1), 1.0)
    assert all(
        np.linalg.eigvalsh(covariance).min() > 0
        for draw in result.draws
        for covariance in draw.covariances
    )


def test_ffbs_state_path_matches_exact_six_state_enumeration():
    model = BayesianSixStateGaussianHMM(
        iterations=10, warmup=2, chains=2
    )
    observations = np.array([[0.1, 0.4], [-0.1, 1.0]])
    initial = np.full(6, 1.0 / 6.0)
    transition = np.full((6, 6), 1.0 / 6.0)
    means = np.array(
        [[-0.02, 0.4], [-0.02, 1.2], [0.0, 0.4],
         [0.0, 1.2], [0.02, 0.4], [0.02, 1.2]]
    )
    covariances = np.repeat(np.eye(2)[None, :, :] * 0.05, 6, axis=0)
    paths = np.array(
        [
            model._sample_state_path(
                observations,
                initial,
                transition,
                means,
                covariances,
                np.random.default_rng(seed),
            )
            for seed in range(3000)
        ]
    )

    log_emissions = model._emission_log_density(
        observations, means, covariances
    )
    weights = np.zeros((6, 6))
    for first in range(6):
        for second in range(6):
            weights[first, second] = (
                initial[first]
                * np.exp(log_emissions[0, first])
                * transition[first, second]
                * np.exp(log_emissions[1, second])
            )
    expected = weights.sum(axis=0) / weights.sum()
    observed = np.mean(paths[:, 1, None] == np.arange(6)[None, :], axis=0)
    assert np.max(np.abs(observed - expected)) < 0.03


def test_six_state_sampler_is_reproducible():
    rng = np.random.default_rng(42)
    x = np.vstack(
        (
            rng.normal(-0.02, 0.02, (100, 1)),
            rng.normal(0.02, 0.02, (100, 1)),
        )
    )
    rv = np.abs(rng.normal(0.4, 0.05, (200, 1)))
    observations = np.column_stack((x[:, 0], rv[:, 0]))
    model_a = BayesianSixStateGaussianHMM(
        iterations=20, warmup=8, chains=2, seed=7
    ).fit(observations)
    model_b = BayesianSixStateGaussianHMM(
        iterations=20, warmup=8, chains=2, seed=7
    ).fit(observations)

    assert np.allclose(model_a._state_means, model_b._state_means)
    assert np.allclose(model_a._transition, model_b._transition)


def test_synthetic_six_state_hmm_recovers_volatility_and_return_structure():
    rng = np.random.default_rng(314)
    means = np.array(
        [
            [0.03, 0.35],
            [0.03, 1.25],
            [0.00, 0.35],
            [0.00, 1.25],
            [-0.03, 0.35],
            [-0.03, 1.25],
        ]
    )
    transition = np.full((6, 6), 0.02)
    np.fill_diagonal(transition, 0.90)
    states = np.empty(600, dtype=int)
    states[0] = 2
    observations = np.empty((600, 2), dtype=float)
    observations[0] = rng.multivariate_normal(
        means[states[0]], np.diag([0.0004, 0.04])
    )
    for time in range(1, 600):
        states[time] = rng.choice(6, p=transition[states[time - 1]])
        observations[time] = rng.multivariate_normal(
            means[states[time]], np.diag([0.0004, 0.04])
        )

    model = BayesianSixStateGaussianHMM(
        iterations=50, warmup=20, chains=2, seed=99
    ).fit(observations)
    posterior_means = model._state_means

    assert np.mean(posterior_means[0::2, 1]) < np.mean(
        posterior_means[1::2, 1]
    )
    assert posterior_means[0, 0] > posterior_means[4, 0]
    assert posterior_means[1, 0] > posterior_means[5, 0]


def test_convergence_diagnostics_handle_six_state_trace():
    rows = []
    rng = np.random.default_rng(9)
    for chain in range(2):
        for iteration in range(80):
            rows.append(
                {
                    "chain": chain,
                    "iteration": iteration,
                    "mean_0_return": rng.normal(),
                    "p_0_to_0": rng.uniform(0.7, 0.9),
                }
            )
    diagnostics = convergence_diagnostics(pd.DataFrame(rows))
    assert set(diagnostics["parameter"]) == {
        "mean_0_return",
        "p_0_to_0",
    }
