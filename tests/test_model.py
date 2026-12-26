from datetime import timedelta
import json
from types import SimpleNamespace

import jdatetime
import numpy as np
import pandas as pd
import pytest

from src.data.jalali_dates import audit_jalali_dates, require_valid_jalali_dates
from src.data.neon_postgres import (
    NeonConfig,
    SourceTable,
    _EXPECTED_COLUMNS,
    _normalize_history,
    load_symbol_history,
)
from src.evaluation.diagnostics import convergence_diagnostics
from src.inference.gaussian_hmm import BayesianGaussianHMM, PosteriorDraw
from src.inference.garch_hmm import GARCHGaussianHMM
from src.preprocessing.market_quality import apply_verified_interruptions
from src.preprocessing.returns import prepare_returns


def test_missing_closes_preserve_rows_and_mask_affected_returns():
    history = pd.DataFrame(
        {
            "date": ["1404-01-01", "1404-01-02", "1404-01-03", "1404-01-04"],
            "close": [100.0, np.nan, 110.0, 121.0],
        }
    )
    prepared = prepare_returns(history)

    assert len(prepared) == len(history)
    assert prepared["log_return"].isna().tolist() == [True, True, True, False]
    assert prepared.loc[3, "log_return"] == pytest.approx(np.log(1.1))


def test_log_returns_follow_price_order_without_lookahead():
    history = pd.DataFrame(
        {
            "date": ["1404-01-01", "1404-01-02", "1404-01-03", "1404-01-04"],
            "close": [100, 110, 99, 108.9],
        }
    )
    prepared = prepare_returns(history)
    assert pd.isna(prepared.loc[0, "log_return"])
    assert prepared.loc[1, "log_return"] == pytest.approx(np.log(1.1))
    assert prepared.loc[2, "log_return"] == pytest.approx(np.log(0.9))
    assert prepared.loc[3, "date"] == "1404-01-04"


def test_jalali_validation_accepts_1402_04_31_and_reports_invalid_day():
    assert audit_jalali_dates(["1402-04-31"]).empty
    issues = audit_jalali_dates(["1402-12-30"])
    assert issues["date"].tolist() == ["1402-12-30"]
    with pytest.raises(ValueError, match="invalid Jalali date"):
        require_valid_jalali_dates(["1402-12-30"])


def test_verified_interruptions_mask_emissions_without_dropping_dates(tmp_path):
    history = pd.DataFrame(
        {
            "date": [
                "1402-01-01",
                "1402-01-02",
                "1402-01-03",
                "1402-01-04",
                "1402-01-05",
                "1402-01-06",
                "1402-01-07",
            ],
            "close": [100, 100, 110, 110, 121, 121, 133.1],
            "volume": [0, 0, 1, 0, 1, 0, 1],
            "trade_count": [0, 0, 1, 0, 1, 0, 1],
        }
    )
    verifications = tmp_path / "verified.csv"
    pd.DataFrame(
        {
            "date": ["1402-01-02"],
            "reason": ["Verified exchange interruption"],
            "evidence": ["exchange notice 123"],
        }
    ).to_csv(verifications, index=False)

    data = apply_verified_interruptions(history, verifications)

    assert len(data) == len(history)
    assert data.loc[1, "market_interruption_verified"]
    assert np.isnan(data.loc[1, "model_log_return"])
    assert data.loc[1, "no_trade_zero_candidate"]
    assert data.loc[3, "zero_return"]
    assert not data.loc[3, "market_interruption_verified"]
    assert data.loc[3, "no_trade_zero_candidate"]


def test_verified_interruption_requires_zero_return_and_evidence(tmp_path):
    history = pd.DataFrame(
        {"date": ["1402-01-01", "1402-01-02"], "close": [100, 110]}
    )
    verifications = tmp_path / "verified.csv"
    pd.DataFrame(
        {
            "date": ["1402-01-02"],
            "reason": ["Interruption"],
            "evidence": ["Notice"],
        }
    ).to_csv(verifications, index=False)
    with pytest.raises(ValueError, match="Only zero-return observations"):
        apply_verified_interruptions(history, verifications)


def test_neon_rows_match_the_previous_engine_input_shape_and_types():
    rows = [
        (
            "اهرم",
            "1400-09-29",
            10000,
            0,
            0.0,
            10000,
            9900,
            10100,
            10000,
            500,
            5000000,
            20,
        ),
        (
            "اهرم",
            "1400-09-30",
            10100,
            100,
            1.0,
            10100,
            10000,
            10200,
            10000,
            600,
            6060000,
            25,
        ),
    ]

    history = _normalize_history(rows, "اهرم")

    assert history.columns.tolist() == _EXPECTED_COLUMNS
    assert history["date"].tolist() == ["1400-09-29", "1400-09-30"]
    assert history["close"].tolist() == [10000, 10100]
    assert pd.api.types.is_numeric_dtype(history["close"])
    assert pd.api.types.is_numeric_dtype(history["pcp"])
    prepared = prepare_returns(history)
    assert prepared["log_return"].iloc[-1] == pytest.approx(
        np.log(10100 / 10000)
    )


def test_neon_config_requires_credentials_without_showing_values(monkeypatch):
    for name in (
        "NEON_HOST",
        "NEON_DATABASE",
        "NEON_USER",
        "NEON_PASSWORD",
        "NEON_PORT",
        "NEON_SSLMODE",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(RuntimeError, match="NEON_HOST.*NEON_USER.*NEON_PASSWORD"):
        NeonConfig.from_environment()


def test_neon_loader_uses_ssl_and_parameterized_symbol_query(monkeypatch):
    row = (
        "اهرم",
        "1400-09-29",
        10000,
        0,
        0.0,
        10000,
        9900,
        10100,
        10000,
        500,
        5000000,
        20,
    )
    executed = {}

    class Cursor:
        description = [type("Column", (), {"name": name}) for name in _EXPECTED_COLUMNS]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, query, parameters):
            executed["query"] = query
            executed["parameters"] = parameters

        def fetchall(self):
            return [row]

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return Cursor()

    def connect(**kwargs):
        executed["connection"] = kwargs
        return Connection()

    monkeypatch.setattr("src.data.neon_postgres.psycopg.connect", connect)
    config = NeonConfig(
        host="example.neon.tech",
        username="user",
        password="not-logged",
    )
    history, source = load_symbol_history(config, "اهرم")

    assert executed["parameters"] == ("اهرم",)
    assert "ORDER BY trade_date_jalali ASC" in executed["query"]
    assert executed["connection"]["sslmode"] == "require"
    assert executed["connection"]["dbname"] == "neondb"
    assert history.columns.tolist() == _EXPECTED_COLUMNS
    assert source.schema == "market"
    assert source.table == "daily_prices"


def test_gibbs_hmm_probabilities_and_transitions_are_normalized():
    rng = np.random.default_rng(42)
    observations = np.concatenate(
        (
            rng.normal(-0.02, 0.01, 50),
            rng.normal(0.0, 0.01, 50),
            rng.normal(0.02, 0.01, 50),
        )
    )
    model = BayesianGaussianHMM(iterations=50, burn_in=20, chains=2, seed=7).fit(
        observations
    )
    result = model.predict(observations, np.array([0.0, 0.015]))
    extended_result = model.predict(
        observations, np.array([0.0, 0.015, -0.02])
    )

    assert np.all(np.diff(model._state_means) >= 0)
    assert np.allclose(result.train_probabilities.sum(axis=1), 1.0)
    assert np.allclose(result.future_probabilities.sum(axis=1), 1.0)
    assert np.allclose(result.train_filtered_probabilities.sum(axis=1), 1.0)
    assert np.allclose(result.future_filtered_probabilities.sum(axis=1), 1.0)
    assert np.allclose(result.train_next_day_probabilities.sum(axis=1), 1.0)
    assert np.allclose(result.future_next_day_probabilities.sum(axis=1), 1.0)
    assert np.all((result.train_regime_persistence_probability >= 0.0))
    assert np.all((result.train_regime_persistence_probability <= 1.0))
    assert np.all((result.future_regime_persistence_probability >= 0.0))
    assert np.all((result.future_regime_persistence_probability <= 1.0))
    expected_train_filtered = []
    expected_train_next = []
    expected_train_persistence = []
    expected_future_next = []
    expected_future_persistence = []
    for draw in result.draws:
        filtered, next_day, persistence, *_ = model._filter_sequence(
            observations, draw, draw.initial
        )
        expected_train_filtered.append(filtered)
        expected_train_next.append(next_day)
        expected_train_persistence.append(persistence)
        _, future_next, future_persistence, *_ = model._filter_future(
            np.array([0.0, 0.015]), draw, next_day[-1]
        )
        expected_future_next.append(future_next)
        expected_future_persistence.append(future_persistence)
    assert np.allclose(
        result.train_filtered_probabilities, np.mean(expected_train_filtered, axis=0)
    )
    assert np.allclose(
        result.train_next_day_probabilities, np.mean(expected_train_next, axis=0)
    )
    assert np.allclose(
        result.train_regime_persistence_probability,
        np.mean(expected_train_persistence, axis=0),
    )
    assert np.allclose(
        result.future_next_day_probabilities, np.mean(expected_future_next, axis=0)
    )
    assert np.allclose(
        result.future_regime_persistence_probability,
        np.mean(expected_future_persistence, axis=0),
    )
    assert np.allclose(
        result.future_probabilities, extended_result.future_probabilities[:2]
    )
    assert np.allclose(
        result.train_next_day_probabilities[-1],
        extended_result.train_next_day_probabilities[-1],
    )
    changed_later_observation = model.predict(
        observations, np.array([0.0, 10.0])
    )
    assert np.allclose(
        result.future_next_day_probabilities[0],
        changed_later_observation.future_next_day_probabilities[0],
    )
    changed_first_observation = model.predict(
        observations, np.array([10.0, 0.015])
    )
    assert np.allclose(
        result.train_next_day_probabilities[-1],
        changed_first_observation.train_next_day_probabilities[-1],
    )
    assert not np.allclose(
        result.future_probabilities[0],
        changed_first_observation.future_probabilities[0],
    )
    assert np.allclose(result.transition_matrix.sum(axis=1), 1.0)
    assert list(result.regime_statistics["regime"]) == [
        "Bearish",
        "Neutral",
        "Bullish",
    ]


def test_filter_forecast_and_persistence_use_filtered_state_and_draw_transition():
    model = BayesianGaussianHMM(iterations=10, burn_in=2, chains=2)
    transition = np.array(
        [[0.8, 0.15, 0.05], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]]
    )
    draw = PosteriorDraw(
        means=np.array([-1.0, 0.0, 1.0]),
        variances=np.array([0.5, 0.5, 0.5]),
        transition=transition,
        initial=np.array([0.2, 0.3, 0.5]),
        states=np.array([1]),
    )
    initial_probability = np.array([0.2, 0.3, 0.5])
    filtered, next_day, persistence, *_ = model._filter_future(
        np.array([0.8, np.nan]), draw, initial_probability
    )
    likelihood = np.exp(
        model._emission_log_density(
            np.array([0.8]), draw.means, draw.variances
        )[0]
    )
    expected_filtered = initial_probability * likelihood
    expected_filtered /= expected_filtered.sum()

    assert np.allclose(filtered[0], expected_filtered)
    assert np.allclose(next_day[0], expected_filtered @ transition)
    assert persistence[0] == pytest.approx(
        np.dot(expected_filtered, np.diag(transition))
    )
    assert np.allclose(filtered[1], next_day[0])
    assert np.allclose(next_day.sum(axis=1), 1.0)
    assert np.all((persistence >= 0.0) & (persistence <= 1.0))


def test_ffbs_state_marginals_match_exact_enumeration():
    model = BayesianGaussianHMM(iterations=10, burn_in=2, chains=2)
    observations = np.array([-0.2, 0.6])
    initial = np.array([0.5, 0.3, 0.2])
    transition = np.array(
        [[0.8, 0.15, 0.05], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]]
    )
    means = np.array([-0.1, 0.2, 0.5])
    variances = np.array([0.4, 0.5, 0.7])
    paths = np.array(
        [
            model._sample_state_path(
                observations,
                initial,
                transition,
                means,
                variances,
                np.random.default_rng(seed),
            )
            for seed in range(6000)
        ]
    )

    log_emissions = model._emission_log_density(observations, means, variances)
    path_weights = np.zeros((3, 3))
    for first_state in range(3):
        for second_state in range(3):
            path_weights[first_state, second_state] = (
                initial[first_state]
                * np.exp(log_emissions[0, first_state])
                * transition[first_state, second_state]
                * np.exp(log_emissions[1, second_state])
            )
    expected_second_state_one = path_weights[:, 1].sum() / path_weights.sum()
    observed_second_state_one = float(np.mean(paths[:, 1] == 1))

    assert abs(observed_second_state_one - expected_second_state_one) < 0.025


def test_gaussian_emissions_support_missing_times_without_dropping_transitions():
    rng = np.random.default_rng(16)
    observations = rng.normal(0.0, 0.01, 60)
    observations[30] = 0.25
    observations[10] = np.nan
    model = BayesianGaussianHMM(
        iterations=40, burn_in=15, chains=2, seed=3
    ).fit(observations)
    result = model.predict(observations, np.array([np.nan, 0.02]))

    assert all(len(draw.states) == len(observations) for draw in result.draws)
    assert np.isnan(result.future_log_predictive_density[0])
    assert np.isfinite(result.future_log_predictive_density[1])
    assert np.allclose(result.future_probabilities.sum(axis=1), 1.0)


def test_convergence_diagnostics_return_each_sampled_parameter():
    rows = []
    rng = np.random.default_rng(9)
    for chain in range(2):
        for iteration, value in enumerate(rng.normal(size=120)):
            rows.append(
                {
                    "chain": chain,
                    "iteration": iteration,
                    "mean_bearish": value,
                }
            )
    diagnostics = convergence_diagnostics(pd.DataFrame(rows))
    assert diagnostics.loc[0, "parameter"] == "mean_bearish"
    assert diagnostics.loc[0, "ess_bulk"] > 0
    assert diagnostics.loc[0, "draws_per_chain"] == 120


def test_garch_t_gaussian_hmm_uses_train_only_parameters_and_filters_future():
    rng = np.random.default_rng(42)
    innovations = rng.standard_t(5, 240)
    returns = np.empty(len(innovations))
    variance = 0.0002
    previous_return = 0.0
    for index, innovation in enumerate(innovations):
        variance = 0.000002 + 0.35 * previous_return**2 + 0.63 * variance
        previous_return = np.sqrt(variance) * innovation
        returns[index] = previous_return
    training = returns[:180]
    future = returns[180:]
    training[25] = np.nan
    future[3] = np.nan
    altered_future = future.copy()
    altered_future[0] += 0.03
    model_a = GARCHGaussianHMM(iterations=30, burn_in=10, chains=2, seed=3)
    model_b = GARCHGaussianHMM(iterations=30, burn_in=10, chains=2, seed=3)
    result_a = model_a.fit_predict(training, future)
    result_b = model_b.fit_predict(training, altered_future)

    assert result_a.garch_diagnostics["fit_sample"] == "finite training returns only"
    assert result_a.garch_diagnostics["training_observation_count"] == len(training) - 1
    assert result_a.garch_diagnostics["convergence_flag"] == 0
    assert result_a.garch_diagnostics["optimizer_success"]
    assert result_a.garch_diagnostics["training_standardized_residual_diagnostics"][
        "arch_lm_pvalue"
    ] >= 0
    assert result_a.future_conditional_volatility[0] == pytest.approx(
        result_b.future_conditional_volatility[0]
    )
    assert result_a.future_conditional_volatility[1] != pytest.approx(
        result_b.future_conditional_volatility[1]
    )
    assert result_a.garch_diagnostics["omega"] == pytest.approx(
        result_b.garch_diagnostics["omega"]
    )
    assert np.allclose(model_a.hmm._state_means, model_b.hmm._state_means)
    assert np.isnan(result_a.training_standardized_returns[25])
    assert np.isnan(result_a.future_standardized_returns[3])
    scored = np.isfinite(future)
    assert np.isfinite(result_a.future_log_predictive_density[scored]).all()
    assert np.isnan(result_a.future_log_predictive_density[~scored]).all()
    assert np.all(result_a.future_predictive_variance > 0)
    assert np.allclose(
        result_a.hmm_result.future_probabilities.sum(axis=1), 1.0
    )


def test_main_runs_selected_model_and_writes_out_of_sample_report(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(2026)
    innovations = rng.standard_t(7, 180)
    returns = np.empty(len(innovations))
    variance = 0.00015
    previous_return = 0.0
    for index, innovation in enumerate(innovations):
        variance = 0.000003 + 0.25 * previous_return**2 + 0.7 * variance
        previous_return = np.sqrt(variance) * innovation
        returns[index] = previous_return
    history = pd.DataFrame(
        {
            "date": [
                (jdatetime.date(1402, 1, 1) + timedelta(days=index)).strftime(
                    "%Y-%m-%d"
                )
                for index in range(len(returns))
            ],
            "close": 10_000 * np.exp(np.cumsum(returns)),
        }
    )
    source = SourceTable(
        database="neondb",
        schema="market",
        table="daily_prices",
        driver="psycopg test",
        host="localhost",
    )
    arguments = SimpleNamespace(
        symbol="اهرم",
        train_fraction=0.8,
        iterations=20,
        burn_in=5,
        chains=2,
        thin=1,
        seed=17,
        output_dir=tmp_path,
    )

    import main as engine_main

    monkeypatch.setattr(
        engine_main.NeonConfig,
        "from_environment",
        classmethod(lambda cls: object()),
    )
    monkeypatch.setattr(
        engine_main,
        "load_symbol_history",
        lambda config, symbol: (history, source),
    )
    monkeypatch.setattr(engine_main, "parse_args", lambda: arguments)

    engine_main.main()

    report = json.loads(
        (tmp_path / "diagnostics" / "model_report.json").read_text(
            encoding="utf-8"
        )
    )
    daily = pd.read_csv(tmp_path / "results" / "daily_regimes.csv")
    assert (
        report["model"]["name"]
        == "GARCH(1,1)-t + Bayesian three-state Gaussian HMM"
    )
    assert report["garch_diagnostics"]["convergence_flag"] == 0
    assert report["out_of_sample_metrics"]["n_observed"] > 0
    assert len(report["hmm_convergence"]["parameters"]) > 0
    assert {
        "garch_conditional_volatility",
        "prob_bearish",
        "one_step_log_predictive_density",
        "filtered_prob_bearish",
        "filtered_prob_neutral",
        "filtered_prob_bullish",
        "next_day_prob_bearish",
        "next_day_prob_neutral",
        "next_day_prob_bullish",
        "next_day_predicted_regime",
        "regime_persistence_probability",
    } <= set(daily.columns)
    next_day_columns = [
        "next_day_prob_bearish",
        "next_day_prob_neutral",
        "next_day_prob_bullish",
    ]
    assert np.allclose(daily[next_day_columns].dropna().sum(axis=1), 1.0)
    assert daily["regime_persistence_probability"].dropna().between(0.0, 1.0).all()
    forecast_rows = daily.loc[daily[next_day_columns].notna().all(axis=1)]
    expected_regimes = np.asarray(["Bearish", "Neutral", "Bullish"])[
        forecast_rows[next_day_columns].to_numpy().argmax(axis=1)
    ]
    assert np.array_equal(
        forecast_rows["next_day_predicted_regime"].to_numpy(), expected_regimes
    )
