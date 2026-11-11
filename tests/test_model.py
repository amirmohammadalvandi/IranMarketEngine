import numpy as np
import pandas as pd
import pytest

from src.data.neon_postgres import (
    NeonConfig,
    _EXPECTED_COLUMNS,
    _normalize_history,
    load_symbol_history,
)
from src.evaluation.diagnostics import convergence_diagnostics
from src.inference.ma_hmm import BayesianMAHMM
from src.preprocessing.returns import prepare_returns


def test_trailing_moving_average_uses_only_current_and_past_returns():
    history = pd.DataFrame(
        {
            "date": ["1404-01-01", "1404-01-02", "1404-01-03", "1404-01-04"],
            "close": [100, 110, 99, 108.9],
        }
    )
    prepared = prepare_returns(history, window=2)
    expected = (np.log(1.1) + np.log(0.9)) / 2
    assert np.isnan(prepared.loc[1, "ma_log_return"])
    assert prepared.loc[2, "ma_log_return"] == pytest.approx(expected)
    assert prepared.loc[3, "date"] == "1404-01-04"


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
    prepared = prepare_returns(history, window=1)
    assert prepared["ma_log_return"].iloc[-1] == pytest.approx(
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
    model = BayesianMAHMM(
        iterations=50, burn_in=20, chains=2, seed=7
    ).fit(observations)
    result = model.predict(observations, np.array([0.0, 0.015]))
    extended_result = model.predict(
        observations, np.array([0.0, 0.015, -0.02])
    )

    assert np.all(np.diff(model._state_means) >= 0)
    assert np.allclose(result.train_probabilities.sum(axis=1), 1.0)
    assert np.allclose(result.future_probabilities.sum(axis=1), 1.0)
    assert np.allclose(
        result.future_probabilities, extended_result.future_probabilities[:2]
    )
    assert np.allclose(result.transition_matrix.sum(axis=1), 1.0)
    assert list(result.regime_statistics["regime"]) == [
        "Bearish",
        "Neutral",
        "Bullish",
    ]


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
    assert diagnostics.loc[0, "effective_sample_size"] > 0
    assert diagnostics.loc[0, "draws_per_chain"] == 60
