from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pandas as pd
import psycopg


@dataclass(frozen=True)
class NeonConfig:
    host: str
    database: str = "neondb"
    username: str = ""
    password: str = ""
    port: int = 5432
    sslmode: str = "require"

    @classmethod
    def from_environment(cls) -> "NeonConfig":
        required = ("NEON_HOST", "NEON_USER", "NEON_PASSWORD")
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise RuntimeError(
                "Missing required Neon environment variables: "
                + ", ".join(missing)
            )
        try:
            port = int(os.getenv("NEON_PORT", "5432"))
        except ValueError as exc:
            raise ValueError("NEON_PORT must be an integer.") from exc
        if not 1 <= port <= 65535:
            raise ValueError("NEON_PORT must be between 1 and 65535.")

        config = cls(
            host=os.environ["NEON_HOST"],
            database=os.getenv("NEON_DATABASE", "neondb"),
            username=os.environ["NEON_USER"],
            password=os.environ["NEON_PASSWORD"],
            port=port,
            sslmode=os.getenv("NEON_SSLMODE", "require"),
        )
        if not config.database:
            raise ValueError("NEON_DATABASE must not be empty.")
        if config.sslmode not in {"require", "verify-ca", "verify-full"}:
            raise ValueError(
                "NEON_SSLMODE must require TLS: use require, verify-ca, or verify-full."
            )
        return config


@dataclass(frozen=True)
class SourceTable:
    database: str
    schema: str
    table: str
    driver: str
    host: str


_HISTORY_QUERY = """
    SELECT
        symbol,
        trade_date_jalali AS date,
        pc AS close,
        pcc,
        pcp,
        pl AS last_price,
        pmin AS low,
        pmax AS high,
        py AS yesterday,
        tvol AS volume,
        tval AS value,
        tno AS trade_count
    FROM market.daily_prices
    WHERE symbol = %s
    ORDER BY trade_date_jalali ASC
"""

_EXPECTED_COLUMNS = [
    "symbol",
    "date",
    "close",
    "pcc",
    "pcp",
    "last_price",
    "low",
    "high",
    "yesterday",
    "volume",
    "value",
    "trade_count",
]

_NUMERIC_COLUMNS = [
    "close",
    "pcc",
    "pcp",
    "last_price",
    "low",
    "high",
    "yesterday",
    "volume",
    "value",
    "trade_count",
]


def _normalize_history(rows: list[tuple[Any, ...]], symbol: str) -> pd.DataFrame:
    history = pd.DataFrame.from_records(rows, columns=_EXPECTED_COLUMNS)
    if history.empty:
        raise LookupError(f"No daily price history found for symbol {symbol!r}.")

    if history["date"].isna().any():
        raise ValueError("Neon history contains null trading dates.")
    history["symbol"] = history["symbol"].astype(str)
    history["date"] = history["date"].astype(str).str.strip()
    for column in _NUMERIC_COLUMNS:
        history[column] = pd.to_numeric(history[column], errors="raise")

    if (history["date"] == "").any() or history["date"].duplicated().any():
        raise ValueError("Neon history contains empty or duplicate trading dates.")
    if not history["date"].is_monotonic_increasing:
        raise ValueError("Neon returned trading dates out of chronological order.")
    if not (history["symbol"] == symbol).all():
        raise ValueError("Neon returned rows for a symbol other than the requested one.")
    return history


def load_symbol_history(
    config: NeonConfig, symbol: str
) -> tuple[pd.DataFrame, SourceTable]:
    try:
        with psycopg.connect(
            host=config.host,
            dbname=config.database,
            user=config.username,
            password=config.password,
            port=config.port,
            sslmode=config.sslmode,
            connect_timeout=10,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(_HISTORY_QUERY, (symbol,))
                rows = cursor.fetchall()
                if cursor.description is not None:
                    actual_columns = [column.name for column in cursor.description]
                    if actual_columns != _EXPECTED_COLUMNS:
                        raise RuntimeError(
                            "Neon query returned an unexpected input column layout."
                        )
    except psycopg.Error as exc:
        raise RuntimeError(
            "Could not read market.daily_prices from Neon PostgreSQL. "
            "Check Neon connectivity, credentials, SSL, and table permissions."
        ) from exc

    history = _normalize_history(rows, symbol)
    return history, SourceTable(
        database=config.database,
        schema="market",
        table="daily_prices",
        driver=f"psycopg {psycopg.__version__}",
        host=config.host,
    )
