from __future__ import annotations

import numpy as np
import pandas as pd


def prepare_returns(history: pd.DataFrame, window: int) -> pd.DataFrame:
    if window < 1:
        raise ValueError("Moving-average window must be at least 1.")
    required = {"date", "close"}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"History is missing required columns: {sorted(missing)}")
    if history["date"].isna().any() or history["close"].isna().any():
        raise ValueError("Dates and closing prices must not contain null values.")

    data = history.copy()
    data["date"] = data["date"].astype(str).str.strip()
    data["close"] = pd.to_numeric(data["close"], errors="raise")
    if not data["date"].is_monotonic_increasing:
        data = data.sort_values("date", kind="stable").reset_index(drop=True)
    if data["date"].duplicated().any():
        raise ValueError("History must contain exactly one row per trading date.")
    if (data["close"] <= 0).any():
        raise ValueError("Closing prices must be strictly positive for log returns.")

    data["log_return"] = np.log(data["close"] / data["close"].shift(1))
    data["ma_log_return"] = data["log_return"].rolling(
        window=window, min_periods=window
    ).mean()
    return data
