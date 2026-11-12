from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.jalali_dates import require_valid_jalali_dates


def prepare_returns(history: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "close"}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"History is missing required columns: {sorted(missing)}")
    if history["date"].isna().any():
        raise ValueError("Dates must not contain null values.")

    data = history.copy()
    data["date"] = data["date"].astype(str).str.strip()
    require_valid_jalali_dates(data["date"])
    data["close"] = pd.to_numeric(data["close"], errors="raise")
    if not data["date"].is_monotonic_increasing:
        data = data.sort_values("date", kind="stable").reset_index(drop=True)
    if data["date"].duplicated().any():
        raise ValueError("History must contain exactly one row per trading date.")
    finite_close = data["close"].dropna().to_numpy(dtype=float)
    if not np.isfinite(finite_close).all() or (finite_close <= 0).any():
        raise ValueError("Observed closing prices must be finite and strictly positive.")

    data["log_return"] = np.log(data["close"] / data["close"].shift(1))
    return data
