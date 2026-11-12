from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.jalali_dates import require_valid_jalali_dates
from src.preprocessing.returns import prepare_returns


_INTERRUPTION_COLUMNS = {"date", "reason", "evidence"}


def apply_verified_interruptions(
    history: pd.DataFrame,
    verification_file: Path | None = None,
) -> pd.DataFrame:
    require_valid_jalali_dates(history["date"])
    data = prepare_returns(history)
    data["zero_return"] = data["log_return"].eq(0).fillna(False)
    data["no_trade_zero_candidate"] = (
        data["zero_return"]
        & data.get("volume", pd.Series(np.nan, index=data.index)).eq(0)
        & data.get("trade_count", pd.Series(np.nan, index=data.index)).eq(0)
    )
    data["market_interruption_verified"] = False
    data["interruption_reason"] = ""
    data["interruption_evidence"] = ""

    if verification_file is not None:
        verifications = pd.read_csv(verification_file, dtype={"date": str})
        missing_columns = _INTERRUPTION_COLUMNS.difference(verifications.columns)
        if missing_columns:
            raise ValueError(
                "Verified-interruptions CSV must include date, reason, and evidence."
            )
        verifications = verifications.loc[:, ["date", "reason", "evidence"]].copy()
        verifications["date"] = verifications["date"].astype(str).str.strip()
        require_valid_jalali_dates(verifications["date"])
        if verifications["date"].duplicated().any():
            raise ValueError("Verified-interruptions CSV contains duplicate dates.")
        if verifications[["reason", "evidence"]].isna().any().any():
            raise ValueError("Every verified interruption needs a reason and evidence.")
        verifications["reason"] = verifications["reason"].astype(str).str.strip()
        verifications["evidence"] = verifications["evidence"].astype(str).str.strip()
        if (verifications[["reason", "evidence"]] == "").any().any():
            raise ValueError("Interruption reason and evidence must not be empty.")

        by_date = verifications.set_index("date")
        requested = data["date"].isin(by_date.index)
        if not requested.any():
            raise ValueError("None of the verified-interruption dates exist in history.")
        nonzero_dates = data.loc[
            requested & ~data["zero_return"], "date"
        ].tolist()
        if nonzero_dates:
            raise ValueError(
                "Only zero-return observations can be marked as verified trading "
                f"interruptions; mismatched dates: {nonzero_dates[:5]}."
            )
        data.loc[requested, "market_interruption_verified"] = True
        data.loc[requested, "interruption_reason"] = data.loc[
            requested, "date"
        ].map(by_date["reason"])
        data.loc[requested, "interruption_evidence"] = data.loc[
            requested, "date"
        ].map(by_date["evidence"])

    data["model_log_return"] = data["log_return"].mask(
        data["market_interruption_verified"]
    )
    return data
