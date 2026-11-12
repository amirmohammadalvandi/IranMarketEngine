from __future__ import annotations

import re
from typing import Iterable

import jdatetime
import pandas as pd


_JALALI_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def audit_jalali_dates(dates: Iterable[object]) -> pd.DataFrame:
    issues: list[dict[str, object]] = []
    for row_number, raw_date in enumerate(dates):
        value = "" if raw_date is None else str(raw_date).strip()
        if not _JALALI_DATE_PATTERN.fullmatch(value):
            issues.append(
                {
                    "row_number": row_number,
                    "date": value,
                    "error": "Expected a zero-padded YYYY-MM-DD Jalali date.",
                }
            )
            continue
        try:
            year, month, day = map(int, value.split("-"))
            jdatetime.date(year, month, day)
        except ValueError as exc:
            issues.append(
                {
                    "row_number": row_number,
                    "date": value,
                    "error": str(exc),
                }
            )
    return pd.DataFrame(issues, columns=["row_number", "date", "error"])


def require_valid_jalali_dates(dates: Iterable[object]) -> None:
    invalid = audit_jalali_dates(dates)
    if not invalid.empty:
        examples = ", ".join(invalid["date"].head(5).astype(str))
        raise ValueError(
            f"Found {len(invalid)} invalid Jalali date(s); examples: {examples}."
        )
