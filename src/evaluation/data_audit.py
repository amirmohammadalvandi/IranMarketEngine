from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.stattools import acf

from src.data.jalali_dates import audit_jalali_dates
from src.preprocessing.returns import prepare_returns


def audit_market_history(
    history: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    date_issues = audit_jalali_dates(history["date"])
    if not date_issues.empty:
        return (
            {
                "status": "invalid_dates",
                "record_count": int(len(history)),
                "invalid_date_count": int(len(date_issues)),
                "zero_return_count": None,
                "extreme_return_count": None,
            },
            date_issues,
            pd.DataFrame(),
            pd.DataFrame(),
        )

    data = prepare_returns(history)
    returns = data["log_return"].to_numpy(dtype=float)
    finite = np.isfinite(returns)
    observed_returns = returns[finite]
    if len(observed_returns) < 2:
        raise ValueError("At least two finite returns are required for data audit.")
    zero_returns = finite & (returns == 0)
    volume = pd.to_numeric(
        data.get("volume", pd.Series(np.nan, index=data.index)), errors="coerce"
    )
    trade_count = pd.to_numeric(
        data.get("trade_count", pd.Series(np.nan, index=data.index)),
        errors="coerce",
    )
    no_trade = zero_returns & volume.eq(0).to_numpy() & trade_count.eq(0).to_numpy()
    active_flat = zero_returns & ~no_trade

    close = data["close"].to_numpy(dtype=float)
    if "yesterday" in data:
        yesterday = pd.to_numeric(data["yesterday"], errors="coerce").to_numpy(
            dtype=float
        )
    else:
        yesterday = np.r_[np.nan, close[:-1]]
    if "pcc" in data:
        pcc = pd.to_numeric(data["pcc"], errors="coerce").to_numpy(dtype=float)
    else:
        pcc = np.full(len(data), np.nan)
    if "pcp" in data:
        pcp = pd.to_numeric(data["pcp"], errors="coerce").to_numpy(dtype=float)
    else:
        pcp = np.full(len(data), np.nan)
    price_change_mismatch = np.isfinite(pcc) & np.isfinite(yesterday) & (
        np.abs(pcc - (close - yesterday)) > 1.0
    )
    percent_change = np.divide(
        100.0 * (close - yesterday),
        yesterday,
        out=np.full(len(data), np.nan),
        where=yesterday != 0,
    )
    percent_change_mismatch = np.isfinite(pcp) & np.isfinite(percent_change) & (
        np.abs(pcp - percent_change) > 0.02
    )

    standard_deviation = float(np.std(observed_returns, ddof=1))
    threshold = 3.0 * standard_deviation
    extreme_mask = finite & (
        np.abs(returns - np.mean(observed_returns)) > threshold
    )
    extremes = data.loc[
        extreme_mask,
        [
            column
            for column in (
                "date",
                "close",
                "yesterday",
                "pcc",
                "pcp",
                "volume",
                "trade_count",
            )
            if column in data
        ],
    ].copy()
    extremes.insert(0, "log_return", returns[extreme_mask])
    extremes["beyond_three_full_sample_sd"] = True

    yearly = data.assign(
        jalali_year=data["date"].str[:4],
        return_observed=finite,
        zero_return=zero_returns,
        zero_without_trade=no_trade,
        zero_with_trade=active_flat,
        extreme_return=extreme_mask,
    ).groupby("jalali_year", as_index=False).agg(
        records=("date", "size"),
        observed_returns=("return_observed", "sum"),
        zero_returns=("zero_return", "sum"),
        zero_returns_without_trade=("zero_without_trade", "sum"),
        zero_returns_with_trade=("zero_with_trade", "sum"),
        extreme_returns=("extreme_return", "sum"),
    )

    return_diagnostics: dict[str, Any] = {}
    values = observed_returns
    jarque_bera = stats.jarque_bera(values)
    acf_values = acf(values, nlags=min(10, len(values) - 1), fft=False)
    arch_lm, arch_pvalue, _, _ = het_arch(
        values,
        nlags=min(5, max(1, (len(values) - 1) // 2)),
        result_object=False,
    )
    return_diagnostics["log_return"] = {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "standard_deviation": float(np.std(values, ddof=1)),
        "skewness": float(stats.skew(values, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(values, fisher=True, bias=False)),
        "jarque_bera": float(jarque_bera.statistic),
        "jarque_bera_pvalue": float(jarque_bera.pvalue),
        "acf_lags_1_to_10": [float(x) for x in acf_values[1:]],
        "arch_lm_lags_5": float(arch_lm),
        "arch_lm_pvalue": float(arch_pvalue),
    }

    summary = {
        "status": "valid",
        "source_row_count": int(len(data)),
        "finite_log_return_count": int(finite.sum()),
        "first_jalali_date": str(data["date"].iloc[0]),
        "last_jalali_date": str(data["date"].iloc[-1]),
        "invalid_jalali_date_count": 0,
        "jalali_date_sorting": "Validated YYYY-MM-DD strings; lexicographic chronological order.",
        "zero_return_count": int(zero_returns.sum()),
        "zero_return_rate": float(zero_returns.sum() / finite.sum()),
        "zero_return_without_trade_count": int(no_trade.sum()),
        "zero_return_with_trade_count": int(active_flat.sum()),
        "zero_return_policy": "Retain by default; no verified interruption calendar provided.",
        "verified_interruption_count": 0,
        "extreme_return_definition": "Absolute return minus sample mean exceeds 3 sample standard deviations.",
        "extreme_return_threshold": threshold,
        "extreme_return_count": int(extreme_mask.sum()),
        "pcc_mismatch_count_tolerance_1_price_unit": int(
            price_change_mismatch.sum()
        ),
        "pcp_mismatch_count_tolerance_0.02_percentage_points": int(
            percent_change_mismatch.sum()
        ),
        "distribution_and_dependence": return_diagnostics,
        "interpretation_limits": [
            "Zero volume and trade count identify no-trade candidates, not verified market closures.",
            "Price-field consistency does not verify corporate actions or market-news causes.",
            "Full-sample descriptive outlier thresholds are not used to filter model inputs.",
        ],
    }
    return summary, date_issues, extremes, yearly
