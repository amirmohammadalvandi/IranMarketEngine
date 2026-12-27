from __future__ import annotations

import numpy as np
import pandas as pd


def realized_volatility(
    returns: np.ndarray | pd.Series,
    window: int = 20,
) -> np.ndarray:
    """Calculate a backward-looking, causally aligned historical volatility.

    At index t, volatility uses only returns r[t-window:t].  The first window
    observations are missing.  Missing returns are ignored by the rolling
    calculation and the result remains missing if no finite value is available.
    """
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise ValueError("Realized-volatility window must be an integer.")
    if window < 2:
        raise ValueError("Realized-volatility window must be at least 2.")

    values = pd.Series(np.asarray(returns, dtype=float))
    rv = values.rolling(window=window, min_periods=window).std(ddof=0)
    # Align a t-window sample ending at t-1 with observation t.
    rv = rv.shift(1).to_numpy(dtype=float)
    rv[rv == 0] = np.nan
    return rv


def build_observations(
    returns: np.ndarray | pd.Series,
    window: int = 20,
) -> np.ndarray:
    """Build X_t = [r_t, RV_t] without using future observations."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValueError("Returns must be one-dimensional.")
    rv = realized_volatility(r, window=window)
    observations = np.column_stack((r, rv))
    observations[~np.isfinite(observations)] = np.nan
    return observations


class ObservationScaler:
    """Fit two-dimensional scaling parameters on training data only."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, observations: np.ndarray) -> "ObservationScaler":
        x = np.asarray(observations, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("Scaled observations must have shape (n, 2).")
        finite_rows = np.all(np.isfinite(x), axis=1)
        if finite_rows.sum() < 30:
            raise ValueError("At least 30 finite rows are required to fit scaling.")
        finite = x[finite_rows]
        self.mean_ = finite.mean(axis=0)
        self.scale_ = finite.std(axis=0, ddof=1)
        self.scale_[~np.isfinite(self.scale_) | (self.scale_ <= 1e-12)] = 1.0
        return self

    def transform(self, observations: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Call fit before transform.")
        x = np.asarray(observations, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("Scaled observations must have shape (n, 2).")
        return (x - self.mean_) / self.scale_
