"""Forecast accuracy metrics.

All metrics take ``actual`` and ``forecast`` arrays for the evaluation window.
MASE additionally needs the training series, because its denominator is the
in-sample mean absolute error of the seasonal-naive forecast. That makes the
seasonal-naive baseline the unit of measurement: MASE < 1 means the model beat
the baseline's in-sample difficulty on this window, MASE > 1 means it did not.
"""

from __future__ import annotations

import numpy as np


def _as_arrays(actual, forecast) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    if a.shape != f.shape:
        raise ValueError(f"shape mismatch: actual {a.shape} vs forecast {f.shape}")
    if a.size == 0:
        raise ValueError("empty evaluation window")
    return a, f


def mape(actual, forecast) -> float:
    """Mean absolute percentage error over nonzero actuals. NaN if all actuals are zero."""
    a, f = _as_arrays(actual, forecast)
    mask = a != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((a[mask] - f[mask]) / a[mask])))


def smape(actual, forecast) -> float:
    """Symmetric MAPE with the 2|a-f| / (|a|+|f|) convention, zero-safe."""
    a, f = _as_arrays(actual, forecast)
    denom = np.abs(a) + np.abs(f)
    mask = denom != 0
    if not mask.any():
        return 0.0
    return float(np.mean(2.0 * np.abs(a[mask] - f[mask]) / denom[mask]))


def mase(actual, forecast, train, seasonal_period: int) -> float:
    """MASE scaled by the in-sample seasonal-naive MAE of the training series.

    Falls back to the naive (lag-1) scaling when the training series is
    shorter than one seasonal period. NaN if the scaling denominator is zero
    (a perfectly flat training series carries no information to scale by).
    """
    a, f = _as_arrays(actual, forecast)
    y = np.asarray(train, dtype=float)
    m = seasonal_period if len(y) > seasonal_period else 1
    scale = np.mean(np.abs(y[m:] - y[:-m]))
    if scale == 0 or np.isnan(scale):
        return float("nan")
    return float(np.mean(np.abs(a - f)) / scale)


def bias(actual, forecast) -> float:
    """Signed relative bias: mean(forecast - actual) / mean(actual).

    Positive means over-forecasting (overstock pressure), negative means
    under-forecasting (stockout pressure). NaN if mean actual is zero.
    """
    a, f = _as_arrays(actual, forecast)
    denom = np.mean(a)
    if denom == 0:
        return float("nan")
    return float(np.mean(f - a) / denom)


def compute_all(actual, forecast, train, seasonal_period: int) -> dict[str, float]:
    """Convenience bundle used by the backtest harness."""
    return {
        "mape": mape(actual, forecast),
        "smape": smape(actual, forecast),
        "mase": mase(actual, forecast, train, seasonal_period),
        "bias": bias(actual, forecast),
    }
