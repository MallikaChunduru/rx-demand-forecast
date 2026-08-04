"""SARIMA via statsmodels SARIMAX.

Weekly data has a seasonal period of 52. Putting that seasonality into the
SARIMAX state (seasonal_order at lag 52) inflates the Kalman filter state
dimension to 50+ and made a single fit take about 18 seconds here, which
priced the full backtest at over half an hour. The default mode therefore
represents seasonality with a small number of Fourier harmonics as exogenous
regressors and models the remaining autocorrelation with a low-order ARIMA.
That is the standard statsmodels recipe for long seasonal periods and cut
fit time to well under a second with better holdout accuracy.

``seasonal_mode="statespace"`` keeps the classical seasonal SARIMA for short
periods (monthly or quarterly data).

Same telemetry contract as EtsModel: convergence warnings are caught and
counted, the ``converged`` flag comes from the optimizer, and degraded modes
(short series, constant series, failed fit) are explicit fallbacks rather
than crashes, because a portfolio backtest must not die on SKU 17 of 20.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from rx_forecast.logging_conf import get_logger
from rx_forecast.models.base import ForecastModel

log = get_logger(__name__)


def fourier_terms(t: np.ndarray, period: int, order: int) -> np.ndarray:
    """Sin/cos harmonics of the time index: 2*order columns."""
    t = np.asarray(t, dtype=float)
    cols = []
    for k in range(1, order + 1):
        w = 2.0 * np.pi * k * t / period
        cols.append(np.sin(w))
        cols.append(np.cos(w))
    return np.column_stack(cols)


class SarimaModel(ForecastModel):
    name = "sarima"

    def __init__(
        self,
        seasonal_period: int = 52,
        order: tuple[int, int, int] = (1, 1, 1),
        seasonal_order: tuple[int, int, int] = (0, 1, 1),
        seasonal_mode: str = "fourier",
        fourier_order: int = 3,
        maxiter: int = 100,
    ) -> None:
        super().__init__()
        if seasonal_mode not in ("fourier", "statespace"):
            raise ValueError(f"unknown seasonal_mode: {seasonal_mode}")
        self.m = int(seasonal_period)
        self.order = tuple(order)
        self.seasonal_order = tuple(seasonal_order)
        self.seasonal_mode = seasonal_mode
        self.fourier_order = int(fourier_order)
        self.maxiter = int(maxiter)
        self._result = None
        self._n_train = 0
        self._use_exog = False
        self._constant_level: float | None = None
        self._last_value: float | None = None

    def fit(self, y: pd.Series) -> SarimaModel:
        y = self._validate(y)
        self._n_train = len(y)
        self._last_value = float(y.iloc[-1])
        if self._is_constant(y):
            self.fallback = "constant_series"
            self._constant_level = float(y.iloc[0])
            return self

        seasonal_order = (0, 0, 0, 0)
        exog = None
        self._use_exog = False
        if len(y) < 2 * self.m:
            # Too short to identify seasonality at period m: plain ARIMA.
            self.fallback = "nonseasonal_short_series"
        elif self.seasonal_mode == "statespace":
            seasonal_order = (*self.seasonal_order, self.m)
        else:
            exog = fourier_terms(np.arange(self._n_train), self.m, self.fourier_order)
            self._use_exog = True

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                model = SARIMAX(
                    y.to_numpy(),
                    exog=exog,
                    order=self.order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self._result = model.fit(disp=False, maxiter=self.maxiter)
            except (np.linalg.LinAlgError, ValueError) as exc:
                # Numerical failure: degrade to last-value naive, flag loudly.
                self.fallback = "fit_failed_naive"
                self.converged = False
                log.warning(
                    "sarima_fit_failed",
                    extra={"ctx": {"error": str(exc), "n_obs": len(y)}},
                )
                return self
        self.n_convergence_warnings = sum(
            1 for w in caught if issubclass(w.category, (ConvergenceWarning, RuntimeWarning))
        )
        if not self._result.mle_retvals.get("converged", True):
            self.converged = False
        if self.n_convergence_warnings:
            log.debug(
                "sarima_fit_warnings",
                extra={"ctx": {"n_warnings": self.n_convergence_warnings, "n_obs": len(y)}},
            )
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.fallback == "constant_series":
            return np.full(horizon, self._constant_level, dtype=float)
        if self.fallback == "fit_failed_naive":
            return np.full(horizon, self._last_value, dtype=float)
        if self._result is None:
            raise RuntimeError("predict called before fit")
        exog_future = None
        if self._use_exog:
            t_future = np.arange(self._n_train, self._n_train + horizon)
            exog_future = fourier_terms(t_future, self.m, self.fourier_order)
        fc = np.asarray(self._result.forecast(horizon, exog=exog_future), dtype=float)
        return np.clip(fc, 0.0, None)
