"""SARIMA via statsmodels SARIMAX.

Same telemetry contract as EtsModel: convergence warnings are caught and
counted, the ``converged`` flag comes from the optimizer itself, and
degraded modes (short series, constant series, fit failure) are explicit
fallbacks rather than crashes, because a portfolio backtest must not die
on SKU 17 of 20.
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


class SarimaModel(ForecastModel):
    name = "sarima"

    def __init__(
        self,
        seasonal_period: int = 52,
        order: tuple[int, int, int] = (1, 0, 1),
        seasonal_order: tuple[int, int, int] = (0, 1, 1),
        maxiter: int = 100,
    ) -> None:
        super().__init__()
        self.m = int(seasonal_period)
        self.order = tuple(order)
        self.seasonal_order = tuple(seasonal_order)
        self.maxiter = int(maxiter)
        self._result = None
        self._constant_level: float | None = None
        self._last_value: float | None = None

    def fit(self, y: pd.Series) -> SarimaModel:
        y = self._validate(y)
        self._last_value = float(y.iloc[-1])
        if self._is_constant(y):
            self.fallback = "constant_series"
            self._constant_level = float(y.iloc[0])
            return self

        seasonal_order = (*self.seasonal_order, self.m)
        if len(y) < 2 * self.m:
            # Too short for seasonal differencing at period m: fit plain ARIMA.
            seasonal_order = (0, 0, 0, 0)
            self.fallback = "nonseasonal_short_series"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                model = SARIMAX(
                    y.to_numpy(),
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
        fc = np.asarray(self._result.forecast(horizon), dtype=float)
        return np.clip(fc, 0.0, None)
