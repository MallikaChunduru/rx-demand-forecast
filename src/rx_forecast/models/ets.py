"""ETS (Holt-Winters exponential smoothing) via statsmodels.

Convergence warnings are caught and counted, never allowed to spam stderr.
Degraded modes are explicit: constant series short-circuit to a flat
forecast, and series shorter than two seasonal cycles drop the seasonal
component rather than crash.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from rx_forecast.logging_conf import get_logger
from rx_forecast.models.base import ForecastModel

log = get_logger(__name__)


class EtsModel(ForecastModel):
    name = "ets"

    def __init__(
        self,
        seasonal_period: int = 52,
        trend: str | None = "add",
        damped_trend: bool = True,
        seasonal: str | None = "add",
    ) -> None:
        super().__init__()
        self.m = int(seasonal_period)
        self.trend = trend
        self.damped_trend = damped_trend
        self.seasonal = seasonal
        self._result = None
        self._constant_level: float | None = None

    def fit(self, y: pd.Series) -> EtsModel:
        y = self._validate(y)
        if self._is_constant(y):
            self.fallback = "constant_series"
            self._constant_level = float(y.iloc[0])
            return self

        seasonal = self.seasonal
        m = self.m
        if len(y) < 2 * self.m and seasonal is not None:
            # statsmodels requires two full cycles to estimate seasonality.
            seasonal, m = None, None
            self.fallback = "nonseasonal_short_series"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = ExponentialSmoothing(
                y.to_numpy(),
                trend=self.trend,
                damped_trend=self.damped_trend if self.trend else False,
                seasonal=seasonal,
                seasonal_periods=m,
                initialization_method="estimated",
            )
            self._result = model.fit(optimized=True)
        self.n_convergence_warnings = sum(
            1 for w in caught if issubclass(w.category, (ConvergenceWarning, RuntimeWarning))
        )
        if self.n_convergence_warnings:
            self.converged = False
            log.debug(
                "ets_fit_warnings",
                extra={"ctx": {"n_warnings": self.n_convergence_warnings, "n_obs": len(y)}},
            )
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.fallback == "constant_series":
            return np.full(horizon, self._constant_level, dtype=float)
        if self._result is None:
            raise RuntimeError("predict called before fit")
        fc = np.asarray(self._result.forecast(horizon), dtype=float)
        # Negative demand is not physical; clip and keep going.
        return np.clip(fc, 0.0, None)
