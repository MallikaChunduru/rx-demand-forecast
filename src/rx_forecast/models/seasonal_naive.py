"""Seasonal-naive baseline: forecast = value observed one season earlier.

This is the honesty anchor of the whole framework. MASE is scaled by this
model's in-sample errors, and any statistical model that cannot beat it on a
segment is reported as losing there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rx_forecast.models.base import ForecastModel


class SeasonalNaiveModel(ForecastModel):
    name = "seasonal_naive"

    def __init__(self, seasonal_period: int = 52) -> None:
        super().__init__()
        self.m = int(seasonal_period)
        self._history: np.ndarray | None = None

    def fit(self, y: pd.Series) -> SeasonalNaiveModel:
        y = self._validate(y)
        self._history = y.to_numpy()
        if len(self._history) < self.m:
            # Not enough history for a seasonal lag: degrade to last-value naive.
            self.fallback = "naive_last_value"
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self._history is None:
            raise RuntimeError("predict called before fit")
        h = np.arange(1, horizon + 1)
        if self.fallback == "naive_last_value":
            return np.full(horizon, self._history[-1], dtype=float)
        # Index of the observation one season before each forecast step,
        # wrapping if the horizon exceeds one season.
        idx = len(self._history) - self.m + (h - 1) % self.m
        return self._history[idx].astype(float)
