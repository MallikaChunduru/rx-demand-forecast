"""Common model interface.

Every model exposes fit(y) -> self and predict(horizon) -> np.ndarray, plus
three pieces of fit telemetry the backtest harness records:

- ``converged``: did the optimizer report convergence,
- ``n_convergence_warnings``: warnings caught and counted (never re-raised
  into the console; the harness reports totals instead of letting
  statsmodels spam stderr),
- ``fallback``: name of any degraded mode used (e.g. a series too short for
  the seasonal period, or a constant series short-circuit).
"""

from __future__ import annotations

import abc

import numpy as np
import pandas as pd


class ForecastModel(abc.ABC):
    """Minimal contract shared by baseline and statistical models."""

    name: str = "base"

    def __init__(self) -> None:
        self.converged: bool = True
        self.n_convergence_warnings: int = 0
        self.fallback: str | None = None

    @abc.abstractmethod
    def fit(self, y: pd.Series) -> ForecastModel:
        """Fit on a training series indexed by week."""

    @abc.abstractmethod
    def predict(self, horizon: int) -> np.ndarray:
        """Forecast ``horizon`` steps beyond the training window."""

    @staticmethod
    def _validate(y: pd.Series) -> pd.Series:
        if len(y) < 3:
            raise ValueError(f"training series too short: {len(y)} points")
        if y.isna().any():
            raise ValueError("training series contains NaN")
        return y.astype(float)

    def _is_constant(self, y: pd.Series) -> bool:
        return bool(np.allclose(y.to_numpy(), y.iloc[0]))
