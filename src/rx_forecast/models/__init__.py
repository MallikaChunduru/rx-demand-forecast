"""Forecast models behind a common interface."""

from rx_forecast.models.base import ForecastModel
from rx_forecast.models.ets import EtsModel
from rx_forecast.models.sarima import SarimaModel
from rx_forecast.models.seasonal_naive import SeasonalNaiveModel

MODEL_REGISTRY = {
    "seasonal_naive": SeasonalNaiveModel,
    "ets": EtsModel,
    "sarima": SarimaModel,
}

__all__ = [
    "ForecastModel",
    "SeasonalNaiveModel",
    "EtsModel",
    "SarimaModel",
    "MODEL_REGISTRY",
]
