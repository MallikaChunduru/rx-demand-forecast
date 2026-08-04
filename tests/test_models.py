"""Model interface behavior, seasonal-naive correctness, fallbacks."""

import numpy as np
import pandas as pd
import pytest

from rx_forecast.models import EtsModel, SarimaModel, SeasonalNaiveModel


def _series(values):
    idx = pd.date_range("2022-01-03", periods=len(values), freq="W-MON")
    return pd.Series(np.asarray(values, dtype=float), index=idx)


def test_seasonal_naive_repeats_last_season():
    y = _series(range(1, 11))  # 1..10, m=4
    fc = SeasonalNaiveModel(seasonal_period=4).fit(y).predict(6)
    # last season is [7,8,9,10]; horizon wraps after 4 steps
    assert fc.tolist() == [7, 8, 9, 10, 7, 8]


def test_seasonal_naive_short_series_falls_back_to_last_value():
    y = _series([3, 5, 9])
    model = SeasonalNaiveModel(seasonal_period=52).fit(y)
    assert model.fallback == "naive_last_value"
    assert model.predict(3).tolist() == [9, 9, 9]


@pytest.mark.parametrize("cls", [EtsModel, SarimaModel])
def test_constant_series_short_circuits(cls):
    y = _series([100.0] * 30)
    model = cls(seasonal_period=12).fit(y)
    assert model.fallback == "constant_series"
    assert np.allclose(model.predict(4), 100.0)


@pytest.mark.parametrize("cls", [EtsModel, SarimaModel])
def test_short_series_drops_seasonality(cls):
    rng = np.random.default_rng(0)
    y = _series(100 + rng.normal(0, 5, 20))  # < 2 * m
    model = cls(seasonal_period=52).fit(y)
    assert model.fallback == "nonseasonal_short_series"
    fc = model.predict(4)
    assert fc.shape == (4,) and np.isfinite(fc).all() and (fc >= 0).all()


@pytest.mark.parametrize("cls", [EtsModel, SarimaModel])
def test_seasonal_fit_tracks_pattern(cls):
    t = np.arange(120)
    y = _series(200 + 50 * np.sin(2 * np.pi * t / 12) + np.random.default_rng(1).normal(0, 3, 120))
    model = cls(seasonal_period=12).fit(y)
    fc = model.predict(6)
    assert np.isfinite(fc).all() and (fc >= 0).all()
    # forecast should stay in a sane band around the signal
    assert fc.min() > 100 and fc.max() < 320


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        SeasonalNaiveModel().predict(3)


@pytest.mark.parametrize("cls", [SeasonalNaiveModel, EtsModel, SarimaModel])
def test_nan_in_train_raises(cls):
    y = _series([1.0, np.nan, 3.0, 4.0])
    with pytest.raises(ValueError):
        cls(seasonal_period=2).fit(y)


def test_sarima_fourier_matches_seasonal_signal():
    t = np.arange(160)
    rng = np.random.default_rng(3)
    y = _series(500 + 120 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 10, 160))
    model = SarimaModel(seasonal_period=52, seasonal_mode="fourier", fourier_order=3).fit(y)
    fc = model.predict(8)
    truth = 500 + 120 * np.sin(2 * np.pi * np.arange(160, 168) / 52)
    assert np.mean(np.abs(fc - truth)) < 40


def test_sarima_statespace_mode_still_available():
    t = np.arange(72)
    y = _series(200 + 40 * np.sin(2 * np.pi * t / 12))
    model = SarimaModel(seasonal_period=12, seasonal_mode="statespace").fit(y)
    fc = model.predict(4)
    assert np.isfinite(fc).all()


def test_sarima_rejects_unknown_seasonal_mode():
    with pytest.raises(ValueError, match="seasonal_mode"):
        SarimaModel(seasonal_mode="wavelet")
