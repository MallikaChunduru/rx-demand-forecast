"""Metric math verified against hand-computed values."""

import math

import numpy as np
import pytest

from rx_forecast.metrics import bias, mape, mase, smape


def test_mape_hand_computed():
    # |100-110|/100 = 0.1 and |200-180|/200 = 0.1 -> mean 0.1
    assert mape([100, 200], [110, 180]) == pytest.approx(0.1)


def test_mape_skips_zero_actuals():
    # zero actual excluded; only |100-110|/100 = 0.1 remains
    assert mape([0, 100], [10, 110]) == pytest.approx(0.1)


def test_mape_all_zero_is_nan():
    assert math.isnan(mape([0, 0], [1, 2]))


def test_smape_hand_computed():
    # 2*|100-50| / (100+50) = 100/150 = 0.6667
    assert smape([100], [50]) == pytest.approx(2 / 3)


def test_smape_perfect_forecast_is_zero():
    assert smape([5, 10], [5, 10]) == 0.0


def test_mase_hand_computed_seasonal_scale():
    # train [1..6], m=2: |y_t - y_{t-2}| = [2,2,2,2] -> scale 2
    # forecast errors |7-8|=1, |8-10|=2 -> MAE 1.5 -> MASE 0.75
    assert mase([7, 8], [8, 10], [1, 2, 3, 4, 5, 6], seasonal_period=2) == pytest.approx(0.75)


def test_mase_falls_back_to_lag1_when_train_shorter_than_period():
    # train [1,2,4] with m=5 -> lag-1 diffs [1,2] -> scale 1.5; |5-2|=3 -> 2.0
    assert mase([5], [2], [1, 2, 4], seasonal_period=5) == pytest.approx(2.0)


def test_mase_flat_train_is_nan():
    assert math.isnan(mase([5], [4], [3, 3, 3, 3], seasonal_period=2))


def test_bias_sign_convention():
    # over-forecast -> positive (overstock pressure)
    assert bias([100], [120]) == pytest.approx(0.2)
    # symmetric errors cancel
    assert bias([100, 100], [110, 90]) == pytest.approx(0.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        mape([1, 2], [1])


def test_empty_window_raises():
    with pytest.raises(ValueError):
        smape(np.array([]), np.array([]))
