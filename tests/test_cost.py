"""Service-level math: z-score, sigma from validation errors, achieved coverage."""

import numpy as np
import pytest
from scipy.stats import norm

from rx_forecast.cost import service_level_analysis

CFG = {"cost": {"target_fill_rate": 0.95, "unit_cost_usd": 10.0, "holding_rate_annual": 0.2}}


def _val_rec(sku, model, errors):
    return {
        "sku_id": sku, "segment": "chronic_stable", "model": model, "role": "validation",
        "fold_id": "val_1", "mase": 1.0, "smape": 0.1, "bias": 0.0,
        "errors": errors, "forecast": [100.0] * len(errors),
        "actual": [100.0 + e for e in errors],
    }


def _test_rec(sku, model, forecast, actual):
    return {
        "sku_id": sku, "segment": "chronic_stable", "model": model, "role": "test",
        "fold_id": "test", "mase": 1.0, "smape": 0.1, "bias": 0.0,
        "errors": [a - f for a, f in zip(actual, forecast, strict=True)],
        "forecast": forecast, "actual": actual,
    }


def test_safety_stock_is_z_times_sigma():
    errors = [2.0, -2.0, 2.0, -2.0]  # sample std (ddof=1) = 2.3094
    champs = {"SKU-01": {"sku_id": "SKU-01", "segment": "chronic_stable",
                         "champion": "ets", "val_mase_by_model": {}, "val_mase_champion": 1.0}}
    val = [_val_rec("SKU-01", "ets", errors), _val_rec("SKU-01", "seasonal_naive", errors)]
    test = [_test_rec("SKU-01", "ets", [100.0], [100.0]),
            _test_rec("SKU-01", "seasonal_naive", [100.0], [100.0])]
    out = service_level_analysis(champs, val, test, CFG)
    sigma = np.std(errors, ddof=1)
    expected_ss = norm.ppf(0.95) * sigma
    row = out["per_sku"][0]
    assert row["safety_stock_champion_units"] == pytest.approx(expected_ss, abs=0.1)
    # annual holding = ss * unit_cost * holding_rate
    assert row["annual_holding_cost_champion_usd"] == pytest.approx(expected_ss * 10 * 0.2, abs=0.1)


def test_achieved_service_counts_covered_weeks():
    champs = {"SKU-01": {"sku_id": "SKU-01", "segment": "chronic_stable",
                         "champion": "ets", "val_mase_by_model": {}, "val_mase_champion": 1.0}}
    val = [_val_rec("SKU-01", "ets", [1.0, -1.0, 1.0, -1.0]),
           _val_rec("SKU-01", "seasonal_naive", [1.0, -1.0, 1.0, -1.0])]
    # safety stock ~ 1.9; forecast 100 covers actual 101 but not 150
    test = [_test_rec("SKU-01", "ets", [100.0, 100.0], [101.0, 150.0]),
            _test_rec("SKU-01", "seasonal_naive", [100.0, 100.0], [101.0, 150.0])]
    out = service_level_analysis(champs, val, test, CFG)
    assert out["per_sku"][0]["achieved_service_test_champion"] == pytest.approx(0.5)
