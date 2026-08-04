"""Champion selection: validation-only inputs, leakage guard, holdout report."""

import pytest

from rx_forecast.select import evaluate_holdout, select_champions, split_records


def _rec(sku, model, role, mase, fold="val_1", segment="chronic_stable"):
    return {
        "sku_id": sku, "segment": segment, "model": model, "role": role,
        "fold_id": fold, "mase": mase, "smape": 0.1, "bias": 0.01,
        "errors": [1.0, -1.0], "forecast": [10.0, 10.0], "actual": [11.0, 9.0],
    }


def test_champion_is_lowest_mean_validation_mase():
    records = [
        _rec("SKU-01", "sarima", "validation", 0.8),
        _rec("SKU-01", "sarima", "validation", 1.2, fold="val_2"),
        _rec("SKU-01", "ets", "validation", 0.9),
        _rec("SKU-01", "ets", "validation", 0.9, fold="val_2"),
        _rec("SKU-01", "seasonal_naive", "validation", 1.1),
        _rec("SKU-01", "seasonal_naive", "validation", 1.1, fold="val_2"),
    ]
    champs = select_champions(records)
    # ets mean 0.90 beats sarima mean 1.00 and baseline 1.10
    assert champs["SKU-01"]["champion"] == "ets"
    assert champs["SKU-01"]["val_mase_champion"] == pytest.approx(0.9)


def test_selection_rejects_test_records():
    records = [
        _rec("SKU-01", "ets", "validation", 0.9),
        _rec("SKU-01", "ets", "test", 0.5, fold="test"),
    ]
    with pytest.raises(ValueError, match="never see the test window"):
        select_champions(records)


def test_nan_mase_ignored_in_selection():
    records = [
        _rec("SKU-01", "sarima", "validation", None),
        _rec("SKU-01", "sarima", "validation", 0.5, fold="val_2"),
        _rec("SKU-01", "seasonal_naive", "validation", 0.6),
    ]
    champs = select_champions(records)
    assert champs["SKU-01"]["champion"] == "sarima"


def test_holdout_reports_champion_vs_baseline():
    champs = select_champions([
        _rec("SKU-01", "ets", "validation", 0.9),
        _rec("SKU-01", "seasonal_naive", "validation", 1.1),
    ])
    holdout = evaluate_holdout(champs, [
        _rec("SKU-01", "ets", "test", 1.3, fold="test"),
        _rec("SKU-01", "seasonal_naive", "test", 1.0, fold="test"),
    ])
    row = holdout["SKU-01"]
    # honest outcome: champion chosen on validation can still lose on test
    assert row["test_mase"] == 1.3
    assert row["baseline_test_mase"] == 1.0
    assert row["beats_baseline_on_test"] is False


def test_split_records():
    records = [_rec("A", "ets", "validation", 1.0), _rec("A", "ets", "test", 1.0, fold="test")]
    val, test = split_records(records)
    assert len(val) == 1 and len(test) == 1
    assert val[0]["role"] == "validation" and test[0]["role"] == "test"
