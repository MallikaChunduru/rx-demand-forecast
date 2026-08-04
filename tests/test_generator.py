"""Generator determinism and censoring semantics."""

import pandas as pd

from rx_forecast.data.generator import SEGMENTS, generate

CFG = {"seed": 42, "data": {"start_date": "2022-01-03", "n_weeks": 208}}


def test_deterministic_for_same_seed():
    a = generate(CFG)
    b = generate(CFG)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_changes_data():
    a = generate(CFG)
    b = generate({**CFG, "seed": 7})
    assert not a["demand"].equals(b["demand"])


def test_shape_and_segments():
    df = generate(CFG)
    assert df["sku_id"].nunique() == sum(n for _, n in SEGMENTS) == 20
    assert len(df) == 20 * 208
    assert set(df["segment"].unique()) == {name for name, _ in SEGMENTS}


def test_censoring_only_in_supply_constrained_and_caps_demand():
    df = generate(CFG)
    censored = df[df["censored"]]
    assert set(censored["segment"].unique()) == {"supply_constrained"}
    assert len(censored) > 0
    # observed demand on censored weeks never exceeds true demand
    assert (censored["demand"] <= censored["true_demand"]).all()
    # and is strictly below it somewhere, i.e. censoring actually bites
    assert (censored["demand"] < censored["true_demand"]).any()


def test_no_negative_demand():
    df = generate(CFG)
    assert (df["demand"] >= 0).all()
    assert (df["true_demand"] >= 0).all()
