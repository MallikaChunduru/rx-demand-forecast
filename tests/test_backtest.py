"""Fold construction: window logic, no leakage, expanding train."""

import pytest

from rx_forecast.backtest import TEST, VALIDATION, make_folds


def test_fold_layout_matches_spec():
    folds = make_folds(208, horizon=8, n_validation_folds=5, fold_step=8, min_train_weeks=104)
    assert len(folds) == 6
    test = folds[-1]
    assert test.role == TEST
    assert test.train_end == 200 and test.eval_start == 200 and test.eval_end == 208
    origins = [f.train_end for f in folds if f.role == VALIDATION]
    assert origins == [160, 168, 176, 184, 192]


def test_validation_never_touches_test_window():
    folds = make_folds(208, horizon=8, n_validation_folds=5, fold_step=8, min_train_weeks=104)
    test = folds[-1]
    for f in folds[:-1]:
        assert f.eval_end <= test.eval_start
        assert f.train_end <= test.eval_start


def test_expanding_window_and_contiguous_eval():
    folds = make_folds(208, 8, 5, 8, 104)
    ends = [f.train_end for f in folds]
    assert ends == sorted(ends)
    for f in folds:
        assert f.eval_start == f.train_end
        assert f.eval_end - f.eval_start == 8


def test_too_short_series_raises():
    with pytest.raises(ValueError, match="series too short"):
        make_folds(120, 8, 5, 8, 104)


def test_bad_params_raise():
    with pytest.raises(ValueError):
        make_folds(208, 0, 5, 8, 104)
