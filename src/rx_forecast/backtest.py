"""Rolling-origin backtesting with an expanding window.

Fold layout for a series of N weeks with horizon H, step S, and K validation
folds (indices are 0-based positions in the series):

    validation fold k (k = 1..K): origin = N - H - S*k
    final test fold:              origin = N - H

Each fold trains on y[:origin] (expanding window) and evaluates on
y[origin : origin + H]. The test fold is the last H weeks and is never seen
by model selection; ``select.py`` refuses records from it. Validation origins
step backwards from the test origin so folds never overlap the test window.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rx_forecast.logging_conf import get_logger
from rx_forecast.metrics import compute_all
from rx_forecast.models import MODEL_REGISTRY, ForecastModel

log = get_logger(__name__)

VALIDATION = "validation"
TEST = "test"


@dataclass(frozen=True)
class Fold:
    fold_id: str
    role: str  # "validation" or "test"
    train_end: int  # exclusive end of training slice
    eval_start: int
    eval_end: int  # exclusive


def make_folds(
    n_obs: int,
    horizon: int,
    n_validation_folds: int,
    fold_step: int,
    min_train_weeks: int,
) -> list[Fold]:
    """Build validation folds plus the final untouched test fold.

    Raises if the series is too short to give every fold at least
    ``min_train_weeks`` of training history.
    """
    if horizon < 1 or fold_step < 1 or n_validation_folds < 1:
        raise ValueError("horizon, fold_step, and n_validation_folds must be >= 1")
    test_origin = n_obs - horizon
    oldest_origin = test_origin - fold_step * n_validation_folds
    if oldest_origin < min_train_weeks:
        raise ValueError(
            f"series too short: oldest fold origin {oldest_origin} < "
            f"min_train_weeks {min_train_weeks} (n_obs={n_obs})"
        )
    folds: list[Fold] = []
    for k in range(n_validation_folds, 0, -1):
        origin = test_origin - fold_step * k
        folds.append(
            Fold(
                fold_id=f"val_{n_validation_folds - k + 1}",
                role=VALIDATION,
                train_end=origin,
                eval_start=origin,
                eval_end=origin + horizon,
            )
        )
    folds.append(
        Fold(
            fold_id="test",
            role=TEST,
            train_end=test_origin,
            eval_start=test_origin,
            eval_end=n_obs,
        )
    )
    return folds


def build_models(cfg: dict[str, Any], names: list[str] | None = None) -> dict[str, type]:
    """Return model factory callables keyed by name, honoring config parameters."""
    m = int(cfg["backtest"]["seasonal_period"])
    sarima_cfg = cfg["models"]["sarima"]
    ets_cfg = cfg["models"]["ets"]
    factories = {
        "seasonal_naive": lambda: MODEL_REGISTRY["seasonal_naive"](seasonal_period=m),
        "ets": lambda: MODEL_REGISTRY["ets"](
            seasonal_period=m,
            trend=ets_cfg["trend"],
            damped_trend=ets_cfg["damped_trend"],
            seasonal=ets_cfg["seasonal"],
        ),
        "sarima": lambda: MODEL_REGISTRY["sarima"](
            seasonal_period=m,
            order=tuple(sarima_cfg["order"]),
            seasonal_order=tuple(sarima_cfg["seasonal_order"]),
            seasonal_mode=sarima_cfg.get("seasonal_mode", "fourier"),
            fourier_order=sarima_cfg.get("fourier_order", 3),
            maxiter=sarima_cfg["maxiter"],
        ),
    }
    if names:
        unknown = set(names) - set(factories)
        if unknown:
            raise ValueError(f"unknown models: {sorted(unknown)}")
        return {k: v for k, v in factories.items() if k in names}
    return factories


def _evaluate_fold(
    model: ForecastModel,
    y: pd.Series,
    fold: Fold,
    seasonal_period: int,
) -> dict[str, Any]:
    train = y.iloc[: fold.train_end]
    actual = y.iloc[fold.eval_start : fold.eval_end].to_numpy(dtype=float)
    t0 = time.perf_counter()
    model.fit(train)
    fit_seconds = time.perf_counter() - t0
    forecast = model.predict(fold.eval_end - fold.eval_start)
    metrics = compute_all(actual, forecast, train.to_numpy(dtype=float), seasonal_period)
    return {
        "fold_id": fold.fold_id,
        "role": fold.role,
        "train_weeks": fold.train_end,
        "fit_seconds": round(fit_seconds, 4),
        "converged": model.converged,
        "n_convergence_warnings": model.n_convergence_warnings,
        "fallback": model.fallback,
        "forecast": [round(float(v), 2) for v in forecast],
        "actual": [float(v) for v in actual],
        "errors": [round(float(a - f), 2) for a, f in zip(actual, forecast, strict=True)],
        **{k: (None if np.isnan(v) else round(v, 4)) for k, v in metrics.items()},
    }


def run_backtest(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    skus: list[str] | None = None,
    model_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run the rolling-origin backtest over the panel. Returns records + timing."""
    bt = cfg["backtest"]
    horizon = int(bt["horizon"])
    seasonal_period = int(bt["seasonal_period"])
    factories = build_models(cfg, model_names)

    records: list[dict[str, Any]] = []
    wall_t0 = time.perf_counter()
    sku_ids = skus or sorted(df["sku_id"].unique())
    for sku_id in sku_ids:
        sub = df[df["sku_id"] == sku_id].sort_values("week")
        y = sub.set_index("week")["demand"]
        segment = sub["segment"].iloc[0]
        censored_share = float(sub["censored"].mean())
        folds = make_folds(
            len(y),
            horizon,
            int(bt["n_validation_folds"]),
            int(bt["fold_step"]),
            int(bt["min_train_weeks"]),
        )
        for fold in folds:
            for model_name, factory in factories.items():
                rec = _evaluate_fold(factory(), y, fold, seasonal_period)
                rec.update(
                    {
                        "sku_id": sku_id,
                        "segment": segment,
                        "model": model_name,
                        "censored_share": round(censored_share, 4),
                    }
                )
                records.append(rec)
        log.info(
            "sku_backtested",
            extra={"ctx": {"sku": sku_id, "segment": segment, "folds": len(folds)}},
        )
    wall_seconds = time.perf_counter() - wall_t0

    timing = _timing_summary(records, wall_seconds)
    log.info("backtest_done", extra={"ctx": timing["totals"]})
    return {
        "config": {
            "horizon": horizon,
            "n_validation_folds": int(bt["n_validation_folds"]),
            "fold_step": int(bt["fold_step"]),
            "min_train_weeks": int(bt["min_train_weeks"]),
            "seasonal_period": seasonal_period,
            "seed": int(cfg["seed"]),
        },
        "records": records,
        "timing": timing,
    }


def _timing_summary(records: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
    per_model: dict[str, Any] = {}
    for name in sorted({r["model"] for r in records}):
        times = np.array([r["fit_seconds"] for r in records if r["model"] == name])
        per_model[name] = {
            "n_fits": int(times.size),
            "fit_seconds_p50": round(float(np.percentile(times, 50)), 4),
            "fit_seconds_p95": round(float(np.percentile(times, 95)), 4),
            "fit_seconds_total": round(float(times.sum()), 2),
        }
    return {
        "totals": {
            "wall_seconds": round(wall_seconds, 2),
            "n_records": len(records),
            "n_convergence_warnings": int(sum(r["n_convergence_warnings"] for r in records)),
            "n_nonconverged_fits": int(sum(1 for r in records if not r["converged"])),
            "n_fallbacks": int(sum(1 for r in records if r["fallback"])),
        },
        "per_model": per_model,
    }
