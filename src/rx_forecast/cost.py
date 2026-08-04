"""Service-level framing: what forecast error costs in inventory terms.

Accuracy metrics alone do not answer the planner's question. This module
converts forecast error into the safety stock required to hit a target
cycle-service level, under a stated normal-error assumption:

    safety_stock = z(target) * sigma_e

where sigma_e is the standard deviation of per-week forecast errors on the
validation folds (never the test window, since safety stock must be sized
before the future arrives). Achieved coverage is then checked on the test
window: the share of test weeks where forecast + safety_stock met actual
demand.

Every dollar figure derives from committed simulation assumptions in
config/default.yaml (unit cost, annual holding rate). They are illustrative
economics for a synthetic portfolio, not claims about any real product.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

from rx_forecast.logging_conf import get_logger
from rx_forecast.select import BASELINE

log = get_logger(__name__)


def _sigma_from_validation(records: list[dict[str, Any]], sku: str, model: str) -> float:
    errors: list[float] = []
    for r in records:
        if r["sku_id"] == sku and r["model"] == model:
            errors.extend(r["errors"])
    if len(errors) < 2:
        return float("nan")
    return float(np.std(errors, ddof=1))


def _achieved_service(test_records: list[dict[str, Any]], sku: str, model: str,
                      safety_stock: float) -> float:
    for r in test_records:
        if r["sku_id"] == sku and r["model"] == model:
            f = np.asarray(r["forecast"])
            a = np.asarray(r["actual"])
            return float(np.mean(f + safety_stock >= a))
    return float("nan")


def service_level_analysis(
    champions: dict[str, dict[str, Any]],
    validation_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Per-SKU safety stock for champion vs baseline, plus portfolio totals."""
    cost_cfg = cfg["cost"]
    target = float(cost_cfg["target_fill_rate"])
    unit_cost = float(cost_cfg["unit_cost_usd"])
    holding_rate = float(cost_cfg["holding_rate_annual"])
    z = float(norm.ppf(target))

    rows = []
    for sku, champ in champions.items():
        champion = champ["champion"]
        sigma_c = _sigma_from_validation(validation_records, sku, champion)
        sigma_b = _sigma_from_validation(validation_records, sku, BASELINE)
        ss_c = z * sigma_c
        ss_b = z * sigma_b
        annual_holding = lambda ss: ss * unit_cost * holding_rate  # noqa: E731
        rows.append(
            {
                "sku_id": sku,
                "segment": champ["segment"],
                "champion": champion,
                "sigma_error_champion": round(sigma_c, 2),
                "sigma_error_baseline": round(sigma_b, 2),
                "safety_stock_champion_units": round(ss_c, 1),
                "safety_stock_baseline_units": round(ss_b, 1),
                "annual_holding_cost_champion_usd": round(annual_holding(ss_c), 2),
                "annual_holding_cost_baseline_usd": round(annual_holding(ss_b), 2),
                "achieved_service_test_champion": round(
                    _achieved_service(test_records, sku, champion, ss_c), 4
                ),
                "achieved_service_test_baseline": round(
                    _achieved_service(test_records, sku, BASELINE, ss_b), 4
                ),
            }
        )

    total_c = sum(r["annual_holding_cost_champion_usd"] for r in rows)
    total_b = sum(r["annual_holding_cost_baseline_usd"] for r in rows)
    summary = {
        "assumptions": {
            "target_fill_rate": target,
            "z_score": round(z, 4),
            "unit_cost_usd": unit_cost,
            "holding_rate_annual": holding_rate,
            "note": (
                "Simulation assumptions on synthetic data. Safety stock sized on "
                "validation-fold errors under a normal-error assumption; coverage "
                "verified on the untouched test window."
            ),
        },
        "portfolio": {
            "annual_holding_cost_champion_usd": round(total_c, 2),
            "annual_holding_cost_baseline_usd": round(total_b, 2),
            "annual_holding_cost_saved_usd": round(total_b - total_c, 2),
            "saved_pct": round(100 * (total_b - total_c) / total_b, 2) if total_b else None,
            "mean_achieved_service_champion": round(
                float(np.mean([r["achieved_service_test_champion"] for r in rows])), 4
            ),
            "mean_achieved_service_baseline": round(
                float(np.mean([r["achieved_service_test_baseline"] for r in rows])), 4
            ),
        },
        "per_sku": rows,
    }
    log.info("service_level_done", extra={"ctx": summary["portfolio"]})
    return summary
