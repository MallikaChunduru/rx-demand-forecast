"""Per-SKU champion selection with an honest holdout.

Selection sees only validation-fold records: the champion for each SKU is the
model with the lowest mean validation MASE. Test-fold records are used once,
afterwards, to report how the already-chosen champion performs on data no
model was selected on. ``select_champions`` raises if a test record leaks
into its input, which is the guard the tests exercise.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rx_forecast.backtest import TEST, VALIDATION
from rx_forecast.logging_conf import get_logger

log = get_logger(__name__)

BASELINE = "seasonal_naive"


def select_champions(validation_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Pick a champion model per SKU from validation folds only."""
    leaked = [r for r in validation_records if r["role"] != VALIDATION]
    if leaked:
        raise ValueError(
            f"selection input contains {len(leaked)} non-validation records; "
            "champion selection must never see the test window"
        )
    champions: dict[str, dict[str, Any]] = {}
    skus = sorted({r["sku_id"] for r in validation_records})
    for sku in skus:
        by_model: dict[str, list[float]] = {}
        segment = None
        for r in validation_records:
            if r["sku_id"] != sku:
                continue
            segment = r["segment"]
            if r["mase"] is not None:
                by_model.setdefault(r["model"], []).append(r["mase"])
        scores = {m: float(np.mean(v)) for m, v in by_model.items() if v}
        if not scores:
            raise ValueError(f"no usable validation MASE for {sku}")
        champion = min(scores, key=lambda m: scores[m])
        champions[sku] = {
            "sku_id": sku,
            "segment": segment,
            "champion": champion,
            "val_mase_by_model": {m: round(s, 4) for m, s in sorted(scores.items())},
            "val_mase_champion": round(scores[champion], 4),
        }
        log.info(
            "champion_selected",
            extra={"ctx": {"sku": sku, "champion": champion, "val_mase": scores[champion]}},
        )
    return champions


def evaluate_holdout(
    champions: dict[str, dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Report champion and baseline performance on the untouched test window."""
    bad = [r for r in test_records if r["role"] != TEST]
    if bad:
        raise ValueError("evaluate_holdout expects test records only")
    by_key = {(r["sku_id"], r["model"]): r for r in test_records}
    out: dict[str, dict[str, Any]] = {}
    for sku, champ in champions.items():
        champ_rec = by_key.get((sku, champ["champion"]))
        base_rec = by_key.get((sku, BASELINE))
        if champ_rec is None or base_rec is None:
            raise KeyError(f"missing test record for {sku}")
        out[sku] = {
            **champ,
            "test_mase": champ_rec["mase"],
            "test_smape": champ_rec["smape"],
            "test_bias": champ_rec["bias"],
            "baseline_test_mase": base_rec["mase"],
            "baseline_test_smape": base_rec["smape"],
            "test_mase_by_model": {
                m: by_key[(sku, m)]["mase"]
                for m in sorted({k[1] for k in by_key if k[0] == sku})
            },
            "beats_baseline_on_test": (
                champ_rec["mase"] is not None
                and base_rec["mase"] is not None
                and champ_rec["mase"] < base_rec["mase"]
            ),
        }
    return out


def split_records(records: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """Split backtest records into (validation, test)."""
    val = [r for r in records if r["role"] == VALIDATION]
    test = [r for r in records if r["role"] == TEST]
    return val, test
