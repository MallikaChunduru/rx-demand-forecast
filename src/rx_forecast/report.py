"""Report generation: raw JSON artifacts plus a human-readable markdown report.

Everything quoted in the README comes from these files, so a reviewer can
trace any number back to a committed artifact.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np

from rx_forecast.config import resolve_path
from rx_forecast.logging_conf import get_logger

log = get_logger(__name__)


def segment_summary(holdout: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate holdout results per segment: champion mix and MASE vs baseline."""
    segments = sorted({v["segment"] for v in holdout.values()})
    out = []
    for seg in segments:
        rows = [v for v in holdout.values() if v["segment"] == seg]
        champs = Counter(v["champion"] for v in rows)
        mase_c = [v["test_mase"] for v in rows if v["test_mase"] is not None]
        mase_b = [v["baseline_test_mase"] for v in rows if v["baseline_test_mase"] is not None]
        smape_c = [v["test_smape"] for v in rows if v["test_smape"] is not None]
        mean_c = float(np.mean(mase_c)) if mase_c else None
        mean_b = float(np.mean(mase_b)) if mase_b else None
        out.append(
            {
                "segment": seg,
                "n_skus": len(rows),
                "champion_mix": dict(champs.most_common()),
                "mean_test_mase_champion": round(mean_c, 3) if mean_c is not None else None,
                "mean_test_mase_baseline": round(mean_b, 3) if mean_b is not None else None,
                "mean_test_smape_champion": round(float(np.mean(smape_c)), 3) if smape_c else None,
                "mase_improvement_pct": (
                    round(100 * (mean_b - mean_c) / mean_b, 1)
                    if mean_c is not None and mean_b not in (None, 0)
                    else None
                ),
                "champion_beats_baseline": sum(v["beats_baseline_on_test"] for v in rows),
            }
        )
    return out


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def write_reports(
    backtest_result: dict[str, Any],
    champions: dict[str, dict[str, Any]],
    holdout: dict[str, dict[str, Any]],
    cost_summary: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, str]:
    """Write JSON and markdown artifacts. Returns paths written."""
    report_dir = resolve_path(cfg, cfg["report"]["output_dir"])
    bench_dir = resolve_path(cfg, cfg["benchmark"]["output_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    segs = segment_summary(holdout)
    paths = {
        "backtest_records": report_dir / "backtest_records.json",
        "champion_report_json": report_dir / "champion_report.json",
        "service_level": report_dir / "service_level.json",
        "champion_report_md": report_dir / "champion_report.md",
        "timing": bench_dir / "backtest_timing.json",
    }

    with open(paths["backtest_records"], "w", encoding="utf-8") as fh:
        json.dump(backtest_result, fh, indent=1)
    with open(paths["champion_report_json"], "w", encoding="utf-8") as fh:
        json.dump(
            {
                "config": backtest_result["config"],
                "champions_validation": champions,
                "holdout": holdout,
                "segment_summary": segs,
            },
            fh,
            indent=1,
        )
    with open(paths["service_level"], "w", encoding="utf-8") as fh:
        json.dump(cost_summary, fh, indent=1)
    with open(paths["timing"], "w", encoding="utf-8") as fh:
        json.dump(
            {"config": backtest_result["config"], "timing": backtest_result["timing"]},
            fh,
            indent=1,
        )

    md = _markdown(backtest_result, holdout, segs, cost_summary)
    with open(paths["champion_report_md"], "w", encoding="utf-8") as fh:
        fh.write(md)

    log.info("reports_written", extra={"ctx": {k: str(v) for k, v in paths.items()}})
    return {k: str(v) for k, v in paths.items()}


def _markdown(
    backtest_result: dict[str, Any],
    holdout: dict[str, dict[str, Any]],
    segs: list[dict[str, Any]],
    cost_summary: dict[str, Any],
) -> str:
    cfg = backtest_result["config"]
    timing = backtest_result["timing"]
    parts = [
        "# Champion/Challenger Report",
        "",
        "Synthetic data, labeled simulation. Champions were selected on "
        f"{cfg['n_validation_folds']} rolling-origin validation folds "
        f"(horizon {cfg['horizon']} weeks, seed {cfg['seed']}); every number in the "
        "holdout tables below comes from the final untouched test window.",
        "",
        "## Segment summary (holdout test window)",
        "",
        _md_table(
            ["Segment", "SKUs", "Champion mix", "Test MASE (champ)",
             "Test MASE (baseline)", "MASE delta", "Beats baseline"],
            [
                [
                    s["segment"],
                    s["n_skus"],
                    ", ".join(f"{k} x{v}" for k, v in s["champion_mix"].items()),
                    s["mean_test_mase_champion"],
                    s["mean_test_mase_baseline"],
                    f"{s['mase_improvement_pct']}%" if s["mase_improvement_pct"] is not None
                    else "n/a",
                    f"{s['champion_beats_baseline']}/{s['n_skus']}",
                ]
                for s in segs
            ],
        ),
        "",
        "## Per-SKU holdout results",
        "",
        _md_table(
            ["SKU", "Segment", "Champion", "Val MASE", "Test MASE",
             "Baseline test MASE", "Test sMAPE", "Test bias"],
            [
                [
                    v["sku_id"], v["segment"], v["champion"], v["val_mase_champion"],
                    v["test_mase"], v["baseline_test_mase"], v["test_smape"], v["test_bias"],
                ]
                for v in holdout.values()
            ],
        ),
        "",
        "## Service-level framing (simulation assumptions)",
        "",
        f"Target fill rate {cost_summary['assumptions']['target_fill_rate']}, "
        f"z = {cost_summary['assumptions']['z_score']}, "
        f"unit cost {cost_summary['assumptions']['unit_cost_usd']} USD, "
        f"holding rate {cost_summary['assumptions']['holding_rate_annual']}/yr.",
        "",
        _md_table(
            ["Portfolio metric", "Champion", "Baseline"],
            [
                [
                    "Annual safety-stock holding cost (USD)",
                    cost_summary["portfolio"]["annual_holding_cost_champion_usd"],
                    cost_summary["portfolio"]["annual_holding_cost_baseline_usd"],
                ],
                [
                    "Mean achieved service on test",
                    cost_summary["portfolio"]["mean_achieved_service_champion"],
                    cost_summary["portfolio"]["mean_achieved_service_baseline"],
                ],
            ],
        ),
        "",
        "## Fit health",
        "",
        f"- Wall time: {timing['totals']['wall_seconds']} s for "
        f"{timing['totals']['n_records']} fit/evaluate records",
        f"- Convergence warnings caught: {timing['totals']['n_convergence_warnings']}",
        f"- Non-converged fits: {timing['totals']['n_nonconverged_fits']}",
        f"- Fallback activations: {timing['totals']['n_fallbacks']}",
        "",
    ]
    return "\n".join(parts)
