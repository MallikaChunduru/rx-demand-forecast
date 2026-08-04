"""End-to-end smoke test: tiny subset, fast models. This is what CI runs."""

import json

import yaml

from rx_forecast.cli import main
from rx_forecast.config import load_config


def _write_cfg(tmp_path):
    cfg = load_config()
    cfg.pop("_config_path")
    cfg["data"]["output_path"] = str(tmp_path / "data.csv")
    cfg["report"]["output_dir"] = str(tmp_path / "reports")
    cfg["benchmark"]["output_dir"] = str(tmp_path / "bench")
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_cli_all_on_subset(tmp_path, capsys):
    cfg_path = _write_cfg(tmp_path)
    rc = main([
        "all", "--config", str(cfg_path),
        "--skus", "SKU-01", "SKU-06",
        "--models", "seasonal_naive", "ets",
    ])
    assert rc == 0
    report = json.loads((tmp_path / "reports" / "champion_report.json").read_text())
    assert set(report["holdout"].keys()) == {"SKU-01", "SKU-06"}
    for row in report["holdout"].values():
        assert row["test_mase"] is None or row["test_mase"] >= 0
    # timing artifact exists with per-model percentiles
    timing = json.loads((tmp_path / "bench" / "backtest_timing.json").read_text())
    assert "ets" in timing["timing"]["per_model"]
    # selection metadata proves the champion came from validation folds
    assert all("val_mase_by_model" in c for c in report["champions_validation"].values())
