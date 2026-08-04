"""Command-line interface.

    rx-forecast generate            build the synthetic dataset
    rx-forecast backtest            run the rolling-origin backtest end to end
    rx-forecast all                 generate + backtest + reports

Use --skus / --models to run a fast subset (this is what CI's smoke test
does), and --config to point at an alternative YAML.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from rx_forecast.backtest import run_backtest
from rx_forecast.config import load_config, resolve_path
from rx_forecast.cost import service_level_analysis
from rx_forecast.data.generator import write_dataset
from rx_forecast.logging_conf import get_logger
from rx_forecast.report import write_reports
from rx_forecast.select import evaluate_holdout, select_champions, split_records

log = get_logger(__name__)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--config",
        default=None,
        help="path to YAML config (default: RX_CONFIG or config/default.yaml)",
    )


def _load_panel(cfg) -> pd.DataFrame:
    path = resolve_path(cfg, cfg["data"]["output_path"])
    if not path.exists():
        raise FileNotFoundError(f"dataset not found at {path}; run 'rx-forecast generate' first")
    return pd.read_csv(path, parse_dates=["week"])


def _run_pipeline(cfg, skus, models) -> None:
    df = _load_panel(cfg)
    result = run_backtest(df, cfg, skus=skus, model_names=models)
    val, test = split_records(result["records"])
    champions = select_champions(val)
    holdout = evaluate_holdout(champions, test)
    cost_summary = service_level_analysis(champions, val, test, cfg)
    paths = write_reports(result, champions, holdout, cost_summary, cfg)
    print("reports written:")
    for k, v in paths.items():
        print(f"  {k}: {v}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rx-forecast", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="generate the synthetic dataset")
    _add_common(p_gen)

    p_bt = sub.add_parser("backtest", help="run backtest + selection + reports")
    _add_common(p_bt)
    p_bt.add_argument("--skus", nargs="*", default=None, help="subset of SKU ids")
    p_bt.add_argument("--models", nargs="*", default=None,
                      help="subset of models (seasonal_naive ets sarima)")

    p_all = sub.add_parser("all", help="generate data, then backtest")
    _add_common(p_all)
    p_all.add_argument("--skus", nargs="*", default=None)
    p_all.add_argument("--models", nargs="*", default=None)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "generate":
        path = write_dataset(cfg)
        print(f"dataset written: {path}")
    elif args.command == "backtest":
        _run_pipeline(cfg, args.skus, args.models)
    elif args.command == "all":
        path = write_dataset(cfg)
        print(f"dataset written: {path}")
        _run_pipeline(cfg, args.skus, args.models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
