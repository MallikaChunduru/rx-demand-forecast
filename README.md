# rx-demand-forecast

**Per-SKU champion selection cut holdout forecast error (MASE) by 27.5% versus a seasonal-naive baseline across a 20-SKU synthetic pharma portfolio, and the baseline itself remained champion on 4 of the 20 SKUs.**

![ci](https://github.com/MallikaChunduru/rx-demand-forecast/actions/workflows/ci.yml/badge.svg?branch=main)
![coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)
![license](https://img.shields.io/badge/license-MIT-blue)
![holdout MASE](https://img.shields.io/badge/holdout_MASE_vs_baseline--27.5%25-informational)

## What this solves

- **Forecast model selection you can trust:** SARIMA and ETS compete against a seasonal-naive baseline on rolling-origin validation folds, and the champion is reported on a final test window that no selection decision ever touched.
- **Accuracy translated into inventory language:** forecast error sigma becomes safety stock at a target fill rate, so a model change is priced in units and holding dollars, not just MASE.
- **Honest reporting by construction:** the harness raises if the test window leaks into selection, MASE is scaled by the baseline itself, and segments where the fancy models lose are printed in the same table as the ones where they win.

## Executive summary

Pharmaceutical demand planning pays for forecast error twice. Under-forecast a chronic therapy and the stockout reaches patients and hands share to a competitor; over-forecast a short-dated product and the write-off burns cash. This repository is a labeled simulation of that problem: 20 fictional SKUs over 4 years of weekly demand, spanning stable chronic therapies, flu-season antivirals, launch ramps, patent cliffs, promo spikes, and stockout-censored weeks. All demand data and all dollar figures are synthetic, generated from committed, seeded assumptions.

The mechanism is a rolling-origin backtesting harness with an honest holdout. For every SKU, three models (seasonal-naive baseline, ETS, SARIMA with Fourier-term weekly seasonality) are fit on five expanding-window validation folds at an 8-week horizon. The champion per SKU is picked on mean validation MASE, then evaluated exactly once on the final untouched 8-week test window. `select_champions` refuses test records at runtime, and the fold geometry (no validation window overlapping the test window) is enforced by construction and by tests. A service-level layer then sizes the safety stock each model's error distribution implies at a 95% target fill rate.

The measured result, with conditions: across the portfolio, champions averaged 0.613 test MASE versus 0.845 for the seasonal-naive baseline, a 27.5% improvement. SARIMA won 15 SKUs, concentrated where there is structure to exploit: flu seasonality (42.8% better than baseline) and patent-cliff decay (51.4% better). The baseline stayed champion on 4 SKUs, in the launch-ramp and promo segments where recent history is simply the best predictor, and on the promo segment the average champion advantage was a statistical tie (0.1%). One champion selected on validation (ETS on SKU-15) lost to the baseline on the holdout, which is the selection risk this design measures instead of hiding. In inventory terms, champion error sigma priced portfolio safety-stock holding at $5,820/year versus $9,636 for the baseline under committed assumptions, while achieved test service came in at 93.1% against the 95% target, a shortfall reported, not smoothed over.

## Architecture

```mermaid
flowchart LR
    subgraph data [Data layer]
        G[generator.py<br/>seeded simulation] --> CSV[(sku_weekly_demand.csv)]
    end
    subgraph harness [Backtest harness]
        CSV --> BT[backtest.py<br/>rolling-origin folds]
        M1[seasonal_naive.py] --> BT
        M2[ets.py] --> BT
        M3[sarima.py] --> BT
        BT -->|validation records only| SEL[select.py<br/>champion per SKU]
        BT -->|test records, used once| HOLD[holdout report]
        SEL --> HOLD
    end
    subgraph outputs [Reporting]
        HOLD --> COST[cost.py<br/>safety stock at target fill rate]
        HOLD --> REP[report.py<br/>markdown + JSON]
        COST --> REP
        BT --> BENCH[(benchmark/results/)]
        REP --> ART[(reports/)]
    end
    M2 -. convergence warnings caught,<br/>counted, reported .-> BT
    M3 -. fit failure degrades to<br/>naive fallback, flagged .-> BT
    SEL -. raises on test-window<br/>leakage .-> HOLD
    G -. censored weeks flagged<br/>in the data contract .-> CSV
```

Failure boundaries: model fits cannot crash the portfolio run (constant series, short series, and numerical failures degrade to explicit, flagged fallbacks), convergence warnings are counted instead of spamming stderr, and the selection stage rejects any record from the test window.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.10+ | team-standard analytics stack |
| Estimators | statsmodels (ETS, SARIMAX) | interpretable, no heavy deps (ADR-001) |
| Data | pandas + NumPy | weekly panel of 4,160 rows, nothing bigger needed |
| Config | YAML + env override | no hardcoded horizons, folds, seeds, or paths |
| Logging | stdlib logging, JSON lines | machine-parseable library logs |
| Tests | pytest + pytest-cov | metric math checked against hand-computed values |
| Lint | ruff | fast, single tool |
| CI | GitHub Actions | lint + tests + 2-SKU smoke backtest |

Author-built: the simulation generator, metrics, rolling-origin harness, champion selection with leakage guard, service-level costing, reporting, and CLI. Library-provided: the ETS and SARIMAX estimators themselves (statsmodels).

## Quickstart

```bash
git clone https://github.com/MallikaChunduru/rx-demand-forecast.git
cd rx-demand-forecast
pip install -e ".[dev]"

# unit tests (fast)
pytest

# full pipeline: generate data, backtest 20 SKUs x 6 folds x 3 models,
# select champions, write reports/ and benchmark/results/ (about 2 minutes)
rx-forecast all

# fast subset (what CI runs as a smoke test)
rx-forecast all --skus SKU-01 SKU-06 --models seasonal_naive ets
```

Everything is deterministic at the committed seed (42): `rx-forecast all` reproduces the committed dataset, reports, and the numbers in this README bit for bit (timings aside).

## Sample output

![backtest CLI run](docs/images/cli_backtest.png)

Verbatim stdout and stderr of a real run, one SKU per segment (6 of 20 SKUs) with all three models and 6 folds each, 30.7 s of fitting on a shared container; the middle of the log is elided for the screenshot and the full transcript is committed at [docs/images/cli_backtest.txt](docs/images/cli_backtest.txt). The full 20-SKU run is the same command without `--skus`; `RX_CONFIG` points the run at a scratch directory so the committed artifacts in `reports/` are not overwritten. Champion picks and validation MASE match the committed full run exactly, because selection is per SKU and seeded.

Images are regenerated by `python scripts/make_readme_images.py` (needs `pip install -e ".[docs]"`); every number in them is read from the committed artifacts or from the captured run.

## Results by segment (holdout test window)

Generated from the committed run at seed 42; raw artifacts in [reports/](reports/) and [benchmark/results/](benchmark/results/).

| Segment | SKUs | Champion mix | Test MASE (champion) | Test MASE (baseline) | Champion vs baseline | Beats baseline |
|---|---|---|---|---|---|---|
| chronic_stable | 5 | sarima x5 | 0.822 | 1.140 | 27.9% better | 5/5 |
| flu_seasonal | 4 | sarima x4 | 0.642 | 1.122 | 42.8% better | 4/4 |
| launch_ramp | 3 | seasonal_naive x2, sarima x1 | 0.113 | 0.120 | 5.8% better | 1/3 |
| patent_cliff | 3 | sarima x2, ets x1 | 0.162 | 0.334 | 51.4% better | 2/3 |
| promo_spiky | 3 | seasonal_naive x2, sarima x1 | 0.638 | 0.638 | 0.1% (tie) | 1/3 |
| supply_constrained | 2 | sarima x2 | 1.417 | 1.715 | 17.4% better | 2/2 |

![champion vs seasonal-naive baseline on the holdout window](docs/images/champion_vs_baseline.png)

Same numbers as the table above, drawn from [reports/champion_report.json](reports/champion_report.json) at seed 42: mean holdout MASE per segment on the left, per-SKU margin over the baseline on the right, with the 4 SKUs where the baseline was itself the champion and the 1 SKU where the selected champion lost the holdout called out by color.

Findings the models do not get to hide from:

- **The baseline wins where recent history is the signal.** On 2 of 3 launch-ramp SKUs and 2 of 3 promo SKUs, seasonal-naive was selected as champion outright; on the promo segment the overall advantage of doing anything fancier was 0.1%.
- **Validation winners can lose the holdout.** SKU-15 (patent cliff) selected ETS at 0.079 validation MASE, then scored 0.274 on test against the baseline's 0.171, with a -49% bias (the damped trend kept decaying after the series flattened).
- **Censored history hurts everyone.** On the stockout-censored segment, every model's test MASE exceeded 1.0; SARIMA merely lost less badly (1.417 vs 1.715).
- **Promo weeks are under-forecast.** SKU-16's champion carried +12.4% test bias driven by an unmodeled promo; this is the committed trigger for the exogenous-regressor pivot below.

![SKU-15 forecast versus actual over the holdout window](docs/images/forecast_vs_actual_sku15.png)

The SKU-15 selection miss in one picture: 26 weeks of history plus the 8-week holdout, champion (ETS) and seasonal-naive forecasts against actual demand, from the committed test-role records at seed 42 (units are simulated).

## Performance under load

Methodology: full run of `rx-forecast all` on this machine (shared 3.8 GB container), 20 SKUs x 6 folds x 3 models = 360 fit/evaluate records, executed as three sequential shards and summed; raw JSON in [benchmark/results/backtest_timing.json](benchmark/results/backtest_timing.json).

| Measure | Value |
|---|---|
| Full backtest wall time | 92.15 s (360 records) |
| ETS fit p50 / p95 | 0.354 s / 0.762 s |
| SARIMA fit p50 / p95 | 0.295 s / 0.529 s |
| Seasonal-naive fit p50 | 0.0003 s |
| Non-converged fits | 25 / 360 (6.9%), counted and flagged, never silently dropped |

Honest degradation: wall time grows linearly in SKUs x folds x models, so a 2,000-SKU portfolio at this fold count is roughly 2.5 hours single-threaded (the per-SKU loop is embarrassingly parallel but v1 does not parallelize). Switching SARIMA to classical statespace seasonality (m=52) was measured at 18-20 s per fit, about 40x slower, which is why Fourier mode is the default (see the war story below).

## Architecture decision records

- [ADR-001: statsmodels SARIMA/ETS over Prophet or deep learning](docs/adr/ADR-001-statsmodels-over-prophet.md)
- [ADR-002: rolling-origin backtesting over a single train/test split](docs/adr/ADR-002-rolling-origin-backtesting.md)

Pivot on record: v1 ships no exogenous regressors (promo calendar, epidemiology feeds). The committed trigger to revisit: forecast bias on promo weeks exceeding an agreed threshold in monitoring, which SKU-16's +12.4% test bias already illustrates.

## Intentionally out of scope

- Exogenous regressors (promo calendars, flu surveillance feeds); trigger documented above.
- Hierarchical reconciliation across SKU/region/channel levels.
- Probabilistic forecasts beyond the normal-error safety-stock approximation.
- Parallel or distributed execution; 20 SKUs do not need it.
- Automated order-of-integration and hyperparameter search per SKU; orders are fixed in config and the backtest arbitrates.

## Security and compliance

- 100% synthetic data from a committed, seeded generator. No commercial data, no patient data, no PHI, and no real product names anywhere in the repository.
- Every cost and service-level figure derives from simulation assumptions committed in [config/default.yaml](config/default.yaml) and echoed in [reports/service_level.json](reports/service_level.json).
- Seeds are committed, so any reviewer can reproduce every number in this README from a fresh clone.
- No secrets, no network calls at runtime.

## Failure modes

| Failure | Detection | Behavior | Recovery |
|---|---|---|---|
| SARIMA fit does not converge | optimizer retvals + warning capture per fit | result kept, `converged=false` recorded, warning counted (25/360 in the committed run) | totals surface in the fit-health report; persistent offenders are candidates for different orders |
| Numerical failure during SARIMA fit | `LinAlgError` / `ValueError` caught | degrades to last-value naive forecast, `fallback=fit_failed_naive`, JSON warning logged | portfolio run continues; flagged rows are visible in `backtest_records.json` |
| Series too short for seasonal period | length check vs `2 * seasonal_period` | seasonal component dropped (ETS nonseasonal, SARIMA plain ARIMA), `fallback=nonseasonal_short_series` | seasonal terms return automatically once history reaches two cycles |
| All-zero or constant demand | constant-series check before fitting | flat forecast at the constant level, no optimizer invoked | MASE is NaN by design on flat training windows (nothing to scale by) and excluded from selection means |
| Stockout-censored history | `censored` flag in the data contract | v1 trains on observed (censored) demand and reports the damage: every model's MASE > 1.0 on that segment | documented v2 path: censored-demand imputation before fitting; the flag column already exists |

## Hardest problem solved

The first full backtest never finished inside its time budget. Symptom: a single SARIMA fit took 18-20 seconds, pricing 120 SARIMA fits at over 35 minutes for a portfolio a laptop should chew through. Root cause: weekly seasonality put a lag-52 term into the SARIMAX state, inflating the Kalman filter state dimension to 54, and every one of the optimizer's hundreds of likelihood evaluations filtered the entire series through that state. The first fix attempt, `simple_differencing=True`, was 400x faster and completely wrong: statsmodels returns forecasts in the seasonally differenced scale, and the harness caught it immediately (MAE 778 versus 37 for the seasonal-naive baseline on a flu SKU). The real fix models weekly seasonality as 3 Fourier harmonics passed as exogenous regressors with ARIMA(1,1,1) errors: under 1 second per fit, and better holdout accuracy than the statespace version. The full story, with measurements, is in commit `419f075` ("fix: replace seasonal states with fourier terms in sarima"). The lesson that stuck: the backtest harness is not just a model referee, it is the regression test that catches a 400x speedup that quietly forecasts the wrong quantity.

## Future work

- Censored-demand imputation for stockout weeks before fitting (the measured MASE > 1.0 on that segment is the motivation).
- Promo-calendar exogenous regressors once the documented bias trigger fires.
- Empirical (bootstrap) safety stock instead of the normal-error approximation; the 93.1% achieved vs 95% target gap quantifies what the approximation costs.
- Per-SKU parallelism for portfolios beyond a few hundred SKUs.
- Champion stability tracking across re-runs as new weeks arrive (monitoring hook).

## License

MIT, see [LICENSE](LICENSE). Copyright 2026 Mallika Chunduru.
