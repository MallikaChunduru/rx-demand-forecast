"""Seeded, deterministic generator for synthetic weekly pharma demand.

This is a labeled simulation. It produces 20 fictional SKUs across six
segments with distinct dynamics so the backtest has something honest to
discriminate on:

- chronic_stable:      level demand with mild trend (maintenance therapies)
- flu_seasonal:        strong annual winter peak (antivirals, vaccines)
- launch_ramp:         logistic uptake after launch (new product)
- patent_cliff:        exponential erosion after loss of exclusivity
- promo_spiky:         base demand with short promotional spikes
- supply_constrained:  stable demand with stockout-censored weeks, where
                       observed sales are capped below true demand

The output keeps both ``demand`` (what a forecaster would observe) and
``true_demand`` (simulation ground truth) plus a ``censored`` flag. Models
and the backtest only consume ``demand`` and ``censored``; ``true_demand``
exists so tests can verify the censoring logic.

Determinism: every SKU gets its own child seed derived from the global seed,
so adding a SKU never reshuffles the others.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from rx_forecast.logging_conf import get_logger

log = get_logger(__name__)

SEGMENTS: list[tuple[str, int]] = [
    ("chronic_stable", 5),
    ("flu_seasonal", 4),
    ("launch_ramp", 3),
    ("patent_cliff", 3),
    ("promo_spiky", 3),
    ("supply_constrained", 2),
]


def _winter_bump(week_of_year: np.ndarray, peak_week: float, width: float) -> np.ndarray:
    """Gaussian bump on a circular 52-week calendar, peaking near ``peak_week``."""
    dist = np.minimum(np.abs(week_of_year - peak_week), 52 - np.abs(week_of_year - peak_week))
    return np.exp(-0.5 * (dist / width) ** 2)


def _simulate_sku(segment: str, rng: np.random.Generator, n_weeks: int) -> dict[str, np.ndarray]:
    t = np.arange(n_weeks)
    week_of_year = t % 52
    censored = np.zeros(n_weeks, dtype=bool)

    if segment == "chronic_stable":
        base = rng.uniform(800, 1500)
        trend = rng.uniform(-0.4, 0.6)
        demand = base + trend * t + rng.normal(0, 0.03 * base, n_weeks)
    elif segment == "flu_seasonal":
        base = rng.uniform(400, 900)
        amp = rng.uniform(0.7, 1.2)
        peak = rng.uniform(0, 6)  # early January peak
        width = rng.uniform(4, 7)
        demand = base * (1 + amp * _winter_bump(week_of_year, peak, width))
        demand += rng.normal(0, 0.05 * base, n_weeks)
    elif segment == "launch_ramp":
        cap = rng.uniform(900, 1600)
        t0 = rng.uniform(30, 70)
        k = rng.uniform(0.08, 0.15)
        demand = cap / (1 + np.exp(-k * (t - t0)))
        demand += rng.normal(0, 0.06 * cap * 0.5, n_weeks)
    elif segment == "patent_cliff":
        base = rng.uniform(1200, 2000)
        cliff = int(rng.uniform(80, 140))
        floor = rng.uniform(0.15, 0.30)
        decay = rng.uniform(0.03, 0.06)
        demand = np.full(n_weeks, base, dtype=float)
        post = t >= cliff
        demand[post] = base * (floor + (1 - floor) * np.exp(-decay * (t[post] - cliff)))
        demand += rng.normal(0, 0.03 * base, n_weeks)
    elif segment == "promo_spiky":
        base = rng.uniform(500, 1000)
        demand = base + rng.normal(0, 0.04 * base, n_weeks)
        n_promos = int(rng.integers(6, 10))
        promo_weeks = rng.choice(np.arange(4, n_weeks - 2), size=n_promos, replace=False)
        for w in promo_weeks:
            lift = rng.uniform(0.8, 1.6)
            demand[w] += base * lift
            demand[w + 1] += base * lift * 0.4  # spillover week
    elif segment == "supply_constrained":
        base = rng.uniform(700, 1200)
        demand = base + rng.normal(0, 0.05 * base, n_weeks)
        n_events = int(rng.integers(10, 18))
        event_weeks = rng.choice(np.arange(n_weeks), size=n_events, replace=False)
        censored[event_weeks] = True
    else:
        raise ValueError(f"unknown segment: {segment}")

    true_demand = np.clip(demand, 0, None)
    observed = true_demand.copy()
    if segment == "supply_constrained":
        cap_frac = rng.uniform(0.55, 0.75)
        observed[censored] = np.minimum(observed[censored], np.median(true_demand) * cap_frac)
    return {
        "true_demand": np.round(true_demand).astype(int),
        "demand": np.round(observed).astype(int),
        "censored": censored,
    }


def generate(cfg: dict[str, Any]) -> pd.DataFrame:
    """Generate the full synthetic panel from config (seed, n_weeks, start_date)."""
    seed = int(cfg["seed"])
    n_weeks = int(cfg["data"]["n_weeks"])
    start = pd.Timestamp(cfg["data"]["start_date"])
    weeks = pd.date_range(start, periods=n_weeks, freq="W-MON")

    frames = []
    sku_idx = 0
    for segment, count in SEGMENTS:
        for _ in range(count):
            sku_idx += 1
            sku_id = f"SKU-{sku_idx:02d}"
            rng = np.random.default_rng(np.random.SeedSequence([seed, sku_idx]))
            sim = _simulate_sku(segment, rng, n_weeks)
            frames.append(
                pd.DataFrame(
                    {
                        "sku_id": sku_id,
                        "segment": segment,
                        "week": weeks,
                        "demand": sim["demand"],
                        "true_demand": sim["true_demand"],
                        "censored": sim["censored"],
                    }
                )
            )
    df = pd.concat(frames, ignore_index=True)
    log.info(
        "data_generated",
        extra={"ctx": {"skus": sku_idx, "weeks": n_weeks, "rows": len(df), "seed": seed}},
    )
    return df


def write_dataset(cfg: dict[str, Any]) -> str:
    """Generate and persist the dataset to the configured path. Returns the path."""
    from rx_forecast.config import resolve_path

    df = generate(cfg)
    out = resolve_path(cfg, cfg["data"]["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("data_written", extra={"ctx": {"path": str(out)}})
    return str(out)
