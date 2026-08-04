# ADR-001: statsmodels SARIMA/ETS over Prophet or deep learning

Status: accepted

## Context

We forecast ~20 weekly pharma SKU series, 4 years of history each, horizon
8 weeks. Seasonality is known and annual (period 52). The consumers are
supply planners who need to understand why a number moved.

## Decision

Use statsmodels: ETS (Holt-Winters) and SARIMAX (with Fourier-term
seasonality for the weekly period), competing against a seasonal-naive
baseline. No Prophet, no gradient boosting, no neural networks in v1.

## Mechanism, not authority

- Series this short (208 points) and this aggregated carry limited signal.
  ETS and ARIMA estimate a handful of parameters each; models with hundreds
  or more parameters have nothing to learn from here that survives a
  rolling-origin evaluation.
- Every parameter in ETS/SARIMA has a planner-explainable meaning (level,
  trend damping, seasonal effect, error autocorrelation). When a forecast
  jumps, we can say which component moved. That matters in a regulated
  supply chain more than a marginal accuracy delta.
- statsmodels is a pure-Python/NumPy dependency already in the stack.
  Prophet drags in a compiled Stan backend; torch is two orders of
  magnitude more dependency surface. Both raise the ops cost of a tool
  whose entire fit budget is 90 seconds.
- The backtest is the insurance policy: if these boring models were losing
  to the baseline everywhere, the harness would say so. It says the
  opposite on 4 of 6 segments (see reports/champion_report.md), and where
  they do not win, we ship the baseline as champion.

## When we would revisit

Exogenous regressors (promo calendar, epidemiology feeds) are the trigger.
ARIMAX can take a few regressors, but promo effects are nonlinear and
interaction-heavy; that is when Prophet-style decomposition or gradient
boosting on lagged features earns its complexity. See the pivot note in
the README.

## Consequences

- Fast, interpretable, dependency-light v1.
- Promo weeks are systematically under-forecast (measured bias on
  promo_spiky SKUs); accepted and monitored rather than modeled in v1.
