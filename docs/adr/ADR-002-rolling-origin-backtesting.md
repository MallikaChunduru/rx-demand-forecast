# ADR-002: rolling-origin backtesting over a single train/test split

Status: accepted

## Context

Model selection needs an estimate of out-of-sample error per SKU, and the
portfolio contains regime changes (launches, patent cliffs, promos) that
make any single window unrepresentative.

## Decision

Evaluate every model on 5 rolling-origin validation folds (expanding
window, origins stepping back 8 weeks at a time), select the champion per
SKU on mean validation MASE, then report once on a final 8-week test
window that no selection decision ever saw.

## Mechanism, not authority

- A single split is one draw from the distribution of forecast errors.
  With 8-week windows on spiky series, a lucky window can flip the model
  ranking; SKU-18's validation MASE ranged from far above to far below 1
  across folds. Averaging over 5 origins measures ranking stability
  instead of window luck.
- Expanding windows mirror production: each fold trains on exactly the
  data that would have existed at that origin. Nothing from the future of
  an origin leaks into its training slice, which is enforced by
  construction in make_folds and by tests.
- Keeping the last window untouched is the honesty mechanism: selection on
  validation folds, one shot at the test window. The framework enforces it
  in code: select_champions raises if a test record is passed in. The cost
  is real and accepted: SKU-15's champion looked best on validation and
  still lost to the baseline on the holdout, and that stays in the report.

## Consequences

- 6x the fit cost of a single split (mitigated by fast model fits).
- Per-fold distributions become available for the service-level analysis,
  which sizes safety stock from validation-fold error sigma.
