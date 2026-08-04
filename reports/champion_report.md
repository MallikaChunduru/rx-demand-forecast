# Champion/Challenger Report

Synthetic data, labeled simulation. Champions were selected on 5 rolling-origin validation folds (horizon 8 weeks, seed 42); every number in the holdout tables below comes from the final untouched test window.

## Segment summary (holdout test window)

| Segment | SKUs | Champion mix | Test MASE (champ) | Test MASE (baseline) | MASE delta | Beats baseline |
|---|---|---|---|---|---|---|
| chronic_stable | 5 | sarima x5 | 0.822 | 1.14 | 27.9% | 5/5 |
| flu_seasonal | 4 | sarima x4 | 0.642 | 1.122 | 42.8% | 4/4 |
| launch_ramp | 3 | seasonal_naive x2, sarima x1 | 0.113 | 0.12 | 5.8% | 1/3 |
| patent_cliff | 3 | sarima x2, ets x1 | 0.162 | 0.334 | 51.4% | 2/3 |
| promo_spiky | 3 | seasonal_naive x2, sarima x1 | 0.638 | 0.638 | 0.1% | 1/3 |
| supply_constrained | 2 | sarima x2 | 1.417 | 1.715 | 17.4% | 2/2 |

## Per-SKU holdout results

| SKU | Segment | Champion | Val MASE | Test MASE | Baseline test MASE | Test sMAPE | Test bias |
|---|---|---|---|---|---|---|---|
| SKU-01 | chronic_stable | sarima | 0.5751 | 1.1083 | 1.3464 | 0.0379 | 0.0195 |
| SKU-02 | chronic_stable | sarima | 0.6771 | 0.8443 | 1.5976 | 0.0316 | -0.0226 |
| SKU-03 | chronic_stable | sarima | 0.8177 | 0.8085 | 0.9897 | 0.0263 | 0.021 |
| SKU-04 | chronic_stable | sarima | 0.9081 | 0.9025 | 1.1434 | 0.0313 | -0.0218 |
| SKU-05 | chronic_stable | sarima | 0.4885 | 0.4479 | 0.623 | 0.0187 | 0.0061 |
| SKU-06 | flu_seasonal | sarima | 0.8365 | 0.6845 | 1.1376 | 0.0292 | 0.0057 |
| SKU-07 | flu_seasonal | sarima | 0.6159 | 0.5758 | 0.7248 | 0.0281 | 0.0091 |
| SKU-08 | flu_seasonal | sarima | 1.069 | 0.8324 | 1.2324 | 0.0284 | 0.0262 |
| SKU-09 | flu_seasonal | sarima | 0.6951 | 0.4744 | 1.393 | 0.0248 | -0.0156 |
| SKU-10 | launch_ramp | seasonal_naive | 0.0767 | 0.1261 | 0.1261 | 0.0446 | -0.0063 |
| SKU-11 | launch_ramp | seasonal_naive | 0.0793 | 0.1315 | 0.1315 | 0.0418 | 0.0368 |
| SKU-12 | launch_ramp | sarima | 0.0811 | 0.0809 | 0.1017 | 0.0263 | 0.0022 |
| SKU-13 | patent_cliff | sarima | 0.0911 | 0.095 | 0.302 | 0.1706 | 0.047 |
| SKU-14 | patent_cliff | sarima | 0.168 | 0.1175 | 0.5296 | 0.0948 | -0.0094 |
| SKU-15 | patent_cliff | ets | 0.079 | 0.2743 | 0.171 | 0.6398 | -0.4907 |
| SKU-16 | promo_spiky | seasonal_naive | 0.6799 | 1.2799 | 1.2799 | 0.1705 | 0.1238 |
| SKU-17 | promo_spiky | sarima | 0.3678 | 0.2931 | 0.2951 | 0.0472 | 0.008 |
| SKU-18 | promo_spiky | seasonal_naive | 1.4754 | 0.3403 | 0.3403 | 0.0436 | -0.0066 |
| SKU-19 | supply_constrained | sarima | 0.6564 | 1.2179 | 1.3692 | 0.1233 | -0.0162 |
| SKU-20 | supply_constrained | sarima | 0.7935 | 1.6153 | 2.0598 | 0.13 | 0.0964 |

## Service-level framing (simulation assumptions)

Target fill rate 0.95, z = 1.6449, unit cost 12.0 USD, holding rate 0.25/yr.

| Portfolio metric | Champion | Baseline |
|---|---|---|
| Annual safety-stock holding cost (USD) | 5820.1 | 9636.19 |
| Mean achieved service on test | 0.9313 | 0.95 |

## Fit health

- Wall time: 92.15 s for 360 fit/evaluate records
- Convergence warnings caught: 25
- Non-converged fits: 25
- Fallback activations: 0
