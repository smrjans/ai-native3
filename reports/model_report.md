# Baseline & Model Report

## Metrics Summary

| model                   |      rmse |       mae |       mape |
|:------------------------|----------:|----------:|-----------:|
| baseline_moving_average | 42.3019   | 32.5464   | 231.333    |
| advanced_lightgbm       |  0.221305 |  0.150915 |   0.926897 |

## Validation Strategy
- Rolling-origin backtesting with 2 folds.
- Fixed forecast horizon: 6 steps.

## Artifacts
- reports/forecast_vs_actual.png
- reports/horizon_error_curve.png
- reports/horizon_metrics.csv
- reports/backtest_metrics.csv
