#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

import pandas as pd

from src.common import load_config
from src.data.ingest import read_telemetry
from src.evaluation.backtesting import Backtester
from src.evaluation.metrics import horizon_metrics, mae, mape, rmse
from src.evaluation.plots import plot_forecast_vs_actual, plot_horizon_errors
from src.models.baselines import moving_average_forecast
from src.models.registry import load_bundle
from src.models.training import build_feature_frame, build_supervised


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='src/config/default.yaml')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config).raw

    df = read_telemetry(cfg['paths']['cleaned_data'], use_spark=False)
    target_cols = [c for c in df.columns if c.startswith(cfg['data']['target_prefix'])]

    feat_df = build_feature_frame(
        df=df,
        device_col=cfg['data']['device_col'],
        timestamp_col=cfg['data']['timestamp_col'],
        target_cols=target_cols,
        lag_steps=cfg['features']['lag_steps'],
        rolling_windows=cfg['features']['rolling_windows'],
        fourier_daily=cfg['features']['fourier_orders']['daily'],
        fourier_weekly=cfg['features']['fourier_orders']['weekly'],
    )
    supervised = build_supervised(feat_df, target_cols, cfg['forecast']['horizon_steps'], cfg['data']['timestamp_col'])

    bundle = load_bundle(cfg['paths']['model_path'])
    adv_model = bundle.model
    bt = Backtester(model=adv_model, folds=cfg['forecast']['fold_count'])
    bt_result = bt.run(supervised.X, supervised.y)

    y_pred_adv = adv_model.predict(supervised.X)
    y_true = supervised.y

    n_targets = len(target_cols)
    h = cfg['forecast']['horizon_steps']
    horizon_df = horizon_metrics(y_true, y_pred_adv, h, n_targets)

    baseline_preds = []
    for i in range(supervised.X.shape[0]):
        start = max(0, i - cfg['model']['baseline_ma_window'])
        history = y_true[start:i + 1, :n_targets]
        if history.size == 0:
            history = y_true[i:i + 1, :n_targets]
        baseline = moving_average_forecast(history, h, window=cfg['model']['baseline_ma_window'])
        # Convert [horizon, targets] into target-major flattened layout used by supervised labels.
        baseline_preds.append(baseline.T.reshape(-1))
    y_pred_base = pd.DataFrame(baseline_preds).to_numpy()

    metrics = pd.DataFrame(
        [
            {'model': 'baseline_moving_average', 'rmse': rmse(y_true, y_pred_base), 'mae': mae(y_true, y_pred_base), 'mape': mape(y_true, y_pred_base)},
            {'model': 'advanced_lightgbm', 'rmse': rmse(y_true, y_pred_adv), 'mae': mae(y_true, y_pred_adv), 'mape': mape(y_true, y_pred_adv)},
        ]
    )

    Path(cfg['paths']['metrics_path']).parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(cfg['paths']['metrics_path'], index=False)
    horizon_df.to_csv('reports/horizon_metrics.csv', index=False)
    bt_result.metrics.to_csv('reports/backtest_metrics.csv', index=False)
    bt_result.predictions.to_csv('reports/backtest_predictions.csv', index=False)

    sample = pd.DataFrame({'horizon_step': range(1, h + 1), 'actual': y_true[0, :h], 'predicted': y_pred_adv[0, :h]})
    plot_forecast_vs_actual(sample, 'reports/forecast_vs_actual.png')
    plot_horizon_errors(horizon_df, 'reports/horizon_error_curve.png')

    report_text = f"""# Baseline & Model Report

## Metrics Summary

{metrics.to_markdown(index=False)}

## Validation Strategy
- Rolling-origin backtesting with {cfg['forecast']['fold_count']} folds.
- Fixed forecast horizon: {h} steps.

## Artifacts
- reports/forecast_vs_actual.png
- reports/horizon_error_curve.png
- reports/horizon_metrics.csv
- reports/backtest_metrics.csv
"""
    Path(cfg['paths']['report_path']).write_text(report_text, encoding='utf-8')
    print('evaluation_complete')


if __name__ == '__main__':
    main()
