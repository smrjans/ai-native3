#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

import numpy as np
import pandas as pd

from src.common import ensure_dir, load_config
from src.data.clean import clean_telemetry
from src.data.ingest import read_telemetry, write_frame
from src.data.validate import validate_frame
from src.models.registry import ModelBundle, save_bundle
from src.models.training import build_feature_frame, build_supervised, split_train_valid, train_lightgbm_multioutput


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='src/config/default.yaml')
    p.add_argument('--use-spark', action='store_true', help='Use Spark for ingest and pre-cleaning before pandas model prep')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config).raw

    paths = cfg['paths']
    data_cfg = cfg['data']
    feat_cfg = cfg['features']
    model_cfg = cfg['model']

    if args.use_spark:
        spark_df = read_telemetry(paths['raw_data'], use_spark=True)
        try:
            from pyspark.sql import functions as F
        except Exception as exc:  # pragma: no cover
            raise RuntimeError('Spark mode requested but pyspark functions are unavailable') from exc

        spark_df = (
            spark_df.withColumn(data_cfg['timestamp_col'], F.to_timestamp(F.col(data_cfg['timestamp_col'])))
            .dropDuplicates(data_cfg['duplicate_subset'])
            .orderBy(data_cfg['device_col'], data_cfg['timestamp_col'])
        )
        df = spark_df.toPandas()
        # Keep UTC semantics after Spark->pandas handoff.
        df[data_cfg['timestamp_col']] = pd.to_datetime(df[data_cfg['timestamp_col']], utc=True)
    else:
        df = read_telemetry(paths['raw_data'], use_spark=False)

    if df.empty:
        raise RuntimeError('Raw data is empty')

    target_cols = [c for c in df.columns if c.startswith(data_cfg['target_prefix'])]
    if not target_cols:
        raise RuntimeError('No target columns found (expected prefix target_)')

    report = validate_frame(
        df,
        timestamp_col=data_cfg['timestamp_col'],
        device_col=data_cfg['device_col'],
        freq_seconds=data_cfg['frequency_seconds'],
        duplicate_subset=data_cfg['duplicate_subset'],
    )
    print('validation_report:', report.to_dict())

    cleaned, cleaning_stats = clean_telemetry(
        df,
        timestamp_col=data_cfg['timestamp_col'],
        duplicate_subset=data_cfg['duplicate_subset'],
        target_cols=target_cols,
        outlier_iqr_multiplier=cfg['cleaning']['outlier_iqr_multiplier'],
    )
    print('cleaning_stats:', cleaning_stats)
    write_frame(cleaned, paths['cleaned_data'])

    feat_df = build_feature_frame(
        df=cleaned,
        device_col=data_cfg['device_col'],
        timestamp_col=data_cfg['timestamp_col'],
        target_cols=target_cols,
        lag_steps=feat_cfg['lag_steps'],
        rolling_windows=feat_cfg['rolling_windows'],
        fourier_daily=feat_cfg['fourier_orders']['daily'],
        fourier_weekly=feat_cfg['fourier_orders']['weekly'],
    )

    horizon_steps = int(cfg['forecast']['horizon_steps'])
    supervised = build_supervised(feat_df, target_cols=target_cols, horizon_steps=horizon_steps, timestamp_col=data_cfg['timestamp_col'])

    if supervised.X.shape[0] < 10:
        raise RuntimeError('Not enough supervised samples; provide more history')

    X_train, X_valid, y_train, y_valid = split_train_valid(supervised)

    model = train_lightgbm_multioutput(X_train, y_train, model_cfg['lightgbm'])
    valid_pred = model.predict(X_valid)
    valid_rmse = float(np.sqrt(np.mean((y_valid - valid_pred) ** 2)))
    print('valid_rmse:', round(valid_rmse, 6))

    ensure_dir(Path(paths['model_path']).parent)
    bundle = ModelBundle(
        model=model,
        feature_columns=supervised.feature_columns,
        target_columns=target_cols,
        horizon_steps=horizon_steps,
        metadata={'valid_rmse': valid_rmse, 'schema_version': '1.0.0', 'model_backend': getattr(model, 'backend', 'unknown')},
    )
    save_bundle(bundle, paths['model_path'])
    print('saved_model:', paths['model_path'])


if __name__ == '__main__':
    main()
