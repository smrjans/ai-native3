from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

try:
    from pyspark.sql import SparkSession
except Exception:  # pragma: no cover
    SparkSession = None


def build_spark_session(app_name: str = 'DeviceHealthAIIngest'):
    if SparkSession is None:
        raise RuntimeError('pyspark is not available')
    return SparkSession.builder.appName(app_name).getOrCreate()


def read_telemetry(path: str, use_spark: bool = False, spark_session=None):
    p = Path(path)
    if use_spark:
        spark = spark_session or build_spark_session()
        if p.suffix.lower() == '.csv':
            return spark.read.option('header', True).option('inferSchema', True).csv(path)
        return spark.read.parquet(path)

    if p.suffix.lower() == '.csv':
        return pd.read_csv(path)
    return pd.read_parquet(path)


def write_frame(df, path: str, use_spark: bool = False) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if use_spark:
        if p.suffix.lower() == '.csv':
            df.write.mode('overwrite').option('header', True).csv(path)
        else:
            df.write.mode('overwrite').parquet(path)
        return

    if p.suffix.lower() == '.csv':
        df.to_csv(path, index=False)
    else:
        parquet_kwargs = {
            'index': False,
            'engine': 'pyarrow',
            'coerce_timestamps': 'us',
            'allow_truncated_timestamps': True,
        }
        df.to_parquet(path, **parquet_kwargs)
