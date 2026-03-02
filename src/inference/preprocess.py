from __future__ import annotations

import pandas as pd

from src.models.training import build_feature_frame


def build_inference_features(
    df: pd.DataFrame,
    device_col: str,
    timestamp_col: str,
    target_cols: list[str],
    lag_steps: list[int],
    rolling_windows: list[int],
    fourier_daily: int,
    fourier_weekly: int,
    feature_columns: list[str],
) -> pd.DataFrame:
    feat_df = build_feature_frame(
        df=df,
        device_col=device_col,
        timestamp_col=timestamp_col,
        target_cols=target_cols,
        lag_steps=lag_steps,
        rolling_windows=rolling_windows,
        fourier_daily=fourier_daily,
        fourier_weekly=fourier_weekly,
    )
    for col in feature_columns:
        if col not in feat_df.columns:
            feat_df[col] = 0.0
    return feat_df[feature_columns].fillna(0.0)
