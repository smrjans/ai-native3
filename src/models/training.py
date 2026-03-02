from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from src.features.fourier import add_fourier_terms
from src.features.lag_rolling import add_lag_features, add_rolling_features
from src.features.time_features import add_time_features
from src.models.lightgbm_multioutput import LightGBMMultiOutputModel


@dataclass
class TrainingMatrices:
    X: np.ndarray
    y: np.ndarray
    feature_columns: list[str]
    target_columns: list[str]


def build_feature_frame(
    df: pd.DataFrame,
    device_col: str,
    timestamp_col: str,
    target_cols: list[str],
    lag_steps: list[int],
    rolling_windows: list[int],
    fourier_daily: int,
    fourier_weekly: int,
) -> pd.DataFrame:
    out = df.copy()
    out = add_time_features(out, timestamp_col)
    out = add_fourier_terms(out, timestamp_col, fourier_daily, fourier_weekly)
    out = add_lag_features(out, device_col, target_cols, lag_steps)
    out = add_rolling_features(out, device_col, target_cols, rolling_windows)
    categorical_cols = [c for c in out.select_dtypes(include=['object', 'category']).columns if c != timestamp_col]
    if device_col not in categorical_cols:
        categorical_cols.append(device_col)
    categorical_cols = sorted(set(categorical_cols))
    out = pd.get_dummies(out, columns=categorical_cols, prefix=[f'cat_{c}' for c in categorical_cols])
    return out


def build_supervised(
    feat_df: pd.DataFrame,
    target_cols: list[str],
    horizon_steps: int,
    timestamp_col: str = 'timestamp',
) -> TrainingMatrices:
    df = feat_df.sort_values(timestamp_col).copy()

    y_cols: list[str] = []
    for t in target_cols:
        for h in range(1, horizon_steps + 1):
            col = f'{t}_tplus_{h}'
            df[col] = df[t].shift(-h)
            y_cols.append(col)

    feature_columns = [c for c in df.columns if c not in target_cols + y_cols + [timestamp_col]]
    model_df = df[feature_columns + y_cols].dropna()

    X = model_df[feature_columns].to_numpy(dtype=float)
    y = model_df[y_cols].to_numpy(dtype=float)
    return TrainingMatrices(X=X, y=y, feature_columns=feature_columns, target_columns=target_cols)


def train_lightgbm_multioutput(X: np.ndarray, y: np.ndarray, lgbm_params: dict) -> LightGBMMultiOutputModel:
    model = LightGBMMultiOutputModel(params=lgbm_params)
    return model.fit(X, y)


def split_train_valid(m: TrainingMatrices, valid_ratio: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = m.X.shape[0]
    cut = int(n * (1 - valid_ratio))
    return m.X[:cut], m.X[cut:], m.y[:cut], m.y[cut:]
