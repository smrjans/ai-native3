from __future__ import annotations

import pandas as pd


def add_lag_features(
    df: pd.DataFrame,
    device_col: str,
    target_cols: list[str],
    lag_steps: list[int],
) -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values([device_col, 'timestamp']).copy()
    for target in target_cols:
        for lag in lag_steps:
            out[f'{target}_lag_{lag}'] = out.groupby(device_col)[target].shift(lag)
    return out


def add_rolling_features(
    df: pd.DataFrame,
    device_col: str,
    target_cols: list[str],
    windows: list[int],
) -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values([device_col, 'timestamp']).copy()
    for target in target_cols:
        for w in windows:
            grp = out.groupby(device_col)[target]
            out[f'{target}_roll_mean_{w}'] = grp.shift(1).rolling(w).mean()
            out[f'{target}_roll_std_{w}'] = grp.shift(1).rolling(w).std()
            out[f'{target}_roll_min_{w}'] = grp.shift(1).rolling(w).min()
            out[f'{target}_roll_max_{w}'] = grp.shift(1).rolling(w).max()
    return out
