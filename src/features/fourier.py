from __future__ import annotations

import numpy as np
import pandas as pd


def add_fourier_terms(df: pd.DataFrame, timestamp_col: str, daily_order: int = 3, weekly_order: int = 2) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out[timestamp_col], utc=True)
    sec_day = ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second
    day_fraction = sec_day / 86400.0
    week_fraction = (ts.dt.dayofweek + day_fraction) / 7.0

    for k in range(1, daily_order + 1):
        out[f'fourier_day_sin_{k}'] = np.sin(2 * np.pi * k * day_fraction)
        out[f'fourier_day_cos_{k}'] = np.cos(2 * np.pi * k * day_fraction)

    for k in range(1, weekly_order + 1):
        out[f'fourier_week_sin_{k}'] = np.sin(2 * np.pi * k * week_fraction)
        out[f'fourier_week_cos_{k}'] = np.cos(2 * np.pi * k * week_fraction)

    return out
