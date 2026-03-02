from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class CleaningStats:
    dropped_duplicates: int
    clipped_values: int


def normalize_time(df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    out = df.copy()
    out[timestamp_col] = pd.to_datetime(out[timestamp_col], utc=True)
    return out


def drop_duplicates(df: pd.DataFrame, subset: list[str]) -> tuple[pd.DataFrame, int]:
    before = len(df)
    out = df.drop_duplicates(subset=subset).copy()
    return out, before - len(out)


def clip_outliers_iqr(df: pd.DataFrame, cols: Iterable[str], multiplier: float = 3.0) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    clipped = 0
    for col in cols:
        s = out[col].astype(float)
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if np.isclose(iqr, 0.0):
            # Degenerate distribution fallback: use wide percentile clipping.
            lo = s.quantile(0.01)
            hi = s.quantile(0.99)
            mask = (s < lo) | (s > hi)
            clipped += int(mask.sum())
            out[col] = s.clip(lo, hi)
            continue
        lo = q1 - multiplier * iqr
        hi = q3 + multiplier * iqr
        mask = (s < lo) | (s > hi)
        clipped += int(mask.sum())
        out[col] = s.clip(lo, hi)
    return out, clipped


def clean_telemetry(
    df: pd.DataFrame,
    timestamp_col: str,
    duplicate_subset: list[str],
    target_cols: list[str],
    outlier_iqr_multiplier: float,
) -> tuple[pd.DataFrame, CleaningStats]:
    out = normalize_time(df, timestamp_col)
    out, dropped = drop_duplicates(out, duplicate_subset)
    out, clipped = clip_outliers_iqr(out, target_cols, outlier_iqr_multiplier)
    return out, CleaningStats(dropped_duplicates=dropped, clipped_values=clipped)
