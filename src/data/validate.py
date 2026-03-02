from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd


@dataclass
class ValidationReport:
    missing_timestamps: int
    duplicate_rows: int
    null_timestamps: int
    null_device_ids: int
    violations: List[str]

    def to_dict(self) -> Dict[str, int | List[str]]:
        return {
            'missing_timestamps': self.missing_timestamps,
            'duplicate_rows': self.duplicate_rows,
            'null_timestamps': self.null_timestamps,
            'null_device_ids': self.null_device_ids,
            'violations': self.violations,
        }


def detect_missing_timestamps(
    df: pd.DataFrame,
    timestamp_col: str,
    device_col: str,
    freq_seconds: int,
) -> int:
    missing_total = 0
    for _, g in df.sort_values([device_col, timestamp_col]).groupby(device_col):
        ts = pd.to_datetime(g[timestamp_col], utc=True)
        if ts.empty:
            continue
        expected = pd.date_range(ts.min(), ts.max(), freq=f'{freq_seconds}s', tz='UTC')
        missing_total += len(expected.difference(pd.DatetimeIndex(ts)))
    return int(missing_total)


def validate_frame(
    df: pd.DataFrame,
    timestamp_col: str,
    device_col: str,
    freq_seconds: int,
    duplicate_subset: list[str],
) -> ValidationReport:
    violations: list[str] = []
    null_ts = int(df[timestamp_col].isna().sum())
    null_device = int(df[device_col].isna().sum())
    dupes = int(df.duplicated(subset=duplicate_subset).sum())

    missing = detect_missing_timestamps(df, timestamp_col, device_col, freq_seconds)

    if null_ts:
        violations.append('null timestamps found')
    if null_device:
        violations.append('null device_id found')
    if dupes:
        violations.append('duplicate key rows found')
    if missing:
        violations.append('timestamp gaps found')

    return ValidationReport(
        missing_timestamps=missing,
        duplicate_rows=dupes,
        null_timestamps=null_ts,
        null_device_ids=null_device,
        violations=violations,
    )
