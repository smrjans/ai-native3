from __future__ import annotations

import pandas as pd

from src.data.validate import detect_missing_timestamps, validate_frame


def test_detect_missing_timestamps() -> None:
    ts = pd.to_datetime(['2025-01-01T00:00:00Z', '2025-01-01T00:00:05Z', '2025-01-01T00:00:15Z'])
    df = pd.DataFrame({'timestamp': ts, 'device_id': ['a', 'a', 'a']})
    missing = detect_missing_timestamps(df, 'timestamp', 'device_id', 5)
    assert missing == 1


def test_validate_duplicates() -> None:
    ts = pd.to_datetime(['2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z'])
    df = pd.DataFrame({'timestamp': ts, 'device_id': ['a', 'a']})
    r = validate_frame(df, 'timestamp', 'device_id', 5, ['device_id', 'timestamp'])
    assert r.duplicate_rows == 1
