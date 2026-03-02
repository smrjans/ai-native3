from __future__ import annotations

import pandas as pd

from src.data.clean import clean_telemetry


def test_clean_telemetry_clips_outliers() -> None:
    df = pd.DataFrame(
        {
            'timestamp': pd.date_range('2025-01-01', periods=10, freq='5s', tz='UTC'),
            'device_id': ['a'] * 10,
            'target_x': [1, 1, 1, 1, 1, 1, 1, 1, 1000, 1],
        }
    )
    cleaned, stats = clean_telemetry(df, 'timestamp', ['device_id', 'timestamp'], ['target_x'], 1.5)
    assert stats.clipped_values >= 1
    assert cleaned['target_x'].max() < 1000
