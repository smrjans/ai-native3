from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.ingest import read_telemetry, write_frame
from src.models.baselines import moving_average_forecast, persistence_forecast


def test_ingest_read_write_parquet(tmp_path: Path) -> None:
    df = pd.DataFrame({'timestamp': pd.date_range('2025-01-01', periods=3, freq='5s', tz='UTC'), 'device_id': ['a', 'a', 'a'], 'target_a': [1.0, 2.0, 3.0]})
    out = tmp_path / 'x.parquet'
    write_frame(df, str(out), use_spark=False)
    got = read_telemetry(str(out), use_spark=False)
    assert len(got) == 3


def test_baselines_shape() -> None:
    last = np.array([1.0, 2.0])
    p = persistence_forecast(last, 4)
    assert p.shape == (1, 4, 2)

    hist = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    m = moving_average_forecast(hist, 5, window=2)
    assert m.shape == (5, 2)
