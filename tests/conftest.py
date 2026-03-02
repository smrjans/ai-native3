from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_df() -> pd.DataFrame:
    n = 400
    ts = pd.date_range('2025-01-01', periods=n, freq='5s', tz='UTC')
    device = ['dev-a'] * n
    t1 = np.sin(np.arange(n) / 15.0) + 10
    t2 = np.cos(np.arange(n) / 11.0) + 20
    return pd.DataFrame({'timestamp': ts, 'device_id': device, 'target_temp': t1, 'target_pressure': t2})
