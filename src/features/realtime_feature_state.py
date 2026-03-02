from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np
import pandas as pd


@dataclass
class FeatureState:
    lag_steps: list[int]
    rolling_windows: list[int]
    target_cols: list[str]
    buffers: Dict[str, Dict[str, deque]] = field(default_factory=lambda: defaultdict(dict))

    def _ensure(self, device_id: str) -> None:
        if device_id in self.buffers:
            return
        max_len = max(max(self.lag_steps, default=1), max(self.rolling_windows, default=1)) + 5
        self.buffers[device_id] = {t: deque(maxlen=max_len) for t in self.target_cols}

    def update(self, record: Dict[str, Any]) -> None:
        device_id = str(record['device_id'])
        self._ensure(device_id)
        for t in self.target_cols:
            self.buffers[device_id][t].append(float(record[t]))

    def compute_features(self, device_id: str, now_ts: str | pd.Timestamp) -> Dict[str, float]:
        self._ensure(device_id)
        feats: Dict[str, float] = {}
        ts = pd.Timestamp(now_ts, tz='UTC')
        feats['hour'] = ts.hour
        feats['minute'] = ts.minute
        feats['day_of_week'] = ts.dayofweek
        feats['is_weekend'] = 1 if ts.dayofweek >= 5 else 0

        for t in self.target_cols:
            buf = list(self.buffers[device_id][t])
            for lag in self.lag_steps:
                feats[f'{t}_lag_{lag}'] = buf[-lag] if len(buf) >= lag else np.nan
            for w in self.rolling_windows:
                arr = np.asarray(buf[-w:], dtype=float) if len(buf) >= 1 else np.asarray([], dtype=float)
                feats[f'{t}_roll_mean_{w}'] = float(np.nanmean(arr)) if arr.size else np.nan
                feats[f'{t}_roll_std_{w}'] = float(np.nanstd(arr)) if arr.size else np.nan
                feats[f'{t}_roll_min_{w}'] = float(np.nanmin(arr)) if arr.size else np.nan
                feats[f'{t}_roll_max_{w}'] = float(np.nanmax(arr)) if arr.size else np.nan
        return feats
