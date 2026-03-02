from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd

from src.inference.preprocess import build_inference_features
from src.models.registry import ModelBundle


class Predictor:
    def __init__(self, bundle: ModelBundle, config: dict):
        self.bundle = bundle
        self.config = config

    def predict(self, device_id: str, history_df: pd.DataFrame, forecast_start: str | None = None) -> pd.DataFrame:
        timestamp_col = self.config['data']['timestamp_col']
        device_col = self.config['data']['device_col']
        target_cols = [c for c in history_df.columns if c.startswith(self.config['data']['target_prefix'])]

        feats = build_inference_features(
            df=history_df,
            device_col=device_col,
            timestamp_col=timestamp_col,
            target_cols=target_cols,
            lag_steps=self.config['features']['lag_steps'],
            rolling_windows=self.config['features']['rolling_windows'],
            fourier_daily=self.config['features']['fourier_orders']['daily'],
            fourier_weekly=self.config['features']['fourier_orders']['weekly'],
            feature_columns=self.bundle.feature_columns,
        )
        X = feats.tail(1).to_numpy(dtype=float)
        yhat = self.bundle.model.predict(X).reshape(-1)

        horizon = self.bundle.horizon_steps
        generated_at = pd.Timestamp.now(tz=timezone.utc)
        start_ts = pd.to_datetime(forecast_start, utc=True) if forecast_start else pd.to_datetime(history_df[timestamp_col], utc=True).max()

        rows = []
        n_targets = len(self.bundle.target_columns)
        for t_idx, t_name in enumerate(self.bundle.target_columns):
            for h in range(1, horizon + 1):
                idx = (t_idx * horizon) + (h - 1)
                rows.append(
                    {
                        'generated_at': generated_at,
                        'device_id': device_id,
                        'target_name': t_name,
                        'horizon_step': h,
                        'forecast_timestamp': start_ts + pd.Timedelta(seconds=5 * h),
                        'yhat': float(yhat[idx]) if idx < yhat.shape[0] else float(np.nan),
                    }
                )

        return pd.DataFrame(rows)
