from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from src.api import main


class DummyPredictor:
    def predict(self, device_id: str, history_df: pd.DataFrame, forecast_start=None):
        return pd.DataFrame(
            {
                'generated_at': ['2025-01-01T00:00:00Z'],
                'device_id': [device_id],
                'target_name': ['target_temp'],
                'horizon_step': [1],
                'forecast_timestamp': ['2025-01-01T00:00:05Z'],
                'yhat': [1.23],
            }
        )


def test_forecast_endpoint(monkeypatch):
    monkeypatch.setattr(main, '_load_predictor', lambda: DummyPredictor())
    client = TestClient(main.app)
    payload = {'device_id': 'd1', 'history': [{'timestamp': '2025-01-01T00:00:00Z', 'device_id': 'd1', 'target_temp': 1.0}]}
    r = client.post('/forecast', json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body['device_id'] == 'd1'
    assert len(body['forecasts']) == 1
