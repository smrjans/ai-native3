from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.common import load_config
from src.inference.predictor import Predictor
from src.models.registry import load_bundle


class ForecastRequest(BaseModel):
    device_id: str
    history: list[dict[str, Any]] = Field(default_factory=list)
    forecast_start: str | None = None


app = FastAPI(title='DeviceHealthAI Forecast API', version='1.0.0')


@lru_cache(maxsize=1)
def _load_predictor() -> Predictor:
    cfg = load_config('src/config/default.yaml').raw
    bundle = load_bundle(cfg['paths']['model_path'])
    return Predictor(bundle=bundle, config=cfg)


@app.get('/health')
def health() -> dict[str, str]:
    return {'status': 'ok'}


@app.post('/forecast')
def forecast(payload: ForecastRequest) -> dict[str, Any]:
    predictor = _load_predictor()
    history_df = pd.DataFrame(payload.history)
    preds = predictor.predict(payload.device_id, history_df, payload.forecast_start)

    return {
        'generated_at': str(preds['generated_at'].iloc[0]) if not preds.empty else None,
        'device_id': payload.device_id,
        'forecasts': preds.to_dict(orient='records'),
    }
