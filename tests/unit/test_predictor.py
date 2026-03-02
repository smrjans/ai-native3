from __future__ import annotations

import numpy as np
import pandas as pd

from src.inference.predictor import Predictor
from src.models.registry import ModelBundle


class DummyModel:
    def predict(self, X):
        return np.ones((X.shape[0], 6))


def test_predictor_shape() -> None:
    cfg = {
        'data': {'timestamp_col': 'timestamp', 'device_col': 'device_id', 'target_prefix': 'target_'},
        'features': {'lag_steps': [1], 'rolling_windows': [2], 'fourier_orders': {'daily': 1, 'weekly': 1}},
    }
    bundle = ModelBundle(model=DummyModel(), feature_columns=['hour', 'minute'], target_columns=['target_a', 'target_b'], horizon_steps=3, metadata={})
    p = Predictor(bundle=bundle, config=cfg)

    hist = pd.DataFrame(
        {
            'timestamp': pd.date_range('2025-01-01', periods=5, freq='5s', tz='UTC'),
            'device_id': ['d1'] * 5,
            'target_a': [1, 2, 3, 4, 5],
            'target_b': [2, 3, 4, 5, 6],
        }
    )
    out = p.predict('d1', hist)
    assert len(out) == 6
    assert set(out.columns) >= {'horizon_step', 'yhat'}
