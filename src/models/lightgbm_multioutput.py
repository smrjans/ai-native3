from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None


@dataclass
class LightGBMMultiOutputModel:
    params: dict
    model: MultiOutputRegressor | None = None
    backend: str = 'lightgbm'

    def fit(self, X: np.ndarray, y: np.ndarray):
        estimator = None
        use_lightgbm = os.getenv('DEVICEHEALTHAI_USE_LIGHTGBM', '0') == '1'
        if use_lightgbm and LGBMRegressor is not None:
            try:
                estimator = LGBMRegressor(**self.params)
                self.backend = 'lightgbm'
            except Exception:
                estimator = None

        if estimator is None:
            self.backend = 'sklearn_fallback'
            estimator = Ridge(alpha=1.0, random_state=int(self.params.get('random_state', 42)))

        try:
            self.model = MultiOutputRegressor(estimator)
            self.model.fit(X, y)
        except Exception:
            self.backend = 'sklearn_fallback'
            self.model = MultiOutputRegressor(Ridge(alpha=1.0, random_state=42))
            self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError('Model not fitted')
        return self.model.predict(X)
