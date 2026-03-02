from __future__ import annotations

import numpy as np

from src.evaluation.metrics import mae, mape, rmse


def test_metrics_values() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])
    assert rmse(y_true, y_pred) > 0
    assert mae(y_true, y_pred) > 0
    assert mape(y_true, y_pred) >= 0
