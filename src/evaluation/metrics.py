from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), eps)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)


def horizon_metrics(y_true: np.ndarray, y_pred: np.ndarray, horizon_steps: int, n_targets: int) -> pd.DataFrame:
    rows = []
    for h in range(horizon_steps):
        idxs = [h + k * horizon_steps for k in range(n_targets)]
        yt = y_true[:, idxs]
        yp = y_pred[:, idxs]
        rows.append({'horizon_step': h + 1, 'rmse': rmse(yt, yp), 'mae': mae(yt, yp), 'mape': mape(yt, yp), 'smape': smape(yt, yp)})
    return pd.DataFrame(rows)
