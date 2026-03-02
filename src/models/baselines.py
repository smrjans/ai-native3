from __future__ import annotations

import numpy as np


def persistence_forecast(last_values: np.ndarray, horizon: int) -> np.ndarray:
    if last_values.ndim == 1:
        last_values = last_values.reshape(1, -1)
    return np.repeat(last_values[:, None, :], horizon, axis=1)


def moving_average_forecast(history: np.ndarray, horizon: int, window: int = 60) -> np.ndarray:
    if history.ndim != 2:
        raise ValueError('history should be 2D with shape [time, targets]')
    tail = history[-window:] if history.shape[0] >= window else history
    avg = tail.mean(axis=0)
    return np.repeat(avg.reshape(1, -1), horizon, axis=0)
