from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.backtesting import Backtester
from src.evaluation.metrics import horizon_metrics, smape
from src.evaluation.plots import plot_forecast_vs_actual, plot_horizon_errors


class MeanModel:
    def fit(self, X, y):
        self.mu = y.mean(axis=0)
        return self

    def predict(self, X):
        return np.repeat(self.mu.reshape(1, -1), X.shape[0], axis=0)


def test_backtester_and_metrics(tmp_path: Path) -> None:
    X = np.random.randn(50, 4)
    y = np.random.randn(50, 6)
    bt = Backtester(MeanModel(), folds=2)
    result = bt.run(X, y)
    assert not result.metrics.empty

    hm = horizon_metrics(y, y, horizon_steps=3, n_targets=2)
    assert len(hm) == 3
    assert smape(np.array([1.0]), np.array([1.0])) == 0.0


def test_plot_functions(tmp_path: Path) -> None:
    f1 = tmp_path / 'fva.png'
    f2 = tmp_path / 'he.png'
    df = pd.DataFrame({'horizon_step': [1, 2, 3], 'actual': [1.0, 2.0, 3.0], 'predicted': [1.1, 1.9, 3.2]})
    m = pd.DataFrame({'horizon_step': [1, 2, 3], 'rmse': [1.0, 2.0, 1.5], 'mae': [0.8, 1.7, 1.2]})
    plot_forecast_vs_actual(df, str(f1))
    plot_horizon_errors(m, str(f2))
    assert f1.exists() and f2.exists()
