from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.evaluation.metrics import mae, mape, rmse


@dataclass
class BacktestResult:
    metrics: pd.DataFrame
    predictions: pd.DataFrame


class Backtester:
    def __init__(self, model, folds: int = 3):
        self.model = model
        self.folds = folds

    def run(self, X: np.ndarray, y: np.ndarray) -> BacktestResult:
        n = X.shape[0]
        fold_size = max(1, n // (self.folds + 1))
        rows = []
        pred_rows = []

        for f in range(1, self.folds + 1):
            cut = fold_size * f
            if cut >= n:
                break
            X_train, X_test = X[:cut], X[cut: min(cut + fold_size, n)]
            y_train, y_test = y[:cut], y[cut: min(cut + fold_size, n)]

            model = self.model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            rows.append({'fold': f, 'rmse': rmse(y_test, y_pred), 'mae': mae(y_test, y_pred), 'mape': mape(y_test, y_pred)})
            pred_rows.append(pd.DataFrame({'fold': f, 'row_id': np.arange(len(y_test)), 'y_true_mean': y_test.mean(axis=1), 'y_pred_mean': y_pred.mean(axis=1)}))

        pred_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
        return BacktestResult(metrics=pd.DataFrame(rows), predictions=pred_df)
