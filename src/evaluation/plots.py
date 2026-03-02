from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_forecast_vs_actual(df: pd.DataFrame, out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(df['horizon_step'], df['actual'], label='actual')
    plt.plot(df['horizon_step'], df['predicted'], label='predicted')
    plt.xlabel('horizon_step')
    plt.ylabel('value')
    plt.title('Forecast vs Actual')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_horizon_errors(metrics_df: pd.DataFrame, out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(metrics_df['horizon_step'], metrics_df['rmse'], label='rmse')
    plt.plot(metrics_df['horizon_step'], metrics_df['mae'], label='mae')
    plt.xlabel('horizon_step')
    plt.ylabel('error')
    plt.title('Error Across Horizons')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
