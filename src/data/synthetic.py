from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class GenStats:
    rows_generated: int
    rows_after_anomalies: int
    missing_points_introduced: int
    duplicate_rows_introduced: int
    outliers_introduced: int


def build_base_frame(devices: int, hours: int, freq_seconds: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_steps = max(1, int((hours * 3600) / freq_seconds))
    start = pd.Timestamp('2025-01-01T00:00:00Z')
    ts = pd.date_range(start=start, periods=n_steps, freq=f'{freq_seconds}s', tz='UTC')

    frames = []
    for i in range(devices):
        device_id = f'device-{i:03d}'
        x = np.arange(n_steps)

        daily = np.sin(2 * np.pi * (x % (86400 // freq_seconds)) / (86400 // freq_seconds))
        short_cycle = np.sin(2 * np.pi * x / 120.0)
        long_cycle = np.cos(2 * np.pi * x / 720.0)
        drift = x * 0.00005

        temp = 35 + 2.2 * daily + 0.8 * short_cycle + drift + rng.normal(0, 0.2, size=n_steps)
        pressure = 102 + 1.4 * long_cycle + 0.5 * daily + rng.normal(0, 0.15, size=n_steps)
        vibration = 5 + 0.7 * short_cycle + 0.3 * long_cycle + rng.normal(0, 0.1, size=n_steps)

        frames.append(
            pd.DataFrame(
                {
                    'timestamp': ts,
                    'device_id': device_id,
                    'target_temp': temp.astype(float),
                    'target_pressure': pressure.astype(float),
                    'target_vibration': vibration.astype(float),
                    'ambient_humidity': (45 + 10 * daily + rng.normal(0, 1.2, n_steps)).astype(float),
                    'firmware_version': 'v1.0.0' if i % 2 == 0 else 'v1.1.0',
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def inject_anomalies(df: pd.DataFrame, missing_rate: float, duplicate_rate: float, outlier_rate: float, seed: int) -> tuple[pd.DataFrame, GenStats]:
    rng = np.random.default_rng(seed + 7)
    out = df.copy()
    rows_generated = len(out)

    missing_n = int(rows_generated * max(0.0, missing_rate))
    if missing_n > 0:
        drop_idx = rng.choice(out.index.to_numpy(), size=missing_n, replace=False)
        out = out.drop(index=drop_idx).reset_index(drop=True)

    dup_n = int(rows_generated * max(0.0, duplicate_rate))
    if dup_n > 0 and len(out) > 0:
        dup_idx = rng.choice(out.index.to_numpy(), size=min(dup_n, len(out)), replace=False)
        out = pd.concat([out, out.iloc[dup_idx]], ignore_index=True)

    target_cols = [c for c in out.columns if c.startswith('target_')]
    outlier_n = int(len(out) * max(0.0, outlier_rate))
    if outlier_n > 0 and target_cols:
        outlier_idx = rng.choice(out.index.to_numpy(), size=min(outlier_n, len(out)), replace=False)
        for c in target_cols:
            scale = max(float(out[c].std()), 1.0) * 8.0
            out.loc[outlier_idx, c] = out.loc[outlier_idx, c] + rng.normal(0, scale, size=len(outlier_idx))

    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    stats = GenStats(
        rows_generated=rows_generated,
        rows_after_anomalies=len(out),
        missing_points_introduced=missing_n,
        duplicate_rows_introduced=dup_n,
        outliers_introduced=outlier_n,
    )
    return out, stats


def write_output(df: pd.DataFrame, output_path: str) -> None:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == '.csv':
        df.to_csv(p, index=False)
    else:
        df.to_parquet(
            p,
            index=False,
            engine='pyarrow',
            coerce_timestamps='us',
            allow_truncated_timestamps=True,
        )
