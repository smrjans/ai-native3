#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from src.common import load_config
from src.data.ingest import read_telemetry


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='src/config/default.yaml')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config).raw
    df = read_telemetry(cfg['paths']['raw_data'], use_spark=False)

    eda_dir = Path(cfg['paths']['eda_dir'])
    eda_dir.mkdir(parents=True, exist_ok=True)

    target_cols = [c for c in df.columns if c.startswith(cfg['data']['target_prefix'])]
    summary = []
    for c in target_cols:
        summary.append(
            {
                'column': c,
                'mean': float(df[c].mean()),
                'std': float(df[c].std()),
                'min': float(df[c].min()),
                'max': float(df[c].max()),
                'missing_pct': float(df[c].isna().mean() * 100),
            }
        )
        plt.figure(figsize=(8, 3))
        df[c].hist(bins=60)
        plt.title(f'Distribution: {c}')
        plt.tight_layout()
        plt.savefig(eda_dir / f'{c}_hist.png')
        plt.close()

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(eda_dir / 'summary_stats.csv', index=False)

    profile = f"""# EDA Findings

## Dataset
- Rows: {len(df)}
- Devices: {df[cfg['data']['device_col']].nunique()}

## Targets
{summary_df.to_markdown(index=False)}
"""
    (eda_dir / 'EDA_REPORT.md').write_text(profile, encoding='utf-8')
    print('eda_complete')


if __name__ == '__main__':
    main()
