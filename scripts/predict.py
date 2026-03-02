#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

import pandas as pd

from src.common import load_config
from src.inference.predictor import Predictor
from src.models.registry import load_bundle


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='src/config/default.yaml')
    p.add_argument('--model', default=None)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device-id', default=None)
    p.add_argument('--forecast-start', default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config).raw
    model_path = args.model or cfg['paths']['model_path']

    bundle = load_bundle(model_path)
    predictor = Predictor(bundle=bundle, config=cfg)

    if args.input.endswith('.csv'):
        hist = pd.read_csv(args.input)
    else:
        hist = pd.read_parquet(args.input)

    device_id = args.device_id or str(hist[cfg['data']['device_col']].iloc[-1])
    preds = predictor.predict(device_id=device_id, history_df=hist, forecast_start=args.forecast_start)

    if args.output.endswith('.csv'):
        preds.to_csv(args.output, index=False)
    else:
        preds.to_parquet(
            args.output,
            index=False,
            engine='pyarrow',
            coerce_timestamps='us',
            allow_truncated_timestamps=True,
        )
    print(f'predictions_saved: {args.output}')


if __name__ == '__main__':
    main()
