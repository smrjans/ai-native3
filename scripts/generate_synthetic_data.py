#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

from src.data.synthetic import build_base_frame, inject_anomalies, write_output


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Generate synthetic high-frequency IoT telemetry')
    p.add_argument('--output', default='data/telemetry.parquet')
    p.add_argument('--devices', type=int, default=5)
    p.add_argument('--hours', type=int, default=8)
    p.add_argument('--freq-seconds', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--missing-rate', type=float, default=0.005)
    p.add_argument('--duplicate-rate', type=float, default=0.002)
    p.add_argument('--outlier-rate', type=float, default=0.002)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base = build_base_frame(args.devices, args.hours, args.freq_seconds, args.seed)
    out, stats = inject_anomalies(base, args.missing_rate, args.duplicate_rate, args.outlier_rate, args.seed)
    write_output(out, args.output)
    print('synthetic_data_generated:', stats)
    print('output_path:', args.output)


if __name__ == '__main__':
    main()
