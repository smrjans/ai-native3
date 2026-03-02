from __future__ import annotations

from pathlib import Path

from src.data.synthetic import build_base_frame, inject_anomalies, write_output


def test_build_base_frame_shape() -> None:
    df = build_base_frame(devices=2, hours=1, freq_seconds=5, seed=42)
    assert not df.empty
    assert df['device_id'].nunique() == 2
    assert {'target_temp', 'target_pressure', 'target_vibration'}.issubset(df.columns)


def test_inject_anomalies_and_write(tmp_path: Path) -> None:
    base = build_base_frame(devices=1, hours=1, freq_seconds=5, seed=123)
    out, stats = inject_anomalies(base, missing_rate=0.01, duplicate_rate=0.01, outlier_rate=0.01, seed=123)
    assert stats.rows_generated == len(base)
    assert stats.rows_after_anomalies == len(out)

    path = tmp_path / 'synthetic.parquet'
    write_output(out, str(path))
    assert path.exists()
