from __future__ import annotations

import pandas as pd


def test_ui_module_imports() -> None:
    import src.ui.streamlit_app as app

    assert hasattr(app, 'load_predictor')


def test_ingest_csv_roundtrip(tmp_path) -> None:
    from src.data.ingest import read_telemetry, write_frame

    df = pd.DataFrame({'timestamp': ['2025-01-01T00:00:00Z'], 'device_id': ['a'], 'target_a': [1.0]})
    out = tmp_path / 'x.csv'
    write_frame(df, str(out), use_spark=False)
    got = read_telemetry(str(out), use_spark=False)
    assert len(got) == 1
