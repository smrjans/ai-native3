from __future__ import annotations

from pathlib import Path

from src.models.training import build_feature_frame, build_supervised, train_lightgbm_multioutput


def test_training_pipeline_small(sample_df) -> None:
    feat = build_feature_frame(
        sample_df,
        device_col='device_id',
        timestamp_col='timestamp',
        target_cols=['target_temp', 'target_pressure'],
        lag_steps=[1, 2, 3],
        rolling_windows=[3, 5],
        fourier_daily=1,
        fourier_weekly=1,
    )
    m = build_supervised(feat, ['target_temp', 'target_pressure'], horizon_steps=4)
    assert m.X.shape[0] > 10
    model = train_lightgbm_multioutput(m.X[:100], m.y[:100], {'n_estimators': 10, 'learning_rate': 0.1, 'num_leaves': 31, 'random_state': 42, 'n_jobs': 1})
    pred = model.predict(m.X[100:105])
    assert pred.shape[1] == 8
    Path('artifacts').mkdir(exist_ok=True)
