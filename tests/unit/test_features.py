from __future__ import annotations

from src.features.realtime_feature_state import FeatureState


def test_feature_state_update_and_compute() -> None:
    st = FeatureState(lag_steps=[1, 2], rolling_windows=[2], target_cols=['target_a'])
    st.update({'device_id': 'd1', 'target_a': 10.0})
    st.update({'device_id': 'd1', 'target_a': 12.0})
    feats = st.compute_features('d1', '2025-01-01T00:00:10Z')
    assert feats['target_a_lag_1'] == 12.0
    assert feats['target_a_lag_2'] == 10.0
