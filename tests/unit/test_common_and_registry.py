from __future__ import annotations

from pathlib import Path

from src.common import ensure_dir, load_config
from src.models.registry import ModelBundle, load_bundle, save_bundle


class DummyModel:
    def predict(self, X):
        return X


def test_load_config_and_ensure_dir(tmp_path: Path) -> None:
    cfg_file = tmp_path / 'cfg.yaml'
    cfg_file.write_text('a:\n  b: 1\n', encoding='utf-8')
    cfg = load_config(cfg_file)
    assert cfg.get('a.b') == 1

    out_dir = tmp_path / 'nested' / 'dir'
    ensure_dir(out_dir)
    assert out_dir.exists()


def test_registry_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / 'bundle.pkl'
    bundle = ModelBundle(model=DummyModel(), feature_columns=['x'], target_columns=['target_a'], horizon_steps=3, metadata={})
    save_bundle(bundle, str(path))
    loaded = load_bundle(str(path))
    assert loaded.horizon_steps == 3
    assert loaded.feature_columns == ['x']
