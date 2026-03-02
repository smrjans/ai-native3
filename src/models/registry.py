from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib


@dataclass
class ModelBundle:
    model: Any
    feature_columns: list[str]
    target_columns: list[str]
    horizon_steps: int
    metadata: Dict[str, Any]


def save_bundle(bundle: ModelBundle, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    bundle.metadata.setdefault('saved_at', datetime.now(timezone.utc).isoformat())
    joblib.dump(bundle, path)


def load_bundle(path: str) -> ModelBundle:
    return joblib.load(path)
