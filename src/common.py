from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class Config:
    raw: Dict[str, Any]

    def get(self, key: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in key.split('.'):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node



def load_config(path: str | Path) -> Config:
    with open(path, 'r', encoding='utf-8') as fh:
        data = yaml.safe_load(fh)
    return Config(raw=data)



def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)
