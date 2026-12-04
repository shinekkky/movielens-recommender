"""Configuration loading, path resolution and global random seeding."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class Config(dict):
    """Dictionary with helpers for path resolution against the project root."""

    def __init__(self, values: dict[str, Any], root: Path = PROJECT_ROOT):
        super().__init__(values)
        self.root = Path(root)

    def path(self, key: str) -> Path:
        """Resolve a key under the ``paths`` section to an absolute Path."""
        value = self["paths"][key]
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def resolve(self, value: str | Path) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.root / p


def load_config(path: str | Path | None = None) -> Config:
    """Load the YAML config; relative paths inside it are project-root based."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        values = yaml.safe_load(f)
    if not isinstance(values, dict):
        raise TypeError(f"Config must be a mapping, got {type(values).__name__}")
    return Config(values, root=config_path.parent.resolve().parent)


def ensure_directories(
    config: Config,
    keys: tuple[str, ...] = (
        "processed_dir",
        "features_dir",
        "models_dir",
        "figures_dir",
        "results_dir",
    ),
) -> None:
    """Create configured output directories if missing."""
    for key in keys:
        config.path(key).mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    """Fix Python/NumPy/PYTHONHASHSEED so experiments are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
