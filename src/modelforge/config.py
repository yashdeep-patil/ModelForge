"""Configuration for ModelForge's validation and split boundary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class AppConfig:
    random_seed: int = 42
    holdout_fraction: float = 0.20
    cv_folds: int = 5
    max_csv_bytes: int = 20 * 1024 * 1024
    max_rows: int = 100_000
    max_columns: int = 100

    def __post_init__(self):
        for name in ("random_seed", "cv_folds", "max_csv_bytes", "max_rows", "max_columns"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.random_seed < 0 or self.cv_folds < 2:
            raise ValueError("random_seed must be non-negative and cv_folds at least 2")
        if isinstance(self.holdout_fraction, bool) or not isinstance(self.holdout_fraction, (int, float)) or not 0 < self.holdout_fraction < 1:
            raise ValueError("holdout_fraction must be between 0 and 1")
        if min(self.max_csv_bytes, self.max_rows, self.max_columns) < 1:
            raise ValueError("CSV limits must be positive")


def load_config(path: str | Path) -> AppConfig:
    """Load the small, deliberately strict application configuration."""

    values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    allowed = set(AppConfig.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)!r}")
    config = AppConfig(**values)
    if config.random_seed < 0:
        raise ValueError("random_seed must be non-negative")
    if not 0 < config.holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1")
    if config.cv_folds < 2:
        raise ValueError("cv_folds must be at least 2")
    if min(config.max_csv_bytes, config.max_rows, config.max_columns) < 1:
        raise ValueError("CSV limits must be positive")
    return config
