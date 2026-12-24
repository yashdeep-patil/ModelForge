"""Development-only deterministic training helpers for ModelForge baselines."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold

from .config import AppConfig
from .data import ValidationError
from .evaluate import classification_metrics, summarize_fold_metrics
from .models import make_most_frequent_dummy
from .split import _feature_groups


def _counts(target: pd.Series) -> dict[str, int]:
    return {str(label): int(count) for label, count in target.value_counts().sort_index().items()}


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def make_constant_features(row_count: int) -> np.ndarray:
    """Return the sole placeholder feature for a deliberately feature-free model."""

    if row_count < 1:
        raise ValueError("A baseline fold requires at least one row")
    return np.ones((row_count, 1), dtype=np.float64)


def create_stratified_folds(development: pd.DataFrame, *, target_column: str, row_ids: list[str], config: AppConfig = AppConfig()) -> dict[str, Any]:
    """Create reusable development-relative folds and reject feature-group leakage."""

    if len(development) != len(row_ids):
        raise ValueError("Development row identifiers do not match development rows")
    features = development.drop(columns=[target_column])
    target = development[target_column].reset_index(drop=True)
    if target.nunique() != 2 or (target.value_counts() < config.cv_folds).any():
        raise ValidationError("Development data cannot support configured stratified CV folds")
    groups = _feature_groups(features).reset_index(drop=True)
    splitter = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_seed)
    folds: list[dict[str, Any]] = []
    for fold_number, (train_idx, validation_idx) in enumerate(splitter.split(make_constant_features(len(target)), target)):
        train_indices, validation_indices = [int(i) for i in train_idx], [int(i) for i in validation_idx]
        train_ids = [row_ids[i] for i in train_indices]
        validation_ids = [row_ids[i] for i in validation_indices]
        if set(train_ids) & set(validation_ids):
            raise ValidationError("Row identifier leakage detected between CV train and validation folds")
        if set(groups.iloc[train_indices]) & set(groups.iloc[validation_indices]):
            raise ValidationError("Duplicate feature groups would cross StratifiedKFold folds; grouped CV is required")
        folds.append({"fold": fold_number, "train_indices": train_indices, "validation_indices": validation_indices,
                      "train_class_counts": _counts(target.iloc[train_indices]), "validation_class_counts": _counts(target.iloc[validation_indices])})
    manifest: dict[str, Any] = {"cv_folds": config.cv_folds, "seed": config.random_seed, "development_row_ids": row_ids, "folds": folds}
    manifest["cv_fold_hash"] = _canonical_hash(manifest)
    return manifest


def save_fold_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    """Persist exact fold definitions for future candidate models."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def create_regression_folds(development: pd.DataFrame, *, target_column: str, row_ids: list[str], config: AppConfig = AppConfig()) -> dict:
    """Generate deterministic KFold indices and reject duplicate feature leakage."""
    if len(development) != len(row_ids) or len(set(row_ids)) != len(row_ids):
        raise ValidationError("Invalid development row identifiers")
    groups = _feature_groups(development.drop(columns=[target_column])).reset_index(drop=True)
    if groups.duplicated().any():
        raise ValidationError("Duplicate feature groups are unsupported for regression CV")
    splitter = KFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_seed)
    folds = [{"fold": i, "train_indices": train.tolist(), "validation_indices": valid.tolist()} for i, (train, valid) in enumerate(splitter.split(development))]
    manifest = {"task_type": "regression", "cv_folds": config.cv_folds, "seed": config.random_seed, "development_row_ids": row_ids, "folds": folds}
    manifest["cv_fold_hash"] = _canonical_hash(manifest)
    return manifest


def run_dummy_cross_validation(development: pd.DataFrame, *, target_column: str, fold_manifest: dict[str, Any]) -> dict[str, Any]:
    """Fit/evaluate only a feature-free dummy across persisted development folds."""

    target = development[target_column].reset_index(drop=True)
    features = make_constant_features(len(development))
    started = time.perf_counter()
    fold_results: list[dict[str, Any]] = []
    for definition in fold_manifest["folds"]:
        train_idx, validation_idx = definition["train_indices"], definition["validation_indices"]
        classifier = make_most_frequent_dummy()
        classifier.fit(features[train_idx], target.iloc[train_idx])
        predicted = classifier.predict(features[validation_idx])
        fold_results.append({"fold": definition["fold"], "metrics": classification_metrics(target.iloc[validation_idx], predicted),
                             "predicted_class": str(classifier.classes_[np.argmax(classifier.class_prior_)])})
    return {"model": {"name": "DummyClassifier", "strategy": "most_frequent"}, "feature_matrix": {"kind": "constant_ones", "columns": 1},
            "fold_results": fold_results, "metrics": summarize_fold_metrics([item["metrics"] for item in fold_results]),
            "training_time_seconds": float(time.perf_counter() - started)}
