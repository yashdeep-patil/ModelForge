"""Leakage-safe holdout splitting before any feature profiling or preprocessing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .config import AppConfig
from .data import ValidatedDataset, ValidationError


@dataclass(frozen=True)
class DatasetSplit:
    development: pd.DataFrame
    holdout: pd.DataFrame
    manifest: dict[str, Any]


def _feature_groups(features: pd.DataFrame) -> pd.Series:
    def key(row: pd.Series) -> str:
        values = [[name, type(value).__name__, None if pd.isna(value) else str(value)] for name, value in row.items()]
        return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    return features.apply(key, axis=1)


def _counts(target: pd.Series) -> dict[str, int]:
    return {str(label): int(count) for label, count in target.value_counts().sort_index().items()}


def split_dataset(dataset: ValidatedDataset, config: AppConfig = AppConfig()) -> DatasetSplit:
    """Reserve a deterministic, stratified held-out partition with no group leakage."""

    features, target = dataset.features, dataset.target
    groups = _feature_groups(features)
    if dataset.task_type == "regression":
        if groups.duplicated(keep=False).any():
            raise ValidationError("Duplicate feature groups are unsupported for regression splitting")
        development_idx, holdout_idx = train_test_split(list(range(len(dataset.frame))), test_size=config.holdout_fraction, random_state=config.random_seed)
        development, holdout = dataset.frame.iloc[development_idx].copy(), dataset.frame.iloc[holdout_idx].copy()
        if len(development) < config.cv_folds * 2 or len(holdout) < 2:
            raise ValidationError("Regression split requires at least two holdout and two rows per CV fold")
        manifest = {"dataset_hash": dataset.dataset_hash, "task_type": "regression", "seed": config.random_seed, "holdout_fraction": config.holdout_fraction, "cv_folds": config.cv_folds, "duplicates_removed": dataset.duplicates_removed, "development_indices": [int(i) for i in development_idx], "holdout_indices": [int(i) for i in holdout_idx], "development_row_ids": dataset.row_ids.iloc[development_idx].tolist(), "holdout_row_ids": dataset.row_ids.iloc[holdout_idx].tolist()}
        manifest["split_hash"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        return DatasetSplit(development, holdout, manifest)
    labels_by_group = pd.DataFrame({"group": groups, "target": target}).groupby("group")["target"].nunique()
    if (labels_by_group > 1).any():
        raise ValidationError("Identical feature rows have conflicting target labels; grouping is ambiguous")
    indices = list(range(len(dataset.frame)))
    duplicated_features = groups.duplicated(keep=False).any()
    if duplicated_features:
        groups_per_class = pd.DataFrame({"group": groups, "target": target}).drop_duplicates().groupby("target")["group"].nunique()
        if (groups_per_class < config.cv_folds).any():
            raise ValidationError("Duplicate feature grouping leaves too few distinct groups for five-fold CV")
        splitter = StratifiedGroupKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_seed)
        candidates = list(splitter.split(features, target, groups))
        development_idx, holdout_idx = min(
            candidates,
            key=lambda pair: abs(len(pair[1]) / len(dataset.frame) - config.holdout_fraction),
        )
    else:
        development_idx, holdout_idx = train_test_split(
            indices,
            test_size=config.holdout_fraction,
            random_state=config.random_seed,
            shuffle=True,
            stratify=target,
        )
    development = dataset.frame.iloc[development_idx].copy()
    holdout = dataset.frame.iloc[holdout_idx].copy()
    if development[dataset.target_column].nunique() != 2:
        raise ValidationError("Development set does not contain both binary target classes")
    if holdout[dataset.target_column].nunique() != 2:
        raise ValidationError("Holdout set does not contain both binary target classes")
    if (development[dataset.target_column].value_counts() < config.cv_folds).any():
        raise ValidationError("Development set does not contain enough examples per class for five-fold CV")
    development_ids = dataset.row_ids.iloc[development_idx].tolist()
    holdout_ids = dataset.row_ids.iloc[holdout_idx].tolist()
    if set(development_ids) & set(holdout_ids):
        raise ValidationError("Row identifier leakage detected between development and holdout")
    if set(groups.iloc[development_idx]) & set(groups.iloc[holdout_idx]):
        raise ValidationError("Duplicate-feature leakage detected between development and holdout")
    manifest: dict[str, Any] = {
        "dataset_hash": dataset.dataset_hash,
        "seed": config.random_seed,
        "holdout_fraction": config.holdout_fraction,
        "cv_folds": config.cv_folds,
        "duplicates_removed": dataset.duplicates_removed,
        "development_indices": [int(i) for i in development_idx],
        "holdout_indices": [int(i) for i in holdout_idx],
        "development_row_ids": development_ids,
        "holdout_row_ids": holdout_ids,
        "development_class_counts": _counts(development[dataset.target_column]),
        "holdout_class_counts": _counts(holdout[dataset.target_column]),
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    manifest["split_hash"] = hashlib.sha256(encoded).hexdigest()
    return DatasetSplit(development=development, holdout=holdout, manifest=manifest)
