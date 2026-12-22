"""Explicit, Adult-only cleaning for the documented ModelForge demo dataset.

This policy exists solely for the downloaded UCI Adult demonstration CSV.  It
is deliberately not part of the upload validator: user uploads with
contradictory identical feature rows continue to fail validation/splitting.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import AppConfig
from .data import ValidationError, load_and_validate_csv
from .split import _feature_groups, split_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ADULT_PATH = PROJECT_ROOT / "data" / "raw" / "adult.csv"
PROCESSED_ADULT_PATH = PROJECT_ROOT / "data" / "processed" / "adult_demo_clean.csv"
DATA_README = PROJECT_ROOT / "data" / "README.md"
DEMO_SECTION_MARKER = "## Adult demo cleaning policy"


@dataclass(frozen=True)
class AdultDemoCleaning:
    """The Adult-only cleaning result and its auditable exclusion counts."""

    frame: pd.DataFrame
    exact_duplicates_removed: int
    conflicting_groups: int
    conflicting_rows_removed: int
    conflicting_class_counts: dict[str, int]


def _counts(target: pd.Series) -> dict[str, int]:
    return {str(label): int(count) for label, count in target.value_counts().sort_index().items()}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without changing it."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_adult_demo(frame: pd.DataFrame) -> AdultDemoCleaning:
    """Remove exact rows then all contradictory feature groups from Adult only.

    The target is never changed.  When an otherwise identical feature vector
    maps to both Adult labels, every row in that vector's group is excluded so
    the subsequent holdout and CV folds cannot leak contradictory evidence.
    """

    if "target" not in frame.columns:
        raise ValidationError("Adult demo CSV must contain the target column")
    feature_columns = [column for column in frame.columns if column != "target"]
    if not feature_columns:
        raise ValidationError("Adult demo CSV has no feature columns")

    deduplicated = frame.drop_duplicates(keep="first").copy()
    exact_duplicates_removed = len(frame) - len(deduplicated)
    groups = _feature_groups(deduplicated.loc[:, feature_columns])
    label_counts = pd.DataFrame({"group": groups, "target": deduplicated["target"]}).groupby("group")["target"].nunique()
    conflicting_group_ids = set(label_counts[label_counts > 1].index)
    conflict_mask = groups.isin(conflicting_group_ids)
    conflicting = deduplicated.loc[conflict_mask]
    cleaned = deduplicated.loc[~conflict_mask].copy().reset_index(drop=True)

    return AdultDemoCleaning(
        frame=cleaned,
        exact_duplicates_removed=exact_duplicates_removed,
        conflicting_groups=len(conflicting_group_ids),
        conflicting_rows_removed=int(conflict_mask.sum()),
        conflicting_class_counts=_counts(conflicting["target"]),
    )


def verify_cv_group_isolation(frame: pd.DataFrame, config: AppConfig = AppConfig()) -> None:
    """Assert identical retained feature groups cannot cross any development CV fold."""

    features = frame.drop(columns=["target"])
    target = frame["target"]
    groups = _feature_groups(features)
    if groups.duplicated(keep=False).any():
        splitter = StratifiedGroupKFold(
            n_splits=config.cv_folds, shuffle=True, random_state=config.random_seed
        )
        folds = splitter.split(features, target, groups)
    else:
        splitter = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_seed)
        folds = splitter.split(features, target)
    for train_idx, validation_idx in folds:
        if set(groups.iloc[train_idx]) & set(groups.iloc[validation_idx]):
            raise ValidationError("Duplicate feature group leakage detected between CV folds")


def _update_readme(report: dict[str, Any]) -> None:
    """Append/replace the documented Adult-demo policy without changing raw provenance."""

    existing = DATA_README.read_text(encoding="utf-8")
    base = existing.split(DEMO_SECTION_MARKER, 1)[0].rstrip()
    section = "\n\n".join(
        [
            DEMO_SECTION_MARKER,
            "This is an explicit, reproducible policy for `data/raw/adult.csv` only. It is not applied to user uploads, which remain strictly rejected when identical feature rows have conflicting target labels.",
            "## Policy",
            "1. Preserve the raw Adult CSV unchanged.\n2. Remove exact full-row duplicates, retaining the first occurrence.\n3. Identify equal feature vectors after duplicate removal.\n4. Exclude every row in any feature group that has more than one target label.\n5. Do not modify target labels, impute, encode, scale, or train.",
            "## Actual Adult demo result",
            f"- Raw CSV: `{report['raw_path']}`\n- Processed CSV: `{report['processed_path']}`\n- Raw SHA-256: `{report['raw_hash']}`\n- Processed SHA-256: `{report['processed_hash']}`\n- Raw rows / class distribution: {report['raw_rows']} / `{json.dumps(report['raw_class_counts'], sort_keys=True)}`\n- Exact duplicate rows excluded: {report['exact_duplicates_removed']}\n- Contradictory feature groups excluded: {report['conflicting_groups']} groups, {report['conflicting_rows_removed']} rows, affected classes `{json.dumps(report['conflicting_class_counts'], sort_keys=True)}`\n- Cleaned rows / class distribution: {report['cleaned_rows']} / `{json.dumps(report['cleaned_class_counts'], sort_keys=True)}`\n- Development / holdout rows: {report['development_rows']} / {report['holdout_rows']}\n- Development classes: `{json.dumps(report['development_class_counts'], sort_keys=True)}`\n- Holdout classes: `{json.dumps(report['holdout_class_counts'], sort_keys=True)}`\n- Split hash: `{report['split_hash']}`",
            "## Limitations",
            "The processed artifact intentionally drops contradictory examples, so it is suitable only as a documented Adult demo input. This policy can change class prevalence and does not resolve label quality for arbitrary uploads; those uploads continue to fail with a clear validation error.",
        ]
    )
    DATA_README.write_text(f"{base}\n\n{section}\n", encoding="utf-8")


def prepare_adult_demo(config: AppConfig = AppConfig()) -> dict[str, Any]:
    """Create the ignored Adult demo artifact, split it, and document the result."""

    if not RAW_ADULT_PATH.is_file():
        raise FileNotFoundError(f"Adult raw dataset is missing: {RAW_ADULT_PATH}")
    raw_frame = pd.read_csv(RAW_ADULT_PATH)
    cleaned = clean_adult_demo(raw_frame)
    PROCESSED_ADULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.frame.to_csv(PROCESSED_ADULT_PATH, index=False)

    validated = load_and_validate_csv(PROCESSED_ADULT_PATH, target_column="target", config=config)
    split = split_dataset(validated, config=config)
    development_groups = _feature_groups(split.development.drop(columns=["target"]))
    holdout_groups = _feature_groups(split.holdout.drop(columns=["target"]))
    if set(development_groups) & set(holdout_groups):
        raise ValidationError("Duplicate feature group leakage detected between Adult partitions")
    verify_cv_group_isolation(split.development, config=config)

    report: dict[str, Any] = {
        "raw_path": "data/raw/adult.csv",
        "processed_path": "data/processed/adult_demo_clean.csv",
        "raw_hash": sha256_file(RAW_ADULT_PATH),
        "processed_hash": sha256_file(PROCESSED_ADULT_PATH),
        "raw_rows": int(len(raw_frame)),
        "raw_class_counts": _counts(raw_frame["target"]),
        "exact_duplicates_removed": cleaned.exact_duplicates_removed,
        "conflicting_groups": cleaned.conflicting_groups,
        "conflicting_rows_removed": cleaned.conflicting_rows_removed,
        "conflicting_class_counts": cleaned.conflicting_class_counts,
        "cleaned_rows": int(len(cleaned.frame)),
        "cleaned_class_counts": _counts(cleaned.frame["target"]),
        "development_rows": int(len(split.development)),
        "holdout_rows": int(len(split.holdout)),
        "development_class_counts": split.manifest["development_class_counts"],
        "holdout_class_counts": split.manifest["holdout_class_counts"],
        "split_hash": split.manifest["split_hash"],
    }
    _update_readme(report)
    return report
