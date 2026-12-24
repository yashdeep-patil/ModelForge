"""CSV validation at the boundary before any feature-level work occurs."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

import pandas as pd
import numpy as np

from .config import AppConfig


class ValidationError(ValueError):
    """A clear error raised when an uploaded dataset is not supported."""


@dataclass(frozen=True)
class ValidatedDataset:
    frame: pd.DataFrame
    target_column: str
    feature_columns: tuple[str, ...]
    row_ids: pd.Series
    dataset_hash: str
    duplicates_removed: int
    task_type: str = "classification"

    @property
    def features(self) -> pd.DataFrame:
        return self.frame.loc[:, list(self.feature_columns)]

    @property
    def target(self) -> pd.Series:
        return self.frame[self.target_column]


def _read_bytes(source: bytes | bytearray | str | Path | BinaryIO, config: AppConfig) -> bytes:
    if isinstance(source, (str, Path)):
        with Path(source).open('rb') as stream:
            payload = stream.read(config.max_csv_bytes + 1)
    elif isinstance(source, (bytes, bytearray)):
        payload = bytes(source)
    else:
        payload = source.read(config.max_csv_bytes + 1)
    if not payload:
        raise ValidationError("CSV file is empty")
    if len(payload) > config.max_csv_bytes:
        raise ValidationError(f"CSV exceeds the {config.max_csv_bytes} byte upload limit")
    return payload


def _headers(text: str) -> list[str]:
    try:
        reader = csv.reader(io.StringIO(text), strict=True)
        headers = next(reader, None)
    except csv.Error as error:
        raise ValidationError(f"Malformed CSV: {error}") from error
    if not headers:
        raise ValidationError("CSV must contain a header row")
    if any(not header.strip() for header in headers):
        raise ValidationError("CSV contains an empty column name")
    if len(set(headers)) != len(headers):
        raise ValidationError("CSV contains duplicate column names")
    return headers


def _stable_row_id(row: pd.Series, original_position: int) -> str:
    values = [
        [column, type(value).__name__, None if pd.isna(value) else str(value)]
        for column, value in row.items()
    ]
    raw = json.dumps([original_position, values], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_and_validate_csv(
    source: bytes | bytearray | str | Path | BinaryIO,
    *,
    target_column: str,
    excluded_columns: Iterable[str] = (),
    config: AppConfig = AppConfig(),
    task_type: str = "classification",
) -> ValidatedDataset:
    """Read an UTF-8 CSV and enforce the v1 binary-classification contract."""

    payload = _read_bytes(source, config)
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValidationError("CSV must use UTF-8 encoding") from error
    headers = _headers(text)
    try:
        reader = csv.reader(io.StringIO(text, newline=''), strict=True)
        next(reader)
        for row in reader:
            if len(row) != len(headers):
                raise ValidationError(f"Malformed CSV at line {reader.line_num}: expected {len(headers)} fields, found {len(row)}")
    except csv.Error as error:
        raise ValidationError(f"Malformed CSV: {error}") from error
    try:
        frame = pd.read_csv(io.StringIO(text), on_bad_lines="error")
    except (pd.errors.ParserError, UnicodeError) as error:
        raise ValidationError(f"Malformed CSV: {error}") from error
    if frame.empty:
        raise ValidationError("CSV contains no data rows")
    if frame.shape[0] > config.max_rows:
        raise ValidationError(f"CSV exceeds the {config.max_rows} row limit")
    if frame.shape[1] > config.max_columns:
        raise ValidationError(f"CSV exceeds the {config.max_columns} column limit")
    excluded = tuple(excluded_columns)
    if target_column not in frame.columns:
        raise ValidationError(f"Selected target column {target_column!r} does not exist")
    unknown_exclusions = sorted(set(excluded) - set(frame.columns))
    if unknown_exclusions:
        raise ValidationError(f"Excluded columns do not exist: {unknown_exclusions!r}")
    if target_column in excluded:
        raise ValidationError("The target column cannot be excluded")
    if frame[target_column].isna().any():
        raise ValidationError("Target column contains missing labels")
    feature_columns = tuple(column for column in frame.columns if column not in set(excluded) | {target_column})
    if not feature_columns:
        raise ValidationError("No usable features remain after explicit exclusions")
    if task_type not in {"classification", "regression"}:
        raise ValidationError("Task type must be classification or regression")
    if task_type == "classification":
        labels = frame[target_column].value_counts(dropna=False)
        if labels.size != 2:
            raise ValidationError("Only binary classification is supported in v1")
        if (labels < config.cv_folds).any():
            raise ValidationError(f"Each target class needs at least {config.cv_folds} rows for stratified CV")
    else:
        if not pd.api.types.is_numeric_dtype(frame[target_column]) or not np.isfinite(frame[target_column].to_numpy(dtype=float)).all():
            raise ValidationError("Regression target must contain finite numeric values")
        if frame[target_column].nunique() < 2:
            raise ValidationError("Regression target must not be constant")
    original_positions = pd.Series(range(len(frame)), index=frame.index)
    duplicate_mask = frame.duplicated(keep="first")
    duplicates_removed = int(duplicate_mask.sum())
    frame = frame.loc[~duplicate_mask].copy()
    positions = original_positions.loc[frame.index]
    if task_type == "classification" and (frame[target_column].value_counts().size != 2 or (frame[target_column].value_counts() < config.cv_folds).any()):
        raise ValidationError("Exact duplicate removal leaves insufficient examples for stratified CV")
    if task_type == "regression" and (len(frame) < config.cv_folds + 2 or frame[target_column].nunique() < 2):
        raise ValidationError("Exact duplicate removal leaves insufficient regression examples")
    row_ids = pd.Series(
        [_stable_row_id(row, int(position)) for position, (_, row) in zip(positions, frame.iterrows())],
        index=frame.index,
        name="row_id",
    )
    return ValidatedDataset(
        frame=frame,
        target_column=target_column,
        feature_columns=feature_columns,
        row_ids=row_ids,
        dataset_hash=hashlib.sha256(payload).hexdigest(),
        duplicates_removed=duplicates_removed,
        task_type=task_type,
    )
