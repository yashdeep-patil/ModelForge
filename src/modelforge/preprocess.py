"""Leakage-safe, schema-aware sklearn preprocessing for development folds."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import ValidationError
from .split import _feature_groups

FeatureKind = Literal["numeric", "categorical", "boolean"]


@dataclass(frozen=True)
class FeatureSchema:
    """Ordered raw-feature contract retained for inference."""
    feature_names: tuple[str, ...]
    feature_kinds: tuple[tuple[str, FeatureKind], ...]

    @property
    def numeric_columns(self) -> list[str]:
        return [name for name, kind in self.feature_kinds if kind == "numeric"]

    @property
    def categorical_columns(self) -> list[str]:
        return [name for name, kind in self.feature_kinds if kind in {"categorical", "boolean"}]


@dataclass(frozen=True)
class FittedPreprocessor:
    schema: FeatureSchema
    transformer: ColumnTransformer
    transformed_feature_names: tuple[str, ...]


@dataclass(frozen=True)
class FoldPreprocessing:
    fold: int
    fitted: FittedPreprocessor
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    train_transformed: Any
    validation_transformed: Any


def _object_strings_only(values: pd.Series) -> bool:
    return all(isinstance(value, str) for value in values.dropna())


def _infer_kind(name: str, series: pd.Series) -> FeatureKind:
    if series.isna().all():
        raise ValidationError(f"Feature {name!r} is entirely missing in this training fold; all-missing features are rejected to preserve a stable schema")
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_complex_dtype(dtype):
        raise ValidationError(f"Feature {name!r} has unsupported complex dtype {dtype}")
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
        raise ValidationError(f"Feature {name!r} has unsupported temporal dtype {dtype}")
    if isinstance(dtype, pd.CategoricalDtype) or (pd.api.types.is_string_dtype(dtype) and not pd.api.types.is_object_dtype(dtype)):
        return "categorical"
    if pd.api.types.is_object_dtype(dtype) and _object_strings_only(series):
        return "categorical"
    raise ValidationError(f"Feature {name!r} has unsupported or ambiguous dtype {dtype}; use numeric, string, category, boolean, or object values containing only strings")


def infer_feature_schema(features: pd.DataFrame) -> FeatureSchema:
    """Infer schema only from one development training fold."""
    if features.empty or not len(features.columns):
        raise ValidationError("Preprocessing requires at least one feature column")
    names = tuple(str(name) for name in features.columns)
    if len(set(names)) != len(names):
        raise ValidationError("Preprocessing requires unique feature names")
    return FeatureSchema(names, tuple((name, _infer_kind(name, features[name])) for name in names))


def make_column_transformer(schema: FeatureSchema) -> ColumnTransformer:
    """Create an unfitted sparse-friendly ColumnTransformer."""
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if schema.numeric_columns:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), schema.numeric_columns))
    if schema.categorical_columns:
        transformers.append(("categorical", Pipeline([
            # sklearn's SimpleImputer expects object/np.nan rather than pandas
            # StringDtype/BooleanDtype with pd.NA; retain the raw schema outside.
            ("to_object", FunctionTransformer(_categorical_to_object, validate=False, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]), schema.categorical_columns))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3, verbose_feature_names_out=True)


def _categorical_to_object(features: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas nullable categorical values to sklearn-compatible object/NaN."""
    return features.astype(object).where(features.notna(), float("nan"))


def validate_inference_features(features: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    """Reject wrong inference columns/types and explicitly restore training order."""
    expected, actual = set(schema.feature_names), set(features.columns)
    missing, unexpected = sorted(expected - actual), sorted(actual - expected)
    if missing:
        raise ValidationError(f"Inference data is missing required columns: {missing!r}")
    if unexpected:
        raise ValidationError(f"Inference data contains unexpected columns: {unexpected!r}")
    ordered = features.loc[:, list(schema.feature_names)].copy()
    for name, expected_kind in schema.feature_kinds:
        # A wholly missing inference column is valid: the training-fold
        # imputer owns its replacement value.  Its raw dtype is not evidence
        # of a conflicting logical type.
        if ordered[name].isna().all():
            continue
        observed = _infer_kind(name, ordered[name])
        if observed != expected_kind:
            raise ValidationError(f"Inference feature {name!r} has type {observed!r}; expected {expected_kind!r}")
    return ordered


def fit_preprocessor(training_features: pd.DataFrame) -> FittedPreprocessor:
    schema = infer_feature_schema(training_features)
    transformer = make_column_transformer(schema)
    transformer.fit(training_features.loc[:, list(schema.feature_names)])
    return FittedPreprocessor(schema, transformer, tuple(str(name) for name in transformer.get_feature_names_out()))


def transform_features(fitted: FittedPreprocessor, features: pd.DataFrame) -> Any:
    return fitted.transformer.transform(validate_inference_features(features, fitted.schema))


def make_estimator_pipeline(training_features: pd.DataFrame, estimator: BaseEstimator) -> Pipeline:
    """Build an unfitted preprocessing-plus-cloned-estimator pipeline."""
    return Pipeline([("preprocess", make_column_transformer(infer_feature_schema(training_features))), ("estimator", clone(estimator))])


def _assert_fold_isolation(features: pd.DataFrame, row_ids: list[str], train_indices: list[int], validation_indices: list[int]) -> None:
    if {row_ids[i] for i in train_indices} & {row_ids[i] for i in validation_indices}:
        raise ValidationError("Row identifier leakage detected between preprocessing CV fold partitions")
    groups = _feature_groups(features).reset_index(drop=True)
    if set(groups.iloc[train_indices]) & set(groups.iloc[validation_indices]):
        raise ValidationError("Duplicate feature group leakage detected between preprocessing CV folds")


def fit_preprocessors_for_folds(development: pd.DataFrame, *, target_column: str, fold_manifest: dict[str, Any]) -> list[FoldPreprocessing]:
    """Fit fresh preprocessors per persisted development fold, never on holdout data."""
    if target_column not in development.columns:
        raise ValidationError(f"Development data lacks target column {target_column!r}")
    row_ids = list(fold_manifest.get("development_row_ids", []))
    if len(row_ids) != len(development):
        raise ValidationError("Fold manifest row identifiers do not match development data")
    features = development.drop(columns=[target_column]).reset_index(drop=True)
    results: list[FoldPreprocessing] = []
    for definition in fold_manifest.get("folds", []):
        train_indices = [int(i) for i in definition["train_indices"]]
        validation_indices = [int(i) for i in definition["validation_indices"]]
        _assert_fold_isolation(features, row_ids, train_indices, validation_indices)
        fitted = fit_preprocessor(features.iloc[train_indices])
        results.append(FoldPreprocessing(int(definition["fold"]), fitted, tuple(train_indices), tuple(validation_indices), transform_features(fitted, features.iloc[train_indices]), transform_features(fitted, features.iloc[validation_indices])))
    if not results:
        raise ValidationError("Fold manifest does not contain preprocessing folds")
    return results


def is_sparse(matrix: Any) -> bool:
    return bool(sparse.issparse(matrix))
