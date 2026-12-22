"""Network-free tests for leakage-safe ModelForge preprocessing."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from modelforge.data import ValidationError
from modelforge.preprocess import (
    fit_preprocessor,
    fit_preprocessors_for_folds,
    make_estimator_pipeline,
    transform_features,
    validate_inference_features,
)


def _mixed() -> pd.DataFrame:
    return pd.DataFrame({
        "amount": [1.0, np.nan, 5.0, 7.0, 9.0],
        "city": pd.Series(["Delhi", "Mumbai", None, "Delhi", "Pune"], dtype="string"),
        "flag": pd.Series([True, False, None, True, False], dtype="boolean"),
    })


def test_mixed_missing_names_and_unseen_categories() -> None:
    fitted = fit_preprocessor(_mixed())
    assert fitted.schema.feature_names == ("amount", "city", "flag")
    assert any(name.startswith("numeric__amount") for name in fitted.transformed_feature_names)
    assert any(name.startswith("categorical__city_") for name in fitted.transformed_feature_names)
    reordered = pd.DataFrame({"flag": pd.Series([True], dtype="boolean"), "city": pd.Series(["Unknown"], dtype="string"), "amount": [np.nan]})
    result = transform_features(fitted, reordered)
    assert result.shape == (1, len(fitted.transformed_feature_names))


@pytest.mark.parametrize("frame", [
    pd.DataFrame({"number": [1.0, np.nan, 3.0]}),
    pd.DataFrame({"label": pd.Series(["a", None, "b"], dtype="string")}),
    pd.DataFrame({"label": pd.Series(["a", None, "b"], dtype="category")}),
])
def test_numeric_only_and_categorical_only(frame: pd.DataFrame) -> None:
    fitted = fit_preprocessor(frame)
    result = transform_features(fitted, frame)
    assert result.shape[0] == len(frame)
    assert result.shape[1] == len(fitted.transformed_feature_names)


def test_schema_rejects_all_missing_unsupported_and_bad_inference() -> None:
    with pytest.raises(ValidationError, match="entirely missing"):
        fit_preprocessor(pd.DataFrame({"empty": [None, None]}))
    with pytest.raises(ValidationError, match="unsupported or ambiguous"):
        fit_preprocessor(pd.DataFrame({"mixed": ["one", 2]}))
    fitted = fit_preprocessor(pd.DataFrame({"number": [1, 2], "name": ["a", "b"]}))
    with pytest.raises(ValidationError, match="missing required"):
        validate_inference_features(pd.DataFrame({"number": [1]}), fitted.schema)
    with pytest.raises(ValidationError, match="unexpected"):
        validate_inference_features(pd.DataFrame({"number": [1], "name": ["a"], "extra": [0]}), fitted.schema)
    with pytest.raises(ValidationError, match="expected 'numeric'"):
        validate_inference_features(pd.DataFrame({"number": ["wrong"], "name": ["a"]}), fitted.schema)


def test_pipeline_clone_and_joblib_round_trip(tmp_path) -> None:
    features = _mixed()
    pipeline = make_estimator_pipeline(features, DummyClassifier(strategy="most_frequent"))
    target = ["A", "A", "B", "A", "B"]
    pipeline.fit(features, target)
    path = tmp_path / "pipeline.joblib"
    joblib.dump(pipeline, path)
    assert joblib.load(path).predict(features).tolist() == pipeline.predict(features).tolist()


def test_fold_fit_is_training_only_and_prevents_group_leakage() -> None:
    development = pd.DataFrame({
        "number": [0.0] * 8 + [1000.0, 1000.0],
        "city": ["train"] * 8 + ["validation-only"] * 2,
        "target": ["A"] * 5 + ["B"] * 5,
    })
    manifest = {"development_row_ids": [str(i) for i in range(10)], "folds": [{"fold": 0, "train_indices": list(range(8)), "validation_indices": [8, 9]}]}
    result = fit_preprocessors_for_folds(development, target_column="target", fold_manifest=manifest)[0]
    imputer = result.fitted.transformer.named_transformers_["numeric"].named_steps["imputer"]
    assert imputer.statistics_[0] == 0.0
    scaler = result.fitted.transformer.named_transformers_["numeric"].named_steps["scaler"]
    assert scaler.mean_[0] == 0.0
    assert scaler.scale_[0] == 1.0
    encoder = result.fitted.transformer.named_transformers_["categorical"].named_steps["onehot"]
    assert "validation-only" not in encoder.categories_[0]
    leaked = development.copy()
    leaked.loc[8, ["number", "city"]] = [0.0, "train"]
    with pytest.raises(ValidationError, match="Duplicate feature group leakage"):
        fit_preprocessors_for_folds(leaked, target_column="target", fold_manifest=manifest)
