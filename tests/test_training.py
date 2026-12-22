"""Network-free reproducibility tests for the MF-05 dummy baseline."""

import json

import pandas as pd
import pytest

from modelforge.data import ValidationError, load_and_validate_csv
from modelforge.evaluate import classification_metrics
from modelforge.models import make_most_frequent_dummy
from modelforge.split import split_dataset
from modelforge.train import create_stratified_folds, make_constant_features, run_dummy_cross_validation, save_fold_manifest


def _dataset(rows_per_class: int = 15):
    rows = ["feature,target"] + [f"a{i},A" for i in range(rows_per_class)] + [f"b{i},B" for i in range(rows_per_class)]
    return load_and_validate_csv(("\n".join(rows) + "\n").encode(), target_column="target")


def test_dummy_factory_uses_constant_placeholder_and_most_frequent_class() -> None:
    classifier = make_most_frequent_dummy()
    classifier.fit(make_constant_features(5), pd.Series(["A", "A", "A", "B", "B"]))
    assert classifier.strategy == "most_frequent"
    assert classifier.predict(make_constant_features(2)).tolist() == ["A", "A"]


def test_metrics_handle_undefined_precision_recall_explicitly() -> None:
    metrics = classification_metrics(["A", "B"], ["A", "A"])
    assert metrics["macro_precision"] == pytest.approx(0.25)
    assert metrics["macro_recall"] == pytest.approx(0.5)


def test_fold_consistency_and_development_only_holdout_isolation(tmp_path) -> None:
    dataset_split = split_dataset(_dataset())
    first = create_stratified_folds(dataset_split.development, target_column="target", row_ids=dataset_split.manifest["development_row_ids"])
    second = create_stratified_folds(dataset_split.development, target_column="target", row_ids=dataset_split.manifest["development_row_ids"])
    assert first == second
    assert len(first["folds"]) == 5
    assert set(first["development_row_ids"]).isdisjoint(dataset_split.manifest["holdout_row_ids"])
    for fold in first["folds"]:
        train_ids = {first["development_row_ids"][index] for index in fold["train_indices"]}
        validation_ids = {first["development_row_ids"][index] for index in fold["validation_indices"]}
        assert train_ids.isdisjoint(validation_ids)
    path = tmp_path / "folds.json"
    save_fold_manifest(first, path)
    assert json.loads(path.read_text(encoding="utf-8"))["cv_fold_hash"] == first["cv_fold_hash"]
    result = run_dummy_cross_validation(dataset_split.development, target_column="target", fold_manifest=first)
    assert len(result["fold_results"]) == 5
    assert set(result["metrics"]) == {"macro_f1", "accuracy", "macro_precision", "macro_recall", "balanced_accuracy"}


def test_standard_folds_reject_duplicate_feature_group_leakage() -> None:
    development = pd.DataFrame({"feature": ["same", "same"] + [f"a{i}" for i in range(8)] + [f"b{i}" for i in range(10)],
                                "target": ["A", "A"] + ["A"] * 8 + ["B"] * 10})
    with pytest.raises(ValidationError, match="Duplicate feature groups"):
        create_stratified_folds(development, target_column="target", row_ids=[str(index) for index in range(len(development))])
