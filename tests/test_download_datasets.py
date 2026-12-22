"""Offline unit tests for raw dataset preparation helpers."""

from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.download_datasets import (
    DatasetSpec,
    WDBC,
    prepare_dataset,
    profile_dataset,
    replace_question_marks,
)


def _dataset(features: pd.DataFrame, targets: pd.DataFrame, *, ids=None, variables=None):
    return SimpleNamespace(
        data=SimpleNamespace(features=features, targets=targets, ids=ids),
        variables=variables if variables is not None else pd.DataFrame(),
    )


def test_question_marks_become_null_without_imputation() -> None:
    frame = pd.DataFrame({"text": [" ? ", "known"], "number": [1, 2]})
    result = replace_question_marks(frame)

    assert pd.isna(result.loc[0, "text"])
    assert result.loc[1, "text"] == "known"
    assert result["number"].tolist() == [1, 2]


def test_adult_like_data_normalizes_labels_and_saves_one_target() -> None:
    spec = DatasetSpec("adult-test", 2, frozenset({"<=50K", ">50K"}), 2, 3, "", "", "")
    dataset = _dataset(
        pd.DataFrame({"age": [25, 38], "workclass": [" ?", "Private"]}),
        pd.DataFrame({"income": [" <=50K. ", ">50K"]}),
    )

    result = prepare_dataset(dataset, spec)

    assert result.columns.tolist() == ["age", "workclass", "target"]
    assert result["target"].tolist() == ["<=50K", ">50K"]
    assert pd.isna(result.loc[0, "workclass"])


def test_wdbc_identifier_is_verified_from_metadata_and_excluded() -> None:
    spec = DatasetSpec("wdbc-test", 17, frozenset({"B", "M"}), 2, 2, "", "", "", True)
    dataset = _dataset(
        pd.DataFrame({"radius": [1.0, 2.0]}),
        pd.DataFrame({"Diagnosis": [" B ", "M"]}),
        ids=pd.DataFrame({"ID": [1001, 1002]}),
        variables=pd.DataFrame(
            {"name": ["ID", "Diagnosis", "radius"], "role": ["ID", "Target", "Feature"]}
        ),
    )

    result = prepare_dataset(dataset, spec)

    assert result.columns.tolist() == ["radius", "target"]
    assert result["target"].tolist() == ["B", "M"]
    assert "ID" not in result.columns


def test_wdbc_rejects_unverified_identifier_metadata() -> None:
    dataset = _dataset(
        pd.DataFrame({"radius": [1.0]}),
        pd.DataFrame({"Diagnosis": ["B"]}),
        ids=pd.DataFrame({"ID": [1001]}),
        variables=pd.DataFrame({"name": ["ID"], "role": ["Feature"]}),
    )
    spec = DatasetSpec("wdbc-test", 17, frozenset({"B"}), 1, 2, "", "", "", True)

    with pytest.raises(ValueError, match="identifier metadata"):
        prepare_dataset(dataset, spec)


def test_profile_records_hash_counts_and_distribution(tmp_path) -> None:
    frame = pd.DataFrame({"feature": [1, None], "target": ["B", "M"]})
    output = tmp_path / "fixture.csv"
    frame.to_csv(output, index=False)

    profile = profile_dataset(frame, output)

    assert len(profile["sha256"]) == 64
    assert profile["rows"] == 2
    assert profile["columns"] == 2
    assert profile["class_distribution"] == {"B": 1, "M": 1}
    assert profile["missing_values"]["feature"] == 1
