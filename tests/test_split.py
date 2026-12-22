import pandas as pd
import pytest

from modelforge.data import ValidationError, load_and_validate_csv
from modelforge.split import split_dataset


def _binary_csv(rows_per_class: int = 10) -> bytes:
    lines = ["feature,target"]
    lines += [f"a{i},A" for i in range(rows_per_class)]
    lines += [f"b{i},B" for i in range(rows_per_class)]
    return ("\n".join(lines) + "\n").encode()


def test_split_is_reproducible_stratified_and_disjoint() -> None:
    dataset = load_and_validate_csv(_binary_csv(), target_column="target")
    first, second = split_dataset(dataset), split_dataset(dataset)
    assert first.manifest == second.manifest
    assert len(first.holdout) == 4
    assert first.manifest["development_class_counts"] == {"A": 8, "B": 8}
    assert first.manifest["holdout_class_counts"] == {"A": 2, "B": 2}
    assert not set(first.manifest["development_row_ids"]) & set(first.manifest["holdout_row_ids"])
    assert len(first.manifest["split_hash"]) == 64


def test_exact_duplicates_removed_and_duplicate_features_do_not_leak() -> None:
    lines = ["feature,target"] + ["same,A", "same,A"] + [f"a{i},A" for i in range(8)] + [f"b{i},B" for i in range(10)]
    dataset = load_and_validate_csv(("\n".join(lines) + "\n").encode(), target_column="target")
    result = split_dataset(dataset)
    assert dataset.duplicates_removed == 1
    assert "same" not in set(result.development["feature"]) & set(result.holdout["feature"])


def test_conflicting_identical_features_and_insufficient_minority_are_rejected() -> None:
    lines = ["feature,target"] + ["same,A", "same,B"] + [f"a{i},A" for i in range(8)] + [f"b{i},B" for i in range(8)]
    dataset = load_and_validate_csv(("\n".join(lines) + "\n").encode(), target_column="target")
    with pytest.raises(ValidationError, match="conflicting"):
        split_dataset(dataset)
    with pytest.raises(ValidationError, match="needs at least"):
        load_and_validate_csv(b"x,target\na,A\nb,A\nc,A\nd,A\ne,B\nf,B\ng,B\nh,B\n", target_column="target")
