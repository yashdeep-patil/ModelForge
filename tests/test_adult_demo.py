"""Offline tests for the explicit Adult-demo-only contradictory-group policy."""

import pandas as pd
import pytest

from modelforge.adult_demo import clean_adult_demo, verify_cv_group_isolation
from modelforge.data import ValidationError, load_and_validate_csv
from modelforge.split import split_dataset


def test_adult_demo_removes_full_conflicting_groups_after_exact_duplicates() -> None:
    raw = pd.DataFrame(
        {
            "feature": ["duplicate", "duplicate", "conflict", "conflict", "safe-a", "safe-b"],
            "target": ["A", "A", "A", "B", "A", "B"],
        }
    )
    result = clean_adult_demo(raw)

    assert result.exact_duplicates_removed == 1
    assert result.conflicting_groups == 1
    assert result.conflicting_rows_removed == 2
    assert result.conflicting_class_counts == {"A": 1, "B": 1}
    assert result.frame["feature"].tolist() == ["duplicate", "safe-a", "safe-b"]


def test_generic_upload_validation_remains_strict_for_conflicting_features() -> None:
    lines = ["feature,target"] + ["same,A", "same,B"] + [f"a{i},A" for i in range(8)] + [f"b{i},B" for i in range(8)]
    dataset = load_and_validate_csv(("\n".join(lines) + "\n").encode(), target_column="target")

    # The named Adult cleaner was not called: generic validation retains data,
    # and the generic splitter continues to reject the ambiguity as before.
    assert len(dataset.frame) == 18
    with pytest.raises(ValidationError, match="conflicting"):
        split_dataset(dataset)


def test_cleaned_data_has_no_cv_feature_group_leakage() -> None:
    frame = pd.DataFrame(
        {
            "feature": [f"a{i}" for i in range(5)] + [f"b{i}" for i in range(5)],
            "target": ["A"] * 5 + ["B"] * 5,
        }
    )
    verify_cv_group_isolation(frame)
