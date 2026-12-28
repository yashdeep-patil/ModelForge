import numpy as np
import pandas as pd
import pytest

from modelforge.monitoring import DriftConfig, aggregate, build_reference, compare
from api.monitoring import _merge_counts


def test_stable_and_shifted_numerical_and_categorical_distributions():
    development = pd.DataFrame({"number": np.arange(100, dtype=float), "category": ["a", "b"] * 50})
    ref = build_reference(development, [("number", "numeric"), ("category", "categorical")])
    stable = compare(ref, [aggregate(development, ref)])["features"]
    assert all(item["status"] == "normal" for item in stable)
    shifted = pd.DataFrame({"number": np.arange(100, dtype=float) + 1000, "category": ["new"] * 100})
    items = {item["name"]: item for item in compare(ref, [aggregate(shifted, ref)])["features"]}
    assert items["number"]["status"] == "critical" and items["number"]["ks_binned"] > .8
    assert items["category"]["status"] == "critical" and items["category"]["unseen_rate"] == 1


def test_missing_constant_outlier_and_insufficient_samples():
    development = pd.DataFrame({"x": [1.] * 50, "c": ["a"] * 50})
    reference = build_reference(development, [("x", "numeric"), ("c", "categorical")])
    observed = pd.DataFrame({"x": [None] * 25 + [1000000.] * 25, "c": [None] * 25 + ["a"] * 25})
    result = compare(reference, [aggregate(observed, reference)])["features"]
    assert all(item["status"] == "critical" and item["missing_rate"] == .5 and item["missing_rate_change"] == .5 for item in result)
    assert all(item["status"] == "insufficient_data" for item in compare(reference, [aggregate(development.head(5), reference)])["features"])
    observed = pd.DataFrame({"x": [1000000.] * 50, "c": ["a"] * 50})
    assert compare(reference, [aggregate(observed, reference)])["features"][0]["ks_binned"] > .9


def test_threshold_configuration_validation():
    with pytest.raises(ValueError):
        DriftConfig(psi_warning=.3, psi_critical=.2)


def test_streamed_aggregation_matches_full_comparison():
    development = pd.DataFrame({"x": range(100), "category": ["a", "b"] * 50})
    reference = build_reference(development, [("x", "numeric"), ("category", "categorical")])
    parts = [aggregate(development.iloc[start:start + 10], reference) for start in range(0, 100, 10)]
    merged = None
    for part in parts:
        merged = _merge_counts(merged, part)
    assert compare(reference, [merged]) == compare(reference, parts)
    with pytest.raises(ValueError):
        _merge_counts(merged, {"other": {"rows": 1, "missing": 0, "bins": [1]}})
