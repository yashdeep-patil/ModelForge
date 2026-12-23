import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from modelforge.explain import aggregate, explain
from modelforge.preprocess import infer_feature_schema, make_estimator_pipeline


def test_aggregation_and_dimensions():
    names, values = aggregate([[1, 2, -1]], ["a", "b", "b"])
    assert names == ["a", "b"]
    assert values.tolist() == [[1, 1]]
    with pytest.raises(ValueError, match="dimensions"):
        aggregate([[1]], ["a", "b"])


def test_linear_mapping_additivity_and_limits():
    x = pd.DataFrame({"number": [1., 2., 3., 4., 5., 6.], "category": ["a", "b", "a", "b", "a", "b"]})
    model = make_estimator_pipeline(x, LogisticRegression()).fit(x, [0, 0, 0, 1, 1, 1])
    schema = infer_feature_schema(x)
    bundle = {"pipeline": model, "schema": {"feature_names": schema.feature_names, "feature_kinds": schema.feature_kinds, "label_mapping": {"no": 0, "yes": 1}, "positive_class": "yes"}}
    one = explain(bundle, x, x.iloc[:2]); two = explain(bundle, x, x.iloc[:2])
    assert one["output_space"] == "log_odds" and one["positive_class"] == "yes"
    assert one["values"].shape[0] == 2 and len(one["feature_names"]) == one["values"].shape[1]
    assert one["max_additivity_error"] < 1e-4
    assert np.allclose(one["values"], two["values"])
    with pytest.raises(ValueError, match="100"):
        explain(bundle, pd.concat([x] * 17), x)
    bundle["pipeline"] = make_estimator_pipeline(x, DummyClassifier()).fit(x, [0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError, match="Unsupported"):
        explain(bundle, x, x)


@pytest.mark.parametrize("estimator", [XGBClassifier(n_estimators=4, max_depth=2, n_jobs=1, random_state=42), RandomForestClassifier(n_estimators=4, random_state=42)])
def test_tree_explanations_binary_orientation_and_additivity(estimator):
    x = pd.DataFrame({"number": np.arange(12, dtype=float), "category": ["a", "b"] * 6})
    y = [0] * 6 + [1] * 6
    pipeline = make_estimator_pipeline(x, estimator).fit(x, y)
    schema = infer_feature_schema(x)
    bundle = {"pipeline": pipeline, "schema": {"feature_names": schema.feature_names, "feature_kinds": schema.feature_kinds, "label_mapping": {"no": 0, "yes": 1}, "positive_class": "yes"}}
    result = explain(bundle, x, x.iloc[:4])
    assert result["values"].shape == (4, len(result["feature_names"]))
    assert result["max_additivity_error"] < 1e-4
    assert result["output_space"] == ("log_odds" if isinstance(estimator, XGBClassifier) else "probability")
    bundle["schema"]["positive_class"] = "no"
    reverse = explain(bundle, x, x.iloc[:4])
    assert reverse["max_additivity_error"] < 1e-4
    if isinstance(estimator, XGBClassifier):
        assert np.allclose(result["values"], -reverse["values"])
        assert np.allclose(result["base_values"], -reverse["base_values"])
