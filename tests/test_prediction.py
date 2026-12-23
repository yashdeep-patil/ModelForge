import pytest

from modelforge.artifacts import load_bundle, publish_bundle
from modelforge.data import ValidationError
from modelforge.predict import predict_batch
from test_artifacts import source


def test_prediction_reorders_allows_missing_and_unseen(source):
    root, checkpoint, report, x = source
    publish_bundle(root, "test-1", checkpoint, report, {})
    bundle = load_bundle(root, "test-1")
    result = predict_batch(bundle, [{"category": "unseen", "age": None}, {"category": "a", "age": 1.0}])
    assert [p["label"] for p in result["predictions"]] == ["no", "no"]
    assert result["predictions"][0]["positive_probability"] == 0.5
    assert result["duration_ms"] >= 0
    assert predict_batch(bundle, [{"age": None, "category": "a"}])["predictions"][0]["label"] == "no"


def test_invalid_rows_and_limit(source):
    root, checkpoint, report, _ = source
    publish_bundle(root, "test-1", checkpoint, report, {})
    bundle = load_bundle(root, "test-1")
    for rows in ([{"age": "bad", "category": "a"}], [{"age": 1}], [{"age": 1, "category": "a", "extra": 1}], [{"age": 1, "category": "a"}] * 101):
        with pytest.raises(ValidationError):
            predict_batch(bundle, rows)
