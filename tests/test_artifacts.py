import hashlib
import json

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from modelforge.artifacts import load_bundle, publish_bundle
from modelforge.preprocess import infer_feature_schema, make_estimator_pipeline


@pytest.fixture
def source(tmp_path):
    x = pd.DataFrame({"age": [1., 2., 3., 4.], "category": ["a", "a", "b", "b"]})
    pipe = make_estimator_pipeline(x, DummyClassifier(strategy="prior"))
    pipe.fit(x, [0, 0, 1, 1])
    frozen = {"dataset_hash": "data", "split_hash": "split", "hyperparameters": {}, "label_mapping": {"no": 0, "yes": 1}, "positive_class": "yes"}
    checkpoint = tmp_path / "checkpoint.joblib"
    joblib.dump({"pipeline": pipe, "schema": infer_feature_schema(x), "label_mapping": frozen["label_mapping"], "frozen_hash": "frozen"}, checkpoint)
    report = tmp_path / "evaluation.json"
    report.write_text(json.dumps({"frozen": frozen, "frozen_hash": "frozen", "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}))
    return tmp_path / "models", checkpoint, report, x


def test_round_trip_and_immutable_publish(source):
    root, checkpoint, report, x = source
    publish_bundle(root, "test-1", checkpoint, report, {})
    bundle = load_bundle(root, "test-1")
    assert bundle["pipeline"].predict(x).tolist() == [0, 0, 0, 0]
    with pytest.raises(FileExistsError):
        publish_bundle(root, "test-1", checkpoint, report, {})


def test_corruption_and_unsafe_identifiers(source):
    root, checkpoint, report, _ = source
    with pytest.raises(ValueError):
        publish_bundle(root, "../evil", checkpoint, report, {})
    publish_bundle(root, "test-1", checkpoint, report, {})
    (root / "test-1" / "pipeline.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(root, "test-1")


def test_unexpected_file_is_rejected(source):
    root, checkpoint, report, _ = source
    publish_bundle(root, "test-1", checkpoint, report, {})
    (root / "test-1" / "unexpected.txt").write_text("unexpected")
    with pytest.raises(ValueError, match="Unexpected"):
        load_bundle(root, "test-1")


def test_failed_atomic_publication_cleans_staging(source, monkeypatch):
    import modelforge.artifacts as artifacts
    root, checkpoint, report, _ = source
    def fail(*args):
        raise OSError("synthetic failure")
    monkeypatch.setattr(artifacts.os, "rename", fail)
    with pytest.raises(OSError):
        publish_bundle(root, "test-1", checkpoint, report, {})
    assert list(root.iterdir()) == []
