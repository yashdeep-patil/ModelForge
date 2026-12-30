"""Synthetic MLflow tracking, registry and fail-closed API tests."""
import hashlib
import json
from pathlib import Path

import pytest
import pandas as pd
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from api.main import create_app
from modelforge.models import make_classifier, make_regressor
from modelforge.preprocess import make_estimator_pipeline
from modelforge.tracking import _save_tracking_model


@pytest.fixture
def api(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    monkeypatch.setenv("MODELFORGE_DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "head")
    app = create_app(url, tmp_path / "runtime", isolated_test=True)
    with TestClient(app) as client:
        yield client, app, tmp_path


def create_run(client, factor=2, tune=False):
    data = "number,kind,target\n" + "".join(f"{i},{'a' if i % 2 else 'b'},{i * factor}\n" for i in range(50))
    response = client.post("/v1/datasets", files={"file": ("synthetic.csv", data, "text/csv")})
    assert response.status_code == 201
    response = client.post("/v1/experiments", json={"dataset_id": response.json()["id"], "target_column": "target", "task_type": "regression", "candidates": ["ridge"], "budget_seconds": 120, "tune": tune, "tuning_trials": 1})
    assert response.status_code == 202
    experiment_id = response.json()["id"]
    experiment = client.get(f"/v1/experiments/{experiment_id}").json()
    assert experiment["status"] == "completed", experiment
    return experiment_id, experiment["result"]["model_id"]


def test_registry_promotion_rollback_and_integrity(api, monkeypatch):
    client, app, tmp_path = api
    exp1, model1 = create_run(client, tune=True)
    exp2, model2 = create_run(client, 3)
    ref1 = client.get(f"/v1/experiments/{exp1}/tracking").json()
    ref2 = client.get(f"/v1/experiments/{exp2}/tracking").json()
    assert ref1["registry_name"] == ref2["registry_name"] == "modelforge-regression"
    assert int(ref2["registry_version"]) > int(ref1["registry_version"])
    assert len(client.get("/v1/registry/versions").json()) == 2
    manifest = tmp_path / "runtime" / "models" / model1 / "manifest.json"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == ref1["bundle_sha256"]
    tracking = app.state.tracker()
    parent = tracking.client.get_run(ref1["run_id"])
    assert parent.info.status == "FINISHED" and "holdout.rmse" in parent.data.metrics
    summary_path = tracking.client.download_artifacts(ref1["run_id"], "explainability-summary.json")
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    assert summary["status"] == "completed" and summary["max_additivity_error"] < 1e-4
    assert "number" not in json.dumps(summary) and "kind" not in json.dumps(summary)
    children = tracking.client.search_runs([parent.info.experiment_id], f"tags.mlflow.parentRunId = '{ref1['run_id']}'")
    assert any(child.data.tags["mlflow.runName"] == "candidate:ridge" for child in children)
    assert any(child.data.tags["mlflow.runName"] == "trial:0" and "fold.rmse" in child.data.metrics for child in children)
    assert client.post("/v1/registry/modelforge-regression/candidate", json={"model_id": model2}).status_code == 200
    assert client.post("/v1/registry/modelforge-regression/rollback", json={"model_id": model1}).status_code == 409
    assert client.post("/v1/registry/modelforge-regression/promote", json={"model_id": model1}).json()["version"] == ref1["registry_version"]
    rows = [{"number": 10, "kind": "a"}]
    request = {"registry_name": "modelforge-regression", "alias": "champion", "rows": rows}
    prediction1 = client.post("/v1/predict", json=request).json()["predictions"][0]
    assert client.post("/v1/registry/modelforge-regression/promote", json={"model_id": model2}).status_code == 200
    prediction2 = client.post("/v1/predict", json=request).json()["predictions"][0]
    assert prediction2 != prediction1
    assert client.post("/v1/registry/modelforge-regression/rollback", json={"model_id": model1}).status_code == 200
    assert client.post("/v1/registry/modelforge-regression/rollback", json={"model_id": model2}).status_code == 409
    assert client.post("/v1/predict", json=request).json()["predictions"][0] == pytest.approx(prediction1)
    # An out-of-band registry alias update is detected, not silently served.
    tracking.client.set_registered_model_alias(ref1["registry_name"], "champion", ref2["registry_version"])
    assert client.post("/v1/predict", json=request).status_code == 409
    assert client.post("/v1/registry/modelforge-regression/promote", json={"model_id": model1}).status_code == 409
    tracking.client.set_registered_model_alias(ref1["registry_name"], "champion", ref1["registry_version"])
    original_set = tracking.client.set_registered_model_alias
    def fail_after_remote_update(*args, **kwargs):
        original_set(*args, **kwargs)
        raise RuntimeError("synthetic interrupted alias update")
    with monkeypatch.context() as context:
        context.setattr(tracking.client, "set_registered_model_alias", fail_after_remote_update)
        assert client.post("/v1/registry/modelforge-regression/promote", json={"model_id": model2}).status_code == 503
    assert client.post("/v1/predict", json=request).status_code == 409
    original_set(ref1["registry_name"], "champion", ref1["registry_version"])
    version = tracking.client.get_model_version(ref1["registry_name"], ref1["registry_version"])
    tracking.client.create_model_version(ref1["registry_name"], version.source, ref1["run_id"])
    assert client.get("/v1/registry/versions").status_code == 409
    # MLflow model contents are checked against the independent application DB hash.
    model_path = tracking.root / ref1["run_id"] / "artifacts" / "model" / "model.skops"
    with open(model_path, "ab") as stream:
        stream.write(b"tampered")
    assert client.post("/v1/predict", json={"model_id": model1, "rows": rows}).status_code == 503


@pytest.mark.parametrize(("factory", "algorithm"), [
    (make_classifier, "random_forest"),
    (make_classifier, "xgboost"),
    (make_regressor, "random_forest"),
    (make_regressor, "xgboost"),
])
def test_tracking_exports_tree_models_with_the_reviewed_skops_types(tmp_path, factory, algorithm):
    features = pd.DataFrame({"number": range(12), "category": ["a", "b"] * 6})
    target = [0, 1] * 6
    estimator = factory(algorithm, {"n_estimators": 2})
    model = make_estimator_pipeline(features, estimator).fit(features, target)
    directory = tmp_path / "tracking-export"
    _save_tracking_model(model, directory)
    assert (directory / "model.skops").is_file()


def test_failed_tracking_never_completes_or_registers(api, monkeypatch):
    client, app, _ = api
    tracker = app.state.tracker()
    def failure(*args, **kwargs):
        raise RuntimeError("synthetic tracking failure secret-value")
    monkeypatch.setattr(tracker, "complete", failure)
    data = "x,target\n" + "".join(f"{i},{i * 2}\n" for i in range(40))
    dataset = client.post("/v1/datasets", files={"file": ("x.csv", data, "text/csv")}).json()["id"]
    response = client.post("/v1/experiments", json={"dataset_id": dataset, "target_column": "target", "task_type": "regression", "candidates": ["ridge"]})
    experiment = client.get(f"/v1/experiments/{response.json()['id']}").json()
    assert experiment["status"] == "failed" and "secret-value" not in experiment["error"]
    assert "Experiment failed" in experiment["error"]
    assert client.get("/v1/models").json() == []
    runs = tracker.client.search_runs([tracker.client.get_experiment_by_name("ModelForge").experiment_id])
    assert len(runs) == 1 and runs[0].info.status == "FAILED"
    assert tracker.client.search_registered_models() == []


def test_incomplete_run_not_registered(api):
    _, app, _ = api
    tracker = app.state.tracker()
    run_id = tracker.start("regression")
    with pytest.raises(Exception, match="successfully evaluated"):
        tracker.complete(run_id, {"status": "failed"}, Path("unused"))
    assert tracker.client.search_registered_models() == []


def test_failed_and_incomplete_trial_metadata(api):
    _, app, _ = api
    tracker = app.state.tracker()
    run_id = tracker.start("classification")
    tracker._child(run_id, "trial:0", {"status": "FAIL", "parameters": {"C": 1.5}, "folds": [{"fold": 0, "macro_f1": 0.4}]})
    tracker._child(run_id, "trial:1", {"status": "PRUNED", "parameters": {"C": 2.0}})
    parent = tracker.client.get_run(run_id)
    children = tracker.client.search_runs([parent.info.experiment_id], f"tags.mlflow.parentRunId = '{run_id}'")
    assert {child.data.tags["modelforge.status"] for child in children} == {"FAIL", "PRUNED"}
    assert all(child.info.status == "FAILED" and "C" in child.data.params for child in children)


