"""API integration with synthetic data and isolated SQLite databases."""
import json
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from api.main import create_app
from modelforge.database import ActiveExperiment, Dataset, Experiment, ModelArtifact, MonitoringObservation, MonitoringReference, PredictionEvent, make_engine


@pytest.fixture
def setup(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'api.db').as_posix()}"
    monkeypatch.setenv("MODELFORGE_DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "head")
    app = create_app(url, tmp_path / "runtime", isolated_test=True)
    with TestClient(app) as client:
        yield client, app


def csv_data(task):
    if task == "classification":
        return "x,kind,target\n" + "".join(f"{i},{'a' if i % 2 else 'b'},{'yes' if i % 2 else 'no'}\n" for i in range(60))
    return "x,kind,target\n" + "".join(f"{i},{'a' if i % 2 else 'b'},{i * 1.5}\n" for i in range(60))


@pytest.mark.parametrize("task,algorithm", [("classification", "logistic_regression"), ("regression", "ridge")])
def test_complete_workflow(setup, task, algorithm):
    client, app = setup
    assert client.get("/ready").status_code == 200
    uploaded = client.post("/v1/datasets", files={"file": ("source.csv", csv_data(task), "text/csv")})
    assert uploaded.status_code == 201
    dataset = uploaded.json()["id"]
    assert client.get(f"/v1/datasets/{dataset}").status_code == 200
    structure = client.get(f"/v1/datasets/{dataset}/structure").json()
    assert structure["rows"] == 60 and structure["columns"] == ["x", "kind", "target"]
    profile = client.post(f"/v1/datasets/{dataset}/profile", json={"target_column": "target", "task_type": task}).json()
    assert profile["scope"] == "development" and profile["development_rows"] == 48
    body = {"dataset_id": dataset, "target_column": "target", "task_type": task, "candidates": [algorithm], "budget_seconds": 120}
    if task == "classification":
        body["positive_class"] = "yes"
    response = client.post("/v1/experiments", json=body)
    assert response.status_code == 202
    experiment = client.get(f"/v1/experiments/{response.json()['id']}").json()
    assert experiment["status"] == "completed", experiment
    model_id = experiment["result"]["model_id"]
    assert profile["split_hash"] == experiment["result"]["split_hash"]
    assert client.get(f"/v1/models/{model_id}/schema").json()["feature_names"] == ["x", "kind"]
    prediction = client.post("/v1/predict", json={"model_id": model_id, "rows": [{"x": 13, "kind": "a"}]})
    assert prediction.status_code == 200, prediction.text
    assert len(prediction.json()["predictions"]) == 1
    assert client.get(f"/v1/models/{model_id}").status_code == 200
    explanation = client.post(f"/v1/models/{model_id}/explain", json={"rows": [{"x": 13, "kind": "a"}]})
    assert explanation.status_code == 200, explanation.text
    assert explanation.json()["scope"] == "individual input" and explanation.json()["max_additivity_error"] < 1e-4
    assert explanation.json()["model_output"] == pytest.approx(explanation.json()["base_value"] + sum(feature["value"] for feature in explanation.json()["features"]))
    global_explanation = client.post(f"/v1/models/{model_id}/explain", json={})
    assert global_explanation.status_code == 200 and global_explanation.json()["scope"] == "development sample"
    if task == "regression":
        assert client.get(f"/v1/experiments/{response.json()['id']}/residual-plot").status_code == 200
    assert client.get("/v1/overview").json()["prediction_events"] == 1
    assert client.get("/v1/services").json() == {"api": "ready", "database": "ready", "mlflow": "ready"}
    assert {item["dataset"] for item in client.get("/v1/benchmarks").json()} == {"Adult", "WDBC", "Auto MPG"}
    assert len(client.get("/v1/models").json()) == 1
    with app.state.sessions() as session:
        event = session.scalar(select(PredictionEvent))
        assert event.row_count == 1 and not hasattr(event, "rows")
    batch = client.post("/v1/predict", json={"model_id": model_id, "rows": [{"x": 1000 + i, "kind": "unseen"} for i in range(30)]})
    assert batch.status_code == 200
    invalid = client.post("/v1/predict", json={"model_id": model_id, "rows": [{"x": "invalid", "kind": "a"}]})
    assert invalid.status_code == 422
    monitoring = client.get(f"/v1/monitoring/{model_id}")
    assert monitoring.status_code == 200, monitoring.text
    report = monitoring.json()
    assert report["reference"]["rows"] == 48
    assert report["operational"]["requests"] == 3 and report["operational"]["rows"] == 31
    assert report["operational"]["errors"] == 1 and report["operational"]["p95_ms"] is not None
    assert report["history"] and any(item["status"] == "critical" for item in report["drift"]["features"])
    with app.state.sessions() as session:
        assert session.get(MonitoringReference, model_id).split_hash == profile["split_hash"]
        observation = session.scalar(select(MonitoringObservation).where(MonitoringObservation.model_id == model_id))
        assert observation.row_count == 31 and "unseen" not in observation.counts_json and "1000" not in observation.counts_json
    fresh_engine = make_engine(str(app.state.engine.url))
    try:
        with fresh_engine.connect() as connection:
            assert connection.execute(select(MonitoringObservation.row_count).where(MonitoringObservation.model_id == model_id)).scalar_one() == 31
    finally:
        fresh_engine.dispose()


def test_validation_lock_and_foreign_keys(setup):
    client, app = setup
    assert client.post("/v1/datasets", files={"file": ("x.csv", "a,b\n1\n", "text/csv")}).status_code == 422
    response = client.post("/v1/datasets", files={"file": ("x.csv", csv_data("regression"), "text/csv")})
    dataset = response.json()["id"]
    exp_id = str(uuid.uuid4())
    with app.state.sessions.begin() as session:
        session.add(Experiment(id=exp_id, dataset_id=dataset, status="running", config_json="{}"))
        session.flush()
        session.add(ActiveExperiment(id=1, experiment_id=exp_id))
    assert client.post("/v1/experiments", json={"dataset_id": dataset, "target_column": "target", "task_type": "regression"}).status_code == 409
    with pytest.raises(IntegrityError):
        with app.state.sessions.begin() as session:
            session.add(ModelArtifact(id="bad", experiment_id="missing"))
    assert client.post("/v1/experiments", json={"dataset_id": dataset, "target_column": "target", "task_type": "regression", "budget_seconds": -1}).status_code == 422
    assert client.post("/v1/experiments", json={"dataset_id": dataset, "target_column": "target", "task_type": "regression", "candidates": []}).status_code == 422
    assert client.get("/health").headers["x-request-id"]


def test_startup_recovery(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'recovery.db').as_posix()}"
    monkeypatch.setenv("MODELFORGE_DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "head")
    app = create_app(url, tmp_path / "runtime", isolated_test=True)
    with app.state.sessions.begin() as session:
        session.add(Dataset(id="dataset", path="dataset.csv", sha256="a" * 64, size_bytes=1))
        session.flush()
        session.add(Experiment(id="experiment", dataset_id="dataset", status="running", config_json="{}"))
        session.flush()
        session.add(ActiveExperiment(id=1, experiment_id="experiment"))
    with TestClient(app) as client:
        assert client.get("/v1/experiments/experiment").json()["status"] == "interrupted"
        with app.state.sessions() as session:
            assert session.get(ActiveExperiment, 1) is None


def test_upload_and_transport_limits(setup):
    client, _ = setup
    malformed = client.post("/v1/datasets", headers={"content-length": "unknown"})
    assert malformed.status_code == 400
    assert malformed.json()["error"]["request_id"] == malformed.headers["x-request-id"]
    response = client.post("/v1/datasets", content=b"x", headers={"content-length": str(22 * 1024 * 1024)})
    assert response.status_code == 413
    assert response.headers["x-request-id"]
    response = client.post("/v1/datasets", files={"file": ("large.csv", b"x" * (20 * 1024 * 1024 + 1), "text/csv")})
    assert response.status_code == 413


def test_non_sqlite_runtime_rejected():
    with pytest.raises(ValueError, match="SQLite"):
        make_engine("mssql+pyodbc://server/db?driver=ODBC+Driver+18+for+SQL+Server")
    with pytest.raises(ValueError, match="SQLite"):
        make_engine("mssql+pyodbc://remote.example/db?Encrypt=yes&TrustServerCertificate=yes")


def test_concurrent_admission_and_failure_releases_slot(setup, monkeypatch):
    client, app = setup
    dataset = client.post("/v1/datasets", files={"file": ("x.csv", csv_data("regression"), "text/csv")}).json()["id"]
    entered, release = threading.Event(), threading.Event()

    def fail_training(*args, **kwargs):
        entered.set()
        assert release.wait(30)
        raise ValueError("synthetic training failure")

    monkeypatch.setattr("api.main.run_automl", fail_training)
    body = {"dataset_id": dataset, "target_column": "target", "task_type": "regression"}
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(client.post, "/v1/experiments", json=body)
        try:
            assert entered.wait(30)
            second = client.post("/v1/experiments", json=body)
            assert second.status_code == 409
        finally:
            release.set()
        response = first.result(timeout=30)
    experiment = client.get(f"/v1/experiments/{response.json()['id']}").json()
    assert experiment["status"] == "failed" and "Experiment failed" in experiment["error"]
    assert "synthetic training failure" not in experiment["error"]
    with app.state.sessions() as session:
        assert session.get(ActiveExperiment, 1) is None
