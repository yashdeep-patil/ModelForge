"""Opt-in tests against a migrated, dedicated local ModelForge database."""
import os
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError

from api.main import create_app
from modelforge.database import ActiveExperiment, Dataset, Experiment, ModelArtifact, MonitoringObservation, MonitoringReference, PredictionEvent
from modelforge.database import make_engine, make_sessions


@pytest.mark.parametrize("task,algorithm", [("classification", "logistic_regression"), ("regression", "ridge")])
def test_mssql_workflow(tmp_path, task, algorithm):
    url = os.environ.get("MODELFORGE_TEST_MSSQL_URL")
    if not url:
        pytest.skip("Set MODELFORGE_TEST_MSSQL_URL to run the actual MSSQL integration")
    app = create_app(url, tmp_path / "runtime", isolated_test=True)
    with app.state.sessions() as session:
        assert session.scalar(select(func.count()).select_from(ActiveExperiment)) == 0, "Refusing to disturb an active experiment"
    dataset_id = experiment_id = model_id = None
    try:
        with TestClient(app) as client:
            assert client.get("/ready").status_code == 200
            rows = "x,kind,target\n" + "".join(f"{i},{'a' if i % 2 else 'b'},{('yes' if i % 2 else 'no') if task == 'classification' else i * 1.5}\n" for i in range(60))
            dataset_id = client.post("/v1/datasets", files={"file": ("sample.csv", rows, "text/csv")}).json()["id"]
            body = {"dataset_id": dataset_id, "target_column": "target", "task_type": task, "candidates": [algorithm], "budget_seconds": 120}
            if task == "classification":
                body["positive_class"] = "yes"
            response = client.post("/v1/experiments", json=body)
            assert response.status_code == 202, response.text
            experiment_id = response.json()["id"]
            experiment = client.get(f"/v1/experiments/{experiment_id}").json()
            assert experiment["status"] == "completed", experiment
            model_id = experiment["result"]["model_id"]
            response = client.post("/v1/predict", json={"model_id": model_id, "rows": [{"x": 4, "kind": "a"}]})
            assert response.status_code == 200, response.text
            with pytest.raises(IntegrityError):
                with app.state.sessions.begin() as session:
                    session.add(ModelArtifact(id=str(uuid.uuid4()), experiment_id=str(uuid.uuid4())))
            with app.state.sessions.begin() as session:
                session.add(ActiveExperiment(id=1, experiment_id=experiment_id))
            conflict = client.post("/v1/experiments", json=body)
            assert conflict.status_code == 409
    finally:
        with app.state.sessions.begin() as session:
            if experiment_id:
                session.execute(delete(ActiveExperiment).where(ActiveExperiment.experiment_id == experiment_id))
            if model_id:
                session.execute(delete(MonitoringObservation).where(MonitoringObservation.model_id == model_id))
                session.execute(delete(MonitoringReference).where(MonitoringReference.model_id == model_id))
                session.execute(delete(PredictionEvent).where(PredictionEvent.model_id == model_id))
                session.execute(delete(ModelArtifact).where(ModelArtifact.id == model_id))
            if experiment_id:
                session.execute(delete(Experiment).where(Experiment.id == experiment_id))
            if dataset_id:
                session.execute(delete(Dataset).where(Dataset.id == dataset_id))


def test_mssql_atomic_admission():
    url = os.environ.get("MODELFORGE_TEST_MSSQL_URL")
    if not url:
        pytest.skip("Set MODELFORGE_TEST_MSSQL_URL to run the actual MSSQL integration")
    engine = make_engine(url)
    sessions = make_sessions(engine)
    dataset_id = str(uuid.uuid4())
    experiment_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    gate = threading.Barrier(2)
    try:
        with sessions.begin() as session:
            assert session.scalar(select(func.count()).select_from(ActiveExperiment)) == 0
            session.add(Dataset(id=dataset_id, path=dataset_id + ".csv", sha256="a" * 64, size_bytes=1))
            session.flush()
            for experiment_id in experiment_ids:
                session.add(Experiment(id=experiment_id, dataset_id=dataset_id, status="queued", config_json="{}"))
        def attempt(experiment_id):
            gate.wait(timeout=20)
            try:
                with sessions.begin() as session:
                    session.add(ActiveExperiment(id=1, experiment_id=experiment_id))
                    session.flush()
                return "accepted"
            except IntegrityError:
                return "conflict"
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(attempt, experiment_ids))
        assert sorted(results) == ["accepted", "conflict"]
    finally:
        with sessions.begin() as session:
            session.execute(delete(ActiveExperiment).where(ActiveExperiment.experiment_id.in_(experiment_ids)))
            session.execute(delete(Experiment).where(Experiment.id.in_(experiment_ids)))
            session.execute(delete(Dataset).where(Dataset.id == dataset_id))
        engine.dispose()
