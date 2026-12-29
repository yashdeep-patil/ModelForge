"""Dashboard profiles must never include held-out feature statistics."""
import json

import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from api.dashboard import attribution_limitation, development_intelligence
from api.holdout import split_upload
from api.main import create_app
from modelforge.database import Experiment


def test_profile_excludes_holdout_and_explicit_identifiers(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    monkeypatch.setenv("MODELFORGE_DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "head")
    app = create_app(url, tmp_path / "runtime", isolated_test=True)
    _, holdout = train_test_split(list(range(50)), test_size=0.2, random_state=42)
    missing_index = holdout[0]
    rows = ["id,x,other,target"]
    rows.extend(f"{i},{'' if i == missing_index else i},{i * 3},{i * 2}" for i in range(50))
    with TestClient(app) as client:
        response = client.post("/v1/datasets", files={"file": ("data.csv", "\n".join(rows) + "\n", "text/csv")})
        dataset = response.json()["id"]
        profile = client.post(f"/v1/datasets/{dataset}/profile", json={"target_column": "target", "excluded_columns": ["id"], "task_type": "regression"})
        assert profile.status_code == 200, profile.text
        result = profile.json()
        assert result["scope"] == "development" and result["development_rows"] == 40
        assert {feature["name"] for feature in result["features"]} == {"x", "other"}
        assert next(feature for feature in result["features"] if feature["name"] == "x")["missing"] == 0
    assert "intelligence" not in result


def test_opt_in_profile_uses_only_development_values(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    monkeypatch.setenv("MODELFORGE_DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "head")
    app = create_app(url, tmp_path / "runtime", isolated_test=True)
    development, holdout = train_test_split(list(range(60)), test_size=0.2, random_state=42)
    held = set(holdout)
    csv_rows = ["identifier,x,double,constant,category,target"]
    csv_rows += [
        f"EXCLUDED-{i},{10000 + i if i in held else i},{i * 2},7,"
        f"{'HOLDOUT-ONLY' if i in held else 'dev-category'},{9000 + i if i in held else i * 3}"
        for i in range(60)
    ]
    with TestClient(app) as client:
        uploaded = client.post("/v1/datasets", files={"file": ("synthetic.csv", "\n".join(csv_rows), "text/csv")})
        assert uploaded.status_code == 201, uploaded.text
        path = f"/v1/datasets/{uploaded.json()['id']}/profile"
        settings = {"target_column": "target", "task_type": "regression", "excluded_columns": ["identifier"],
                    "include_intelligence": True}
        response = client.post(path, json=settings)
        assert response.status_code == 200, response.text
        assert "HOLDOUT-ONLY" not in response.text
        assert "EXCLUDED-" not in response.text
        result = response.json()
        assert result["scope"] == "development"
        data = result["intelligence"]
        assert data["preview"]["columns"] == ["x", "double", "constant", "category", "target"]
        assert len(data["preview"]["rows"]) == 20
        assert all(row[0] in development and row[-1] == row[0] * 3 for row in data["preview"]["rows"])
        assert data["numeric_distributions"]["x"]["bins"][-1]["upper"] == max(development)
        assert data["target_distribution"]["bins"][-1]["upper"] == 3 * max(development)
        assert data["numeric_distributions"]["constant"]["bins"] == [{"lower": 7, "upper": 7, "count": 48}]
        assert data["correlations"]["columns"] == ["x", "double"]
        assert abs(data["correlations"]["values"][0][1] - 1) < 1e-10
        assert client.post(path, json={**settings, "target_column": "nope"}).status_code == 422


def test_intelligence_bounds_preview_and_handles_disjoint_numeric_data():
    features = ["x", "y", "missing", *[f"feature{i}" for i in range(16)]]
    frame = pd.DataFrame({
        "x": [1, 2, 3, None, None, None], "y": [None, None, None, 1, 2, 3],
        "missing": [float("nan")] * 6, "target": ["yes"] * 4 + ["no"] * 2,
        **{column: ["a" * 200] * 6 for column in features[3:]},
    })
    result = development_intelligence(frame, features, "target", "classification")
    assert result["preview"]["columns"] == [*features[:16], "target"]
    assert len(result["preview"]["rows"][0][3]) == 160
    assert result["numeric_distributions"]["missing"] == {"bins": [], "observed": 0}
    assert result["correlations"]["values"] == [[1, None], [None, 1]]
    assert result["target_distribution"] == [{"label": "yes", "count": 4}, {"label": "no", "count": 2}]


def test_api_attribution_limitation_matches_output_space():
    assert "Log-odds" in attribution_limitation("log_odds")
    assert "Log-odds" not in attribution_limitation("prediction")
    assert "uncalibrated" in attribution_limitation("probability")


@pytest.fixture
def holdout_upload(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'holdout.db').as_posix()}"
    monkeypatch.setenv("MODELFORGE_DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "head")
    runtime = tmp_path / "runtime"
    rows = ["row_value,other,binary,continuous"]
    rows.extend(f"{i},{i * 3},{i % 2},{i * 5}" for i in range(60))
    payload = "\n".join(rows).encode()
    classification = {"target_column": "binary", "task_type": "classification", "excluded_columns": ["continuous"]}
    regression = {"target_column": "continuous", "task_type": "regression", "excluded_columns": ["binary"]}
    _, class_split = split_upload(payload, "binary", ["continuous"], "classification")
    _, regression_split = split_upload(payload, "continuous", ["binary"], "regression")
    assert set(class_split.manifest["holdout_row_ids"]) & set(regression_split.manifest["development_row_ids"])
    return url, runtime, payload, classification, regression, class_split.manifest["split_hash"]


def test_reservation_survives_restart_and_blocks_reuploaded_holdout_exposure(holdout_upload, monkeypatch):
    url, runtime, payload, classification, regression, _ = holdout_upload
    with TestClient(create_app(url, runtime, isolated_test=True)) as client:
        original = client.post("/v1/datasets", files={"file": ("data.csv", payload)}).json()["id"]
        legacy = client.post(f"/v1/datasets/{original}/profile", json=classification)
        assert legacy.status_code == 200 and "intelligence" not in legacy.json()

    def stop_training(*args, **kwargs):
        raise ValueError("Synthetic experiment admission test")

    monkeypatch.setattr("api.main.run_automl", stop_training)
    with TestClient(create_app(url, runtime, isolated_test=True)) as client:
        duplicate = client.post("/v1/datasets", files={"file": ("renamed.csv", payload)}).json()["id"]
        assert duplicate != original
        path = f"/v1/datasets/{duplicate}/profile"
        for opt_in in (True, False):
            conflict = client.post(path, json={**regression, "include_intelligence": opt_in})
            assert conflict.status_code == 409
            assert set(conflict.json()) == {"error"}
        safe = client.post(path, json={**classification, "include_intelligence": True})
        assert safe.status_code == 200
        assert safe.json()["split_hash"] == legacy.json()["split_hash"]
        assert client.post("/v1/experiments", json={**regression, "dataset_id": duplicate}).status_code == 409
        valid = client.post("/v1/experiments", json={**classification, "dataset_id": duplicate, "positive_class": 1})
        assert valid.status_code == 202


@pytest.mark.parametrize("status", ["completed", "running"])
def test_profiles_respect_experiment_holdouts_created_before_first_profile(holdout_upload, status):
    url, runtime, payload, classification, regression, split_hash = holdout_upload
    app = create_app(url, runtime, isolated_test=True)
    with TestClient(app) as client:
        original = client.post("/v1/datasets", files={"file": ("original.csv", payload)}).json()["id"]
        duplicate = client.post("/v1/datasets", files={"file": ("duplicate.csv", payload)}).json()["id"]
        with app.state.sessions.begin() as session:
            session.add(Experiment(id="older-experiment", dataset_id=original, status=status,
                                   config_json=json.dumps(classification),
                                   result_json=json.dumps({"split_hash": split_hash}) if status == "completed" else None))
        path = f"/v1/datasets/{duplicate}/profile"
        response = client.post(path, json={**regression, "include_intelligence": True})
        assert response.status_code == 409
        assert set(response.json()) == {"error"}
        safe = client.post(path, json={**classification, "include_intelligence": True})
        assert safe.status_code == 200
        assert safe.json()["split_hash"] == split_hash


def test_nonfinite_numeric_labels_cannot_create_holdout_reservation(holdout_upload):
    url, runtime, _, _, _, _ = holdout_upload
    rows = ["x,label", *(f"{i},{'inf' if i % 2 else '1'}" for i in range(40))]
    with TestClient(create_app(url, runtime, isolated_test=True)) as client:
        dataset = client.post("/v1/datasets", files={"file": ("data.csv", "\n".join(rows))}).json()["id"]
        response = client.post(f"/v1/datasets/{dataset}/profile",
                               json={"target_column": "label", "include_intelligence": True})
        assert response.status_code == 422
        assert "finite" in response.json()["error"]["message"]
        assert not (runtime / "holdout-reservations").exists()
