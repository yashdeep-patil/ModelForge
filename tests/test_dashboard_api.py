"""Dashboard profiles must never include held-out feature statistics."""
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from api.main import create_app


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
