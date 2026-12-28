"""Reproduce and safely migrate the SQLite schema used by the local API."""
import sqlite3

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from api.main import create_app


def test_existing_sqlite_upgrade_preserves_rows_and_restores_overview(tmp_path, monkeypatch):
    database = tmp_path / "app.db"
    url = f"sqlite:///{database.as_posix()}"
    monkeypatch.setenv("MODELFORGE_DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "001_initial")
    with sqlite3.connect(database) as connection:
        connection.execute("INSERT INTO datasets (id, path, sha256, size_bytes, created_at) VALUES (?, ?, ?, ?, ?)", ("example", "example.csv", "a" * 64, 1, "2026-01-01 00:00:00"))
        connection.execute("INSERT INTO experiments (id, dataset_id, status, config_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)", ("experiment", "example", "completed", "{}", "2026-01-01 00:00:00", "2026-01-01 00:00:00"))

    before = create_app(url, tmp_path / "runtime", isolated_test=True)
    with TestClient(before, raise_server_exceptions=False) as client:
        readiness = client.get("/ready")
        assert readiness.status_code == 503
        assert "migration required" in readiness.json()["error"]["message"].lower()
        assert client.get("/v1/overview").status_code == 500

    command.upgrade(Config("alembic.ini"), "head")
    after = create_app(url, tmp_path / "runtime", isolated_test=True)
    with TestClient(after) as client:
        assert client.get("/ready").status_code == 200
        assert client.get("/v1/overview").status_code == 200
        assert client.get("/v1/overview").json()["experiments"] == 1
        assert client.get("/v1/datasets/example").status_code == 200
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT version_num FROM alembic_version").fetchone()[0] == "004_monitoring"
        assert connection.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM experiments").fetchone()[0] == 1


def test_readiness_rejects_missing_or_unknown_revision(tmp_path, monkeypatch):
    database = tmp_path / "app.db"
    url = f"sqlite:///{database.as_posix()}"
    monkeypatch.setenv("MODELFORGE_DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "head")
    app = create_app(url, tmp_path / "runtime", isolated_test=True)
    with TestClient(app) as client:
        with sqlite3.connect(database) as connection:
            connection.execute("UPDATE alembic_version SET version_num = 'unknown_revision'")
        assert client.get("/ready").status_code == 503
        with sqlite3.connect(database) as connection:
            connection.execute("DROP TABLE alembic_version")
        response = client.get("/ready")
        assert response.status_code == 503
        assert "migration required" in response.json()["error"]["message"].lower()
