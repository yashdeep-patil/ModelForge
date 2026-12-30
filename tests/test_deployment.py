"""Portable SQLite deployment checks."""
from contextlib import contextmanager
from pathlib import Path
import pytest
import yaml
from modelforge import mlflow_server, init_mlflow
from modelforge.runtime_config import sqlite_url


def test_compose_uses_shared_runtime_and_loopback():
    config = yaml.safe_load(Path('compose.yaml').read_text())
    api, mlflow, ui = (config['services'][x] for x in ('api','mlflow','dashboard'))
    assert all(port.startswith('127.0.0.1:') for port in api['ports'])
    assert ui['network_mode'] == mlflow['network_mode'] == 'service:api'
    assert all('healthcheck' in service for service in (api, mlflow, ui))
    assert 'mssql' not in Path('compose.yaml').read_text().lower()


def test_server_rejects_non_sqlite(tmp_path, monkeypatch):
    monkeypatch.setenv('MODELFORGE_DATABASE_URL', sqlite_url(tmp_path / 'app.db'))
    monkeypatch.setenv('MODELFORGE_MLFLOW_TRACKING_URI', 'mssql+pyodbc://server/db')
    with pytest.raises(ValueError, match='SQLite'):
        mlflow_server.main()


def test_server_requires_tracking_migration(tmp_path, monkeypatch):
    monkeypatch.setenv('MODELFORGE_DATABASE_URL', sqlite_url(tmp_path / 'app.db'))
    monkeypatch.setenv('MODELFORGE_MLFLOW_TRACKING_URI', sqlite_url(tmp_path / 'tracking.db'))
    class Engine:
        @contextmanager
        def connect(self):
            yield object()
        def dispose(self):
            pass
    class Context:
        def get_current_heads(self):
            return ('old',)
    monkeypatch.setattr(mlflow_server, 'make_engine', lambda _: Engine())
    monkeypatch.setattr(mlflow_server.MigrationContext, 'configure', lambda _: Context())
    monkeypatch.setattr(mlflow_server, '_get_latest_schema_revision', lambda: 'new')
    with pytest.raises(RuntimeError, match='migration required'):
        mlflow_server.main()


def test_initializer_refuses_existing_tables(tmp_path, monkeypatch):
    import sqlite3
    path = tmp_path / 'tracking.db'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE preserve_me (id INTEGER)')
    monkeypatch.setenv('MODELFORGE_DATABASE_URL', sqlite_url(tmp_path / 'app.db'))
    monkeypatch.setenv('MODELFORGE_MLFLOW_TRACKING_URI', sqlite_url(path))
    with pytest.raises(RuntimeError, match='not empty'):
        init_mlflow.main()
