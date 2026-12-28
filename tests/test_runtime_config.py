"""SQLite runtime configuration and readiness tests."""
from pathlib import Path
import pytest
from modelforge.runtime_config import sqlite_url, validate_runtime_databases
from modelforge.database import make_engine


def test_separate_file_backed_databases_required(tmp_path):
    app, tracking = sqlite_url(tmp_path / 'app.db'), sqlite_url(tmp_path / 'tracking.db')
    validate_runtime_databases(app, tracking)
    for a, b in ((None, tracking), (app, None), (app, app), ('sqlite:///:memory:', tracking), ('mssql+pyodbc://server/db', tracking), (app, 'https://localhost')):
        with pytest.raises(ValueError):
            validate_runtime_databases(a, b)


def test_sqlite_pragmas(tmp_path):
    engine = make_engine(sqlite_url(tmp_path / 'test.db'))
    with engine.connect() as conn:
        assert conn.exec_driver_sql('PRAGMA foreign_keys').scalar() == 1
        assert conn.exec_driver_sql('PRAGMA busy_timeout').scalar() == 30000
        assert conn.exec_driver_sql('PRAGMA journal_mode').scalar().lower() == 'wal'
    engine.dispose()


def test_default_paths_follow_runtime_root(tmp_path, monkeypatch):
    from api.main import create_app
    monkeypatch.delenv('MODELFORGE_DATABASE_URL', raising=False)
    monkeypatch.delenv('MODELFORGE_MLFLOW_TRACKING_URI', raising=False)
    app = create_app(runtime_root=tmp_path / 'runtime')
    assert Path(app.state.engine.url.database).resolve() == (tmp_path / 'runtime' / 'modelforge.db').resolve()


def test_concurrent_sqlite_writer_waits_for_lock(tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    engine = make_engine(sqlite_url(tmp_path / 'writes.db'))
    with engine.begin() as connection:
        connection.exec_driver_sql('CREATE TABLE records (id INTEGER PRIMARY KEY)')
    holder = engine.connect()
    holder.exec_driver_sql('BEGIN IMMEDIATE')
    entered = threading.Event()
    def insert():
        with engine.begin() as connection:
            entered.set()
            connection.exec_driver_sql('INSERT INTO records VALUES (1)')
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(insert)
            assert entered.wait(10)
            assert not future.done()
            holder.commit()
            future.result(timeout=10)
        with engine.connect() as connection:
            assert connection.exec_driver_sql('SELECT COUNT(*) FROM records').scalar() == 1
    finally:
        holder.close()
        engine.dispose()


def test_startup_reports_unmigrated_database(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from api.main import create_app
    url = sqlite_url(tmp_path / 'unmigrated.db')
    monkeypatch.setenv('MODELFORGE_DATABASE_URL', url)
    app = create_app(url, tmp_path / 'runtime', isolated_test=True)
    with pytest.raises(RuntimeError, match='unavailable or migrations missing'):
        with TestClient(app):
            pass


def test_production_readiness_checks_mlflow_migration(tmp_path, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine, text
    import api.main as main
    import mlflow.store.db.utils as mlflow_db
    app_file, tracking_file = tmp_path / 'app.db', tmp_path / 'tracking.db'
    app_url, tracking_url = sqlite_url(app_file), sqlite_url(tracking_file)
    monkeypatch.setenv('MODELFORGE_DATABASE_URL', app_url)
    monkeypatch.setenv('MODELFORGE_MLFLOW_TRACKING_URI', tracking_url)
    command.upgrade(Config('alembic.ini'), 'head')
    monkeypatch.setattr(mlflow_db, '_get_latest_schema_revision', lambda: 'tracking-head')
    app = main.create_app(runtime_root=tmp_path / 'runtime')
    with TestClient(app) as client:
        assert client.get('/ready').status_code == 503
        engine = create_engine(tracking_url)
        with engine.begin() as connection:
            connection.execute(text('CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)'))
            connection.execute(text("INSERT INTO alembic_version VALUES ('tracking-head')"))
        engine.dispose()
        assert client.get('/ready').status_code == 200
