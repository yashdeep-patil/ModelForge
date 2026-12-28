"""Explicitly initialize a new, empty SQLite MLflow store."""
from __future__ import annotations
import os
from pathlib import Path
from sqlalchemy import inspect
from .database import make_engine
from .runtime_config import sqlite_url, validate_runtime_databases


def main() -> None:
    root = Path(os.environ.get("MODELFORGE_RUNTIME_ROOT", "runtime")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = os.environ.get("MODELFORGE_DATABASE_URL") or sqlite_url(root / "modelforge.db")
    tracking = os.environ.get("MODELFORGE_MLFLOW_TRACKING_URI") or sqlite_url(root / "mlflow.db")
    validate_runtime_databases(app, tracking)
    engine = make_engine(tracking)
    try:
        if inspect(engine).get_table_names() or inspect(engine).get_view_names():
            raise RuntimeError("MLflow database is not empty; initialization refused")
    finally:
        engine.dispose()
    from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
    artifacts = root / "mlflow-artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    SqlAlchemyStore(tracking, artifacts.as_uri())
    print("Initialized the empty MLflow tracking database")


if __name__ == "__main__":
    main()
