"""Start a local MLflow server against the migrated SQLite tracking store."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from alembic.migration import MigrationContext
from mlflow.store.db.utils import _get_latest_schema_revision
from sqlalchemy.exc import SQLAlchemyError

from .database import make_engine
from .runtime_config import sqlite_url, validate_runtime_databases


def main() -> None:
    root = Path(os.environ.get("MODELFORGE_RUNTIME_ROOT", "runtime")).resolve()
    app_url = os.environ.get("MODELFORGE_DATABASE_URL") or sqlite_url(root / "modelforge.db")
    tracking_url = os.environ.get("MODELFORGE_MLFLOW_TRACKING_URI") or sqlite_url(root / "mlflow.db")
    validate_runtime_databases(app_url, tracking_url)
    engine = make_engine(tracking_url)
    try:
        try:
            with engine.connect() as connection:
                heads = set(MigrationContext.configure(connection).get_current_heads())
        except SQLAlchemyError:
            raise RuntimeError("MLflow database unavailable; verify the configured connection") from None
        if heads != {_get_latest_schema_revision()}:
            raise RuntimeError("MLflow database migration required; run mlflow db upgrade after verifying backups")
    finally:
        engine.dispose()
    host = os.environ.get("MODELFORGE_MLFLOW_BIND", "127.0.0.1")
    args = [sys.executable, "-m", "mlflow", "server", "--host", host, "--port", "5000", "--workers", "1", "--backend-store-uri", tracking_url, "--default-artifact-root", (root / "mlflow-artifacts").as_uri()]
    os.execv(sys.executable, args)


if __name__ == "__main__":
    main()
