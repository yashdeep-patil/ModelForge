"""Explicit maintenance command for the two local SQLite stores."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import inspect

from .database import make_engine
from .init_mlflow import main as initialize_tracking
from .runtime_config import sqlite_url, validate_runtime_databases


def main() -> None:
    root = Path(os.environ.get("MODELFORGE_RUNTIME_ROOT", "runtime")).resolve()
    application = os.environ.get("MODELFORGE_DATABASE_URL") or sqlite_url(root / "modelforge.db")
    tracking = os.environ.get("MODELFORGE_MLFLOW_TRACKING_URI") or sqlite_url(root / "mlflow.db")
    validate_runtime_databases(application, tracking)
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True)
    engine = make_engine(tracking)
    try:
        inspector = inspect(engine)
        empty = not (inspector.get_table_names() or inspector.get_view_names())
    finally:
        engine.dispose()
    if empty:
        initialize_tracking()
    else:
        subprocess.run([sys.executable, "-m", "mlflow", "db", "upgrade", tracking], check=True)


if __name__ == "__main__":
    main()
