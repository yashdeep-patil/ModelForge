"""Alembic environment; database URL is supplied through the environment."""
import os
from alembic import context
from pathlib import Path
from modelforge.database import Base

config = context.config
from modelforge.runtime_config import sqlite_url, validate_runtime_databases
from modelforge.database import make_engine
root = Path(os.environ.get("MODELFORGE_RUNTIME_ROOT", "runtime")).resolve()
root.mkdir(parents=True, exist_ok=True)
url = os.environ.get("MODELFORGE_DATABASE_URL") or sqlite_url(root / "modelforge.db")
tracking = os.environ.get("MODELFORGE_MLFLOW_TRACKING_URI") or sqlite_url(root / "mlflow.db")
validate_runtime_databases(url, tracking)
config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
target_metadata = Base.metadata

if context.is_offline_mode():
    context.configure(url=config.get_main_option("sqlalchemy.url"), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    connectable = make_engine(url)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
